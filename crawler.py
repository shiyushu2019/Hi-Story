import argparse
import gzip
import http.client
import json
import logging
import re
import xml.etree.ElementTree as ET
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from html.parser import HTMLParser
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlencode, urldefrag, urljoin, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from common import BEIJING_TIME, CHECKPOINT_DIR, NEWS_PROXY_URL, NEWS_SOURCES, parse_date_range_args, run_log, save_checkpoint


log = logging.getLogger("hi_story.crawler")


USER_AGENT = "HiStoryBot/0.1"
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}

BLOCK_TAGS = {"article", "blockquote", "div", "figcaption", "h2", "h3", "h4", "li", "p", "section", "td"}
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
HIDDEN_TAGS = {"script", "style", "noscript"}
MEDIA_TAGS = {"audio", "iframe", "img", "video"}


@dataclass(frozen=True)
class NewsLink:
    url: str
    title: str
    published_at: datetime | None
    content: str | None = None


class ArticleParser(HTMLParser):
    def __init__(self, body_markers, *, skip_class=None):
        super().__init__(convert_charrefs=True)
        self.body_markers = body_markers
        self.skip_class = skip_class
        self.skip_depth = 0
        self.open_tags = []
        self.paragraphs = []
        self.parts = []
        self.metadata = {}
        self.has_media = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "meta":
            key = attributes.get("name") or attributes.get("property")
            if key:
                self.metadata[key] = attributes.get("content") or ""

        if not self.open_tags:
            markers = (attributes.get("class") or "").split()
            markers.append(attributes.get("id") or "")
            if tag not in VOID_TAGS and self.body_markers.intersection(markers):
                self.open_tags.append(tag)
            return

        if tag in BLOCK_TAGS or tag == "br":
            self.finish_paragraph()
        if tag in MEDIA_TAGS:
            self.has_media = True
        if tag not in VOID_TAGS:
            self.open_tags.append(tag)
            if self.skip_class and not self.skip_depth and self.skip_class in (attributes.get("class") or "").split():
                self.skip_depth = len(self.open_tags)

    def handle_endtag(self, tag):
        if tag not in self.open_tags:
            return
        while self.open_tags.pop() != tag:
            pass
        if self.skip_depth > len(self.open_tags):
            self.skip_depth = 0
        if tag in BLOCK_TAGS or not self.open_tags:
            self.finish_paragraph()

    def handle_data(self, data):
        if self.open_tags and not self.skip_depth and HIDDEN_TAGS.isdisjoint(self.open_tags):
            self.parts.append(data)

    def finish_paragraph(self):
        paragraph = " ".join("".join(self.parts).split())
        self.parts.clear()
        if paragraph:
            self.paragraphs.append(paragraph)


def fetch_text(opener, url):
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    for attempt in range(1, 4):
        log.debug("GET %s · 第 %d/3 次", url, attempt)
        try:
            with opener.open(request, timeout=15) as response:
                data = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                charset = response.headers.get_content_charset()
                if not charset:
                    match = re.search(rb"""charset\s*=\s*["']?([\w-]+)""", data[:4096], re.IGNORECASE)
                    charset = match[1].decode("ascii") if match else "utf-8"
                try:
                    return data.decode(charset, errors="replace")
                except LookupError:
                    log.warning("未知编码 %s，改用 UTF-8 · %s", charset, url)
                    return data.decode("utf-8", errors="replace")
        except (http.client.HTTPException, OSError, EOFError, zlib.error) as error:
            retryable = not isinstance(error, HTTPError) or error.code in RETRYABLE_STATUS
            log.warning("请求失败 · 第 %d/3 次 · %s · %s", attempt, url, error)
            if not retryable or attempt == 3:
                raise RuntimeError(f"请求失败 {url} ({error})") from error
            sleep(attempt)


def news_link(entry_url, href, title, published_at, *, content=None):
    url = urldefrag(urljoin(entry_url, unescape(href)))[0]
    title = " ".join(unescape(re.sub(r"<[^>]+>", "", title)).split())
    if not href or urlsplit(url).scheme not in {"http", "https"} or not title:
        raise RuntimeError(f"无法解析新闻条目 {entry_url}")
    return NewsLink(url, title, published_at, content)


def parse_article_body(html, body_markers, *, skip_class=None):
    parser = ArticleParser(body_markers, skip_class=skip_class)
    parser.feed(html)
    parser.close()
    parser.finish_paragraph()
    return parser


def article_published_at(parser, url):
    return beijing_timestamp(parser.metadata.get("article:published_time"), url)


def beijing_timestamp(value, url):
    if isinstance(value, str):
        try:
            published_at = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if published_at.tzinfo is not None:
                return published_at.astimezone(BEIJING_TIME)
        except (ValueError, OverflowError):
            pass
    raise RuntimeError(f"未提取到带时区的新闻发布时间 {url}")


class Special:
    """各站点的列表、正文和发布时间规则。"""

    CHINANEWS_ROWS = re.compile(
        r'<div class="dd_bt">\s*<a href="(?P<url>[^"]+)"[^>]*>'
        r'(?P<title>.*?)</a>\s*</div>\s*'
        r'<div class="dd_time">\s*(?P<day>\d{2}-\d{2})\s+(?P<time>\d{2}:\d{2})\s*</div>',
        re.DOTALL,
    )
    CHINANEWS_SECTIONS = {"gj", "gn", "cj", "jk"}
    GUARDIAN_ROWS = re.compile(
        r'<a href="(?P<url>[^"]+)" class="fc-item__link"[^>]*>(?P<title>.*?)</a>',
        re.DOTALL,
    )
    UN_STORY = re.compile(r"""<a\b[^>]*\bhref=["']((?:https://news\.un\.org)?/en/story/\d{4}/\d{2}/\d+)["']""")
    UN_DATE = re.compile(r'<time datetime="([^"]+)" class="datetime">')
    UN_NEXT = re.compile(r'<a href="(\?page=\d+)"[^>]*\brel="next"')
    # 卫报归档路径中的英文月份缩写；不用 calendar.month_abbr 以免受系统 locale 影响。
    MONTH_ABBR = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")

    @staticmethod
    def chinanews_links(opener, entry_url, day):
        archive_url = urljoin(entry_url, f"{day:%Y/%m%d}/news.shtml")
        page = fetch_text(opener, archive_url)
        rows = list(Special.CHINANEWS_ROWS.finditer(page))
        if not rows or len(rows) != page.count('<div class="dd_bt">'):
            raise RuntimeError(f"中国新闻网归档列表解析不完整 {archive_url}")
        links = []
        for row in rows:
            if row["day"] != day.strftime("%m-%d"):
                raise RuntimeError(f"中国新闻网归档日期与请求日期不一致 {archive_url}")
            section = urlsplit(row["url"]).path.lstrip("/").partition("/")[0]
            if section not in Special.CHINANEWS_SECTIONS:
                continue
            published_at = datetime.combine(day, time.fromisoformat(row["time"]), BEIJING_TIME)
            links.append(news_link(archive_url, row["url"], row["title"], published_at))
        return links

    @staticmethod
    def chinanews_article(html, link):
        parser = parse_article_body(html, {"left_zw", "content_desc"})
        path = urlsplit(link.url).path
        is_media = path.startswith("/tp/") or "/shipin/" in path
        return parser, link.published_at, is_media

    @staticmethod
    def un_news_links(opener, entry_url, day):
        previous_day = day - timedelta(days=1)
        page_url = entry_url
        seen_pages = set()
        links = []
        while page_url:
            if page_url in seen_pages:
                raise RuntimeError(f"联合国新闻列表分页循环 {page_url}")
            seen_pages.add(page_url)
            page = fetch_text(opener, page_url)
            dates = [beijing_timestamp(value, page_url).date() for value in Special.UN_DATE.findall(page)]
            urls = {urljoin(page_url, url) for url in Special.UN_STORY.findall(page)}
            if not dates or not urls:
                raise RuntimeError(f"联合国新闻列表解析失败 {page_url}")
            if max(dates) < previous_day:
                break
            links.extend(NewsLink(url, "", None) for url in sorted(urls))
            next_page = Special.UN_NEXT.search(page)
            if min(dates) < previous_day or next_page is None:
                break
            page_url = urljoin(page_url, next_page[1])
        return links

    @staticmethod
    def un_news_article(html, link):
        parser = parse_article_body(html, {"field--name-field-text-column", "field--name-body"})
        if not parser.paragraphs:
            parser = parse_article_body(html, {"view-display-id-block_lead"})
        return parser, article_published_at(parser, link.url), False

    @staticmethod
    def cnn_links(opener, entry_url, day):
        days = (day - timedelta(days=1), day)
        months = {value.strftime("%Y/%m") for value in days}
        prefixes = tuple(f"/{value:%Y/%m/%d}/" for value in days)
        links = []
        for section in ("world", "climate"):
            for month in sorted(months):
                sitemap = urljoin(entry_url, f"{section}/{month}.xml")
                try:
                    xml = fetch_text(opener, sitemap)
                except RuntimeError as error:
                    # 未发布过文章的栏目月份可能没有 sitemap。
                    if isinstance(error.__cause__, HTTPError) and error.__cause__.code == 404 and section == "climate":
                        continue
                    raise
                try:
                    root = ET.fromstring(xml)
                except ET.ParseError as error:
                    raise RuntimeError(f"CNN 站点地图解析失败 {sitemap}（{error}）") from error
                if not root.tag.endswith("}urlset"):
                    raise RuntimeError(f"CNN 站点地图结构异常 {sitemap}")
                for row in root.findall("{*}url"):
                    url = row.findtext("{*}loc", "")
                    if urlsplit(url).hostname != urlsplit(entry_url).hostname or not urlsplit(url).path.startswith(prefixes):
                        continue
                    links.append(NewsLink(url, "", None))
        return links

    @staticmethod
    def cnn_article(html, link):
        parser = parse_article_body(html, {"article__content"}, skip_class="related-content--video")
        return parser, article_published_at(parser, link.url), False

    @staticmethod
    def who_links(opener, entry_url, day):
        start = datetime.combine(day, time.min, BEIJING_TIME).astimezone(timezone.utc)
        end = start + timedelta(days=1)
        query = urlencode({
            "sf_provider": "dynamicProvider372",
            "sf_culture": "en",
            "$select": "Title,UseOverrideTitle,OverrideTitle,TitleSuffix,ItemDefaultUrl,PublicationDateAndTime",
            "$filter": f"PublicationDateAndTime ge {start:%Y-%m-%dT%H:%M:%SZ} and PublicationDateAndTime lt {end:%Y-%m-%dT%H:%M:%SZ}",
        })
        page_url = f"{entry_url}?{query}"
        seen_pages = set()
        links = []
        while page_url:
            if page_url in seen_pages:
                raise RuntimeError(f"世卫组织疫情通报分页循环 {page_url}")
            seen_pages.add(page_url)
            page = fetch_text(opener, page_url)
            try:
                data = json.loads(page)
                for row in data["value"]:
                    published_at = beijing_timestamp(row["PublicationDateAndTime"], page_url)
                    title = row["Title"]
                    if row.get("UseOverrideTitle") and row.get("OverrideTitle"):
                        title = row["OverrideTitle"]
                    elif row.get("TitleSuffix"):
                        title = f"{title} - {row['TitleSuffix']}"
                    path = "/emergencies/disease-outbreak-news/item/" + row["ItemDefaultUrl"].lstrip("/")
                    links.append(news_link(entry_url, path, title, published_at))
                next_page = data.get("@odata.nextLink")
                page_url = urljoin(page_url, next_page) if next_page else None
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise RuntimeError(f"世卫组织疫情通报无法解析 {entry_url}（{error}）") from error
        return links

    @staticmethod
    def who_article(html, link):
        parser = parse_article_body(html, {"don-content"})
        return parser, link.published_at, False

    @staticmethod
    def gdacs_links(opener, entry_url, day):
        try:
            root = ET.fromstring(fetch_text(opener, entry_url))
        except ET.ParseError as error:
            raise RuntimeError(f"GDACS 灾害警报无法解析 {entry_url}（{error}）") from error
        channel = root.find("channel")
        if channel is None:
            raise RuntimeError(f"GDACS 灾害警报结构异常 {entry_url}")
        links = []
        for item in channel.findall("item"):
            level = item.findtext("{*}alertlevel", "").strip()
            if level.lower() not in {"orange", "red"}:
                continue
            try:
                published_at = parsedate_to_datetime(item.findtext("pubDate", ""))
                if published_at.tzinfo is None:
                    raise ValueError("警报时间缺少时区")
            except (TypeError, ValueError) as error:
                raise RuntimeError(f"GDACS 灾害警报时间无效 {entry_url}（{error}）") from error
            published_at = published_at.astimezone(BEIJING_TIME)
            if published_at.date() != day:
                continue
            url = item.findtext("link", "").replace("http://", "https://", 1)
            title = item.findtext("title", "")
            description = item.findtext("description", "").strip()
            severity = item.findtext("{*}severity", "").strip()
            content = "\n".join(part for part in (f"GDACS alert level: {level}.", description, severity) if part)
            links.append(news_link(entry_url, url, title, published_at, content=content))
        return links

    @staticmethod
    def guardian_links(opener, entry_url, day):
        links = []
        environment = urljoin(entry_url, "/environment/")
        for section in (entry_url, environment):
            for archive_day in (day - timedelta(days=1), day):
                month = Special.MONTH_ABBR[archive_day.month - 1]
                archive_url = urljoin(section, f"{archive_day:%Y}/{month}/{archive_day:%d}/all")
                page = fetch_text(opener, archive_url)
                rows = list(Special.GUARDIAN_ROWS.finditer(page))
                if len(rows) != page.count('class="fc-item__link"') or "pagination__action--static" not in page:
                    raise RuntimeError(f"卫报日归档解析不完整 {archive_url}")
                links.extend(news_link(archive_url, row["url"], row["title"], None) for row in rows)
        return links

    @staticmethod
    def guardian_article(html, link):
        parser = parse_article_body(html, {"article-body-viewer-selector"})
        path = urlsplit(link.url).path.split("/")
        is_media = "gallery" in path or "video" in path
        return parser, article_published_at(parser, link.url), is_media


SOURCE_HANDLERS = {
    "chinanews": (Special.chinanews_links, Special.chinanews_article),
    "un_news_en": (Special.un_news_links, Special.un_news_article),
    "cnn": (Special.cnn_links, Special.cnn_article),
    "guardian": (Special.guardian_links, Special.guardian_article),
    "who_don": (Special.who_links, Special.who_article),
    "gdacs": (Special.gdacs_links, None),
}


def fetch_article(opener, source, link, parse_article, day):
    title, published_at, content = link.title, link.published_at, link.content
    if content is None:
        html = fetch_text(opener, link.url)
        parser, published_at, is_media = parse_article(html, link)
        if published_at.date() != day:
            return None
        title = title or parser.metadata.get("og:title", "").strip()
        content = "\n\n".join(parser.paragraphs)
        if not content and not (parser.has_media or is_media):
            raise RuntimeError(f"未提取到新闻正文 {link.url}")
    if not title:
        raise RuntimeError(f"未提取到新闻标题 {link.url}")

    return {
        "source_id": source["id"],
        "source": source["name"],
        "title": title,
        "url": link.url,
        "published_at": published_at.isoformat(),
        "content": content,
    }


def crawl_source(source, day):
    proxies = dict.fromkeys(("http", "https"), NEWS_PROXY_URL) if source["use_proxy"] else {}
    opener = build_opener(ProxyHandler(proxies))
    find_links, parse_article = SOURCE_HANDLERS[source["id"]]
    log.info("%s · %s · 代理 %s · %s", day, source["id"], source["use_proxy"], source["entry_url"])
    links = find_links(opener, source["entry_url"], day)
    unique_links = {link.url: link for link in links}
    log.info("%s · %d 条候选", source["id"], len(unique_links))
    print(f"{day} · {source['name']} · {len(unique_links)} 条候选", flush=True)

    articles = []
    failures = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch_article, opener, source, link, parse_article, day) for link in unique_links.values()]
        for future in futures:
            try:
                article = future.result()
                if article is not None:
                    articles.append(article)
            except RuntimeError as error:
                log.warning("%s · %s", source["id"], error)
                failures.append(str(error))
    if failures:
        raise RuntimeError(f"{source['name']}有 {len(failures)} 篇采集失败\n" + "\n".join(failures))
    log.info("%s · 保留 %d 条", source["id"], len(articles))
    return articles


def crawl_day(day, checkpoint_dir=CHECKPOINT_DIR):
    active_sources = [source for source in NEWS_SOURCES if source.get("enable", False)]
    if not active_sources:
        raise RuntimeError("没有启用的新闻源，请在 common.py 中设置 enable")
    unsupported = [source["name"] for source in active_sources if source["id"] not in SOURCE_HANDLERS]
    if unsupported:
        raise RuntimeError("以下新闻源尚未接入按日采集：" + "、".join(unsupported))

    articles = []
    for source in active_sources:
        articles.extend(crawl_source(source, day))
    articles.sort(key=lambda article: article["published_at"], reverse=True)
    destination = save_checkpoint(checkpoint_dir, day, articles)
    print(f"已保存 {len(articles)} 篇至 {destination}")
    return destination


def main(checkpoint_dir=CHECKPOINT_DIR, *, argv=None):
    parser = argparse.ArgumentParser(description="按日期采集新闻")
    _, days = parse_date_range_args(parser, argv)
    for day in days:
        destination = crawl_day(day, checkpoint_dir)
    return destination


if __name__ == "__main__":
    try:
        with run_log("crawler"):
            main()
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
