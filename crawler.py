import gzip
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from html import unescape
from html.parser import HTMLParser
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urldefrag, urljoin, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from common import BEIJING_TIME, CHECKPOINT_DIR, NEWS_PROXY_URL, NEWS_SOURCES, save_checkpoint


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
    published_at: date | datetime


class ArticleParser(HTMLParser):
    def __init__(self, body_markers):
        super().__init__(convert_charrefs=True)
        self.body_markers = body_markers
        self.open_tags = []
        self.paragraphs = []
        self.parts = []
        self.metadata = {}
        self.has_media = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "meta" and "name" in attributes:
            self.metadata[attributes["name"]] = attributes.get("content") or ""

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

    def handle_endtag(self, tag):
        if tag not in self.open_tags:
            return
        while self.open_tags.pop() != tag:
            pass
        if tag in BLOCK_TAGS or not self.open_tags:
            self.finish_paragraph()

    def handle_data(self, data):
        if self.open_tags and HIDDEN_TAGS.isdisjoint(self.open_tags):
            self.parts.append(data)

    def finish_paragraph(self):
        paragraph = " ".join("".join(self.parts).split())
        self.parts.clear()
        if paragraph:
            self.paragraphs.append(paragraph)


def fetch_html(opener, url):
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    for attempt in range(1, 4):
        try:
            with opener.open(request, timeout=15) as response:
                data = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                charset = response.headers.get_content_charset()
                if not charset:
                    match = re.search(rb"""charset\s*=\s*["']?([\w-]+)""", data[:4096], re.IGNORECASE)
                    charset = match[1].decode("ascii") if match else "utf-8"
                return data.decode(charset, errors="replace")
        except (OSError, URLError) as error:
            retryable = not isinstance(error, HTTPError) or error.code in RETRYABLE_STATUS
            if not retryable or attempt == 3:
                raise RuntimeError(f"请求失败 {url} ({error})") from error
            sleep(attempt)


def news_link(entry_url, row, published_at):
    url = urldefrag(urljoin(entry_url, unescape(row["url"])))[0]
    title = " ".join(unescape(re.sub(r"<[^>]+>", "", row["title"])).split())
    if urlsplit(url).scheme not in {"http", "https"} or not title:
        raise RuntimeError(f"无法解析新闻条目 {entry_url}")
    return NewsLink(url, title, published_at)


def parse_article_body(html, body_markers):
    parser = ArticleParser(body_markers)
    parser.feed(html)
    parser.close()
    parser.finish_paragraph()
    return parser


class Special:
    """各站点的列表、正文和发布时间规则。"""

    CHINANEWS_ROWS = re.compile(
        r'<div class="dd_bt">\s*<a href="(?P<url>[^"]+)"[^>]*>'
        r'(?P<title>.*?)</a>\s*</div>\s*'
        r'<div class="dd_time">\s*(?P<day>\d{2}-\d{2})\s+(?P<time>\d{2}:\d{2})\s*</div>',
        re.DOTALL,
    )
    SPP_PAGINATION = re.compile(
        r"""createPageHTML\(['"]page_div['"],\s*(\d+),\s*(\d+),\s*['"]index['"],\s*['"]shtml['"]"""
    )
    SPP_ROWS = re.compile(
        r'<li>\s*<a href="(?P<url>[^"]+/t\d{8}_\d+\.shtml)"[^>]*>'
        r'(?P<title>(?:(?!</a>).)*)</a>\s*<span>\s*(?P<day>\d{4}-\d{2}-\d{2})\s*</span>\s*</li>',
        re.DOTALL,
    )

    @staticmethod
    def chinanews_links(opener, entry_url, day):
        archive_url = urljoin(entry_url, f"{day:%Y/%m%d}/news.shtml")
        page = fetch_html(opener, archive_url)
        rows = list(Special.CHINANEWS_ROWS.finditer(page))
        if not rows or len(rows) != page.count('<div class="dd_bt">'):
            raise RuntimeError(f"中国新闻网归档列表解析不完整 {archive_url}")
        links = []
        for row in rows:
            if row["day"] != day.strftime("%m-%d"):
                raise RuntimeError(f"中国新闻网归档日期与请求日期不一致 {archive_url}")
            published_at = datetime.combine(day, time.fromisoformat(row["time"]), BEIJING_TIME)
            links.append(news_link(archive_url, row, published_at))
        return links

    @staticmethod
    def chinanews_article(html, link):
        parser = parse_article_body(html, {"left_zw", "content_desc"})
        path = urlsplit(link.url).path
        is_media = path.startswith("/tp/") or "/shipin/" in path
        return parser, link.published_at, is_media

    @staticmethod
    def spp_links(opener, entry_url, day):
        page_number = 1
        page_url = entry_url
        links = []
        while True:
            page = fetch_html(opener, page_url)
            pagination = Special.SPP_PAGINATION.search(page)
            rows = [(date.fromisoformat(row["day"]), row) for row in Special.SPP_ROWS.finditer(page)]
            if not pagination or int(pagination[2]) != page_number or not rows:
                raise RuntimeError(f"最高人民检察院列表页解析失败 {page_url}")
            dates = [published_day for published_day, _ in rows]
            if dates != sorted(dates, reverse=True):
                raise RuntimeError(f"最高人民检察院列表页日期顺序异常 {page_url}")

            links.extend(news_link(page_url, row, published_day) for published_day, row in rows if published_day == day)
            if dates[-1] < day or page_number >= int(pagination[1]):
                return links
            page_number += 1
            page_url = urljoin(entry_url, f"index_{page_number}.shtml")

    @staticmethod
    def spp_article(html, link):
        parser = parse_article_body(html, {"fontzoom"})
        published_at = link.published_at
        value = parser.metadata.get("firstpublishedtime")
        if value:
            try:
                article_time = datetime.strptime(value, "%Y-%m-%d-%H:%M:%S")
            except ValueError:
                pass
            else:
                if article_time.date() == published_at:
                    published_at = article_time.replace(tzinfo=BEIJING_TIME)
        return parser, published_at, False


SOURCE_HANDLERS = {
    "chinanews": (Special.chinanews_links, Special.chinanews_article),
    "spp": (Special.spp_links, Special.spp_article),
}


def fetch_article(opener, source, link, parse_article):
    html = fetch_html(opener, link.url)
    parser, published_at, is_media = parse_article(html, link)
    content = "\n\n".join(parser.paragraphs)
    if not content and not (parser.has_media or is_media):
        raise RuntimeError(f"未提取到新闻正文 {link.url}")

    return {
        "source_id": source["id"],
        "source": source["name"],
        "title": link.title,
        "url": link.url,
        "published_at": published_at.isoformat(),
        "content": content,
    }


def crawl_source(source, day):
    proxies = dict.fromkeys(("http", "https"), NEWS_PROXY_URL) if source["use_proxy"] else {}
    opener = build_opener(ProxyHandler(proxies))
    find_links, parse_article = SOURCE_HANDLERS[source["id"]]
    links = find_links(opener, source["entry_url"], day)
    unique_links = {link.url: link for link in links}
    print(f"{source['name']} {day} 找到 {len(unique_links)} 篇", flush=True)

    articles = []
    failures = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch_article, opener, source, link, parse_article) for link in unique_links.values()]
        for future in futures:
            try:
                articles.append(future.result())
            except RuntimeError as error:
                failures.append(str(error))
    if failures:
        raise RuntimeError(f"{source['name']}有 {len(failures)} 篇采集失败\n" + "\n".join(failures))
    return articles


def main(checkpoint_dir=CHECKPOINT_DIR):
    day = datetime.now(BEIJING_TIME).date() - timedelta(days=1)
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


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
