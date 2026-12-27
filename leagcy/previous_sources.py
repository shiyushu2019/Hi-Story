"""综合新闻方案的源清单与停用的专用适配。"""

import json
import re
from datetime import datetime, time, timedelta
from urllib.parse import urljoin, urlsplit

from common import BEIJING_TIME
from crawler import article_published_at, fetch_text, news_link, parse_article_body
from crawler import Special as CurrentSpecial


NEWS_SOURCES = json.loads(
    """
[
  {
    "id": "chinanews",
    "enable": true,
    "name": "中国新闻网",
    "url": "https://www.chinanews.com.cn/",
    "entry_url": "https://www.chinanews.com.cn/scroll-news/news1.html",
    "entry_type": "html",
    "language": "zh-Hans",
    "use_proxy": false,
    "topics": ["时政", "社会", "国际", "财经", "体育", "教育", "健康", "文化", "娱乐"]
  },
  {
    "id": "ithome",
    "enable": true,
    "name": "IT之家",
    "url": "https://www.ithome.com/",
    "entry_url": "https://www.ithome.com/list/",
    "entry_type": "html",
    "language": "zh-Hans",
    "use_proxy": false,
    "topics": ["科技", "汽车"]
  },
  {
    "id": "cnbc",
    "enable": true,
    "name": "CNBC",
    "url": "https://www.cnbc.com/",
    "entry_url": "https://www.cnbc.com/site-map/articles/",
    "entry_type": "html",
    "language": "en",
    "use_proxy": false,
    "topics": ["财经", "科技", "国际"]
  },
  {
    "id": "guardian",
    "enable": true,
    "name": "卫报欧洲与环境频道",
    "url": "https://www.theguardian.com/",
    "entry_url": "https://www.theguardian.com/world/europe-news/",
    "entry_type": "html",
    "language": "en",
    "use_proxy": true,
    "topics": ["国际", "环境", "社会"]
  }
]
"""
)


class Special:
    """上一版与当前流程不同的站点规则。"""

    ITHOME_ROWS = re.compile(
        r'<a class="t" href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>\s*'
        r'<i>(?P<published_at>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})</i>',
        re.DOTALL,
    )
    MONTHS = (
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    )
    @staticmethod
    def chinanews_links(opener, entry_url, day):
        archive_url = urljoin(entry_url, f"{day:%Y/%m%d}/news.shtml")
        page = fetch_text(opener, archive_url)
        rows = list(CurrentSpecial.CHINANEWS_ROWS.finditer(page))
        if not rows or len(rows) != page.count('<div class="dd_bt">'):
            raise RuntimeError(f"中国新闻网归档列表解析不完整 {archive_url}")
        links = []
        for row in rows:
            if row["day"] != day.strftime("%m-%d"):
                raise RuntimeError(f"中国新闻网归档日期与请求日期不一致 {archive_url}")
            published_at = datetime.combine(day, time.fromisoformat(row["time"]), BEIJING_TIME)
            links.append(news_link(archive_url, row["url"], row["title"], published_at))
        return links

    @staticmethod
    def ithome_links(opener, entry_url, day):
        archive_url = urljoin(entry_url, f"{day.isoformat()}.html")
        page = fetch_text(opener, archive_url)
        rows = list(Special.ITHOME_ROWS.finditer(page))
        if not rows or len(rows) != page.count('<a class="t"'):
            raise RuntimeError(f"IT之家日归档解析不完整 {archive_url}")
        links = []
        for row in rows:
            # 同一页面也收录「辣品」的导购链接。
            if urlsplit(row["url"]).hostname != urlsplit(entry_url).hostname:
                continue
            published_at = datetime.fromisoformat(row["published_at"]).replace(tzinfo=BEIJING_TIME)
            if published_at.date() != day:
                raise RuntimeError(f"IT之家归档日期与请求日期不一致 {archive_url}")
            links.append(news_link(archive_url, row["url"], row["title"], published_at))
        return links

    @staticmethod
    def ithome_article(html, link):
        parser = parse_article_body(html, {"paragraph", "post_content"})
        return parser, link.published_at, False

    @staticmethod
    def cnbc_links(opener, entry_url, day):
        links = []
        for archive_day in (day - timedelta(days=1), day):
            month = Special.MONTHS[archive_day.month - 1]
            archive_url = urljoin(entry_url, f"{archive_day.year}/{month}/{archive_day.day}/")
            page = fetch_text(opener, archive_url)
            # CNBC 的归档条目在页面内嵌的 JSON 中。
            prefix = re.search(r"window\.__c_data\s*=\s*", page)
            if prefix is None:
                raise RuntimeError(f"CNBC 日归档缺少文章数据 {archive_url}")
            try:
                data, _ = json.JSONDecoder().raw_decode(page, prefix.end())
                searches = [value for key, value in data["ROOT_QUERY"].items() if key.startswith("search(")]
                search, = searches
                rows = search["results"]
                total = search["pagination"]["totalCount"]
                if len(rows) != total:
                    raise ValueError(f"归档只返回 {len(rows)}/{total} 条")
            except (KeyError, TypeError, ValueError) as error:
                raise RuntimeError(f"CNBC 日归档解析失败 {archive_url}（{error}）") from error
            for row in rows:
                if row.get("__typename") != "cnbcnewsstory":
                    continue
                url = urlsplit(row.get("url") or "")
                if url.hostname != urlsplit(entry_url).hostname:
                    continue
                if url.path.startswith(("/pro/", "/investingclub/", "/select/", "/make-it/")):
                    continue
                if not re.fullmatch(r"/(?:[^/]+/)*\d{4}/\d{2}/\d{2}/[^/]+\.html", url.path):
                    continue
                links.append(news_link(archive_url, row["url"], row["title"], None))
        return links

    @staticmethod
    def cnbc_article(html, link):
        parser = parse_article_body(html, {"ArticleBody-articleBody"})
        return parser, article_published_at(parser, link.url), False


SOURCE_HANDLERS = {
    "chinanews": (Special.chinanews_links, CurrentSpecial.chinanews_article),
    "ithome": (Special.ithome_links, Special.ithome_article),
    "cnbc": (Special.cnbc_links, Special.cnbc_article),
    "guardian": (CurrentSpecial.guardian_links, CurrentSpecial.guardian_article),
}
