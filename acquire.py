"""Collect authorized article text or labeled technique descriptions.

Examples:
  python acquire.py https://example.org/wiki/Category:Techniques --output articles.jsonl
  python acquire.py https://example.org/wiki/Category:Techniques --mode techniques --output techniques.csv

Technique mode recognizes named technique classes in classification/type infobox
fields and page categories. Unlabeled, ambiguous, and empty pages are counted in
the crawl log. With --multi-label first, the first class in the documented
priority order is used instead of skipping ambiguous pages. Respect site terms;
robots.txt is honored. No starting site or third-party content is supplied.
"""

import argparse
import csv
import json
import re
from pathlib import Path
from urllib.parse import urlparse

import scrapy
from scrapy.crawler import CrawlerProcess
from scrapy.exceptions import IgnoreRequest


# Priority is also the deterministic tie-break order for --multi-label first.
TECHNIQUE_LABELS = (
    "ninjutsu", "genjutsu", "taijutsu", "bukijutsu", "fuuinjutsu",
    "juinjutsu", "senjutsu", "kenjutsu", "shurikenjutsu", "nintaijutsu",
    "dojutsu", "kinjutsu", "kekkei genkai",
)
_LABEL_PATTERNS = {
    label: re.compile(r"(?<!\w)" + re.escape(label).replace(r"\ ", r"\s+") + r"(?!\w)", re.I)
    for label in TECHNIQUE_LABELS
}


def technique_labels(values):
    """Find whole class names, normalizing common romanizations."""
    text = " ".join(values).casefold().replace("ū", "uu").replace("û", "uu").replace("ō", "o").replace("ô", "o")
    return [label for label, pattern in _LABEL_PATTERNS.items() if pattern.search(text)]


def visible_text(selector, description=False):
    excluded = "or ancestor::aside or ancestor::table " if description else ""
    fragments = selector.xpath(
        ".//text()[not(ancestor::script or ancestor::style or ancestor::noscript "
        "or ancestor::template or ancestor::nav or ancestor::footer or ancestor::header "
        + excluded + "or ancestor::*[@hidden] or ancestor::*[@aria-hidden='true'])]"
    ).getall()
    return " ".join(" ".join(fragments).split())


class SameHostMiddleware:
    """Reject off-host requests, including redirects and subdomains."""

    def process_request(self, request, spider):
        if urlparse(request.url).hostname != spider.host:
            raise IgnoreRequest("Request outside starting host")


class ArticleSpider(scrapy.Spider):
    name = "articles"

    def __init__(self, url: str, output: str, mode: str = "articles", multi_label: str = "skip", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start_urls = [url]
        self.host = urlparse(url).hostname
        self.allowed_domains = [self.host]
        self.output_path = Path(output)
        self.mode = mode
        self.multi_label = multi_label
        self.output_file = None
        self.writer = None
        self.counts = {"written": 0, "unlabeled": 0, "ambiguous": 0, "empty": 0, "resolved": 0}

    def open_spider(self, spider):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_file = self.output_path.open("w", encoding="utf-8", newline="")
        if self.mode == "techniques":
            self.writer = csv.DictWriter(self.output_file, fieldnames=["text", "label", "name", "source"])
            self.writer.writeheader()

    @classmethod
    def from_crawler(cls, crawler, *args, **kwargs):
        spider = super().from_crawler(crawler, *args, **kwargs)
        crawler.signals.connect(spider.open_spider, signal=scrapy.signals.spider_opened)
        return spider

    def closed(self, reason):
        if self.output_file is not None:
            self.output_file.close()
        if self.mode == "techniques":
            self.logger.info("Technique rows: %(written)d written; %(unlabeled)d unlabeled, "
                             "%(ambiguous)d ambiguous and %(empty)d empty skipped; "
                             "%(resolved)d multi-label rows resolved by priority", self.counts)

    def parse(self, response):
        if self.mode == "techniques":
            self.write_technique(response)
        else:
            containers = response.css("article") or response.css("main") or response.css("body")
            text = visible_text(containers)
            if text:
                self.output_file.write(json.dumps({"url": response.url, "text": text}, ensure_ascii=False) + "\n")
        for href in response.css("a[href]::attr(href)").getall():
            url = response.urljoin(href)
            parsed = urlparse(url)
            if parsed.scheme in {"http", "https"} and parsed.hostname == self.host:
                yield response.follow(url, callback=self.parse)

    def write_technique(self, response):
        values = []
        # Portable infoboxes (e.g. data-source="classification") and HTML tables.
        for field in response.css("[data-source]"):
            key = field.attrib.get("data-source", "").strip().casefold()
            if key in {"classification", "class", "type", "types", "category"}:
                values.extend(field.xpath(".//text()").getall())
        for row in response.css("table.infobox tr, aside tr"):
            heading = " ".join(row.css("th ::text").getall()).strip().rstrip(":").casefold()
            if heading in {"classification", "class", "type", "types", "category"}:
                values.extend(row.css("td ::text").getall())
        # Only page category links, not arbitrary links in the article body.
        values.extend(response.css("#mw-normal-catlinks a::text, .page-header__categories a::text, .page-footer__categories a::text").getall())
        labels = technique_labels(values)
        if not labels:
            self.counts["unlabeled"] += 1
            return
        if len(labels) > 1 and self.multi_label == "skip":
            self.counts["ambiguous"] += 1
            self.logger.debug("Skipping ambiguous page %s: %s", response.url, ", ".join(labels))
            return
        name = " ".join(response.css("h1::text, h1 *::text").getall()).strip()
        container = (response.css(".mw-parser-output") or response.css("article")
                     or response.css("main") or response.css("body"))
        paragraphs = container.css("p")
        text = visible_text(paragraphs, description=True)
        if not name or not text:
            self.counts["empty"] += 1
            return
        self.writer.writerow({"text": text, "label": labels[0], "name": name, "source": response.url})
        self.counts["written"] += 1
        if len(labels) > 1:
            self.counts["resolved"] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url", help="Starting HTTP(S) URL; crawl stays on its exact host")
    parser.add_argument("--output", required=True, help="Output path (overwritten)")
    parser.add_argument("--mode", choices=("articles", "techniques"), default="articles",
                        help="Generic JSONL articles (default), or labeled technique CSV")
    parser.add_argument("--multi-label", choices=("skip", "first"), default="skip",
                        help="Skip ambiguous technique pages (default), or choose the first recognized label by priority: " + ", ".join(TECHNIQUE_LABELS))
    parser.add_argument("--max-pages", type=int, default=100, help="Maximum responses to crawl (default: 100)")
    parser.add_argument("--max-depth", type=int, default=2, help="Maximum link depth (default: 2)")
    args = parser.parse_args()
    parsed = urlparse(args.url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        parser.error("URL must be an absolute HTTP(S) URL")
    if args.max_pages < 1 or args.max_depth < 1:
        parser.error("--max-pages and --max-depth must be positive")
    process = CrawlerProcess(settings={
        "ROBOTSTXT_OBEY": True,
        "CLOSESPIDER_PAGECOUNT": args.max_pages,
        "DEPTH_LIMIT": args.max_depth,
        "CONCURRENT_REQUESTS": 1,
        "DOWNLOAD_DELAY": 0.5,
        "DOWNLOADER_MIDDLEWARES": {f"{SameHostMiddleware.__module__}.SameHostMiddleware": 50},
        "USER_AGENT": "TVSeriesAnalyzerBot/1.0 (+authorized text collection)",
        "LOG_LEVEL": "INFO",
    })
    process.crawl(ArticleSpider, url=args.url, output=args.output, mode=args.mode, multi_label=args.multi_label)
    process.start()


if __name__ == "__main__":
    main()
