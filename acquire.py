"""Collect authorized article text: python acquire.py URL --output articles.jsonl.

Respect site terms and obtain permission where necessary. Robots.txt is honored.
"""

import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

import scrapy
from scrapy.crawler import CrawlerProcess


class ArticleSpider(scrapy.Spider):
    name = "articles"

    def __init__(self, url: str, output: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start_urls = [url]
        self.allowed_domains = [urlparse(url).hostname]
        self.output_path = Path(output)
        self.output_file = None

    def open_spider(self, spider):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_file = self.output_path.open("w", encoding="utf-8")

    @classmethod
    def from_crawler(cls, crawler, *args, **kwargs):
        spider = super().from_crawler(crawler, *args, **kwargs)
        crawler.signals.connect(spider.open_spider, signal=scrapy.signals.spider_opened)
        return spider

    def closed(self, reason):
        if self.output_file is not None:
            self.output_file.close()

    def parse(self, response):
        # Prefer article content; fall back to the main content area, then body.
        containers = response.css("article") or response.css("main") or response.css("body")
        fragments = containers.xpath(
            ".//text()[not(ancestor::script or ancestor::style or ancestor::noscript "
            "or ancestor::template or ancestor::nav or ancestor::footer or ancestor::header "
            "or ancestor::*[@hidden] or ancestor::*[@aria-hidden='true'])]"
        ).getall()
        text = " ".join(" ".join(fragments).split())
        if text:
            self.output_file.write(json.dumps({"url": response.url, "text": text}, ensure_ascii=False) + "\n")
        for href in response.css("a[href]::attr(href)").getall():
            yield response.follow(href, callback=self.parse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Starting HTTP(S) URL; crawl stays within its domain")
    parser.add_argument("--output", required=True, help="Output JSONL path (overwritten)")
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
        "USER_AGENT": "TVSeriesAnalyzerBot/1.0 (+authorized text collection)",
        "LOG_LEVEL": "INFO",
    })
    process.crawl(ArticleSpider, url=args.url, output=args.output)
    process.start()


if __name__ == "__main__":
    main()
