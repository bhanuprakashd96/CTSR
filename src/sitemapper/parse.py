from __future__ import annotations

import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urldefrag, urljoin, urlsplit

_TITLE_SEPARATORS = re.compile(r"\s+[|-]\s+")
_SKIPPED_SCHEMES = frozenset({"mailto", "javascript", "tel", "data"})


@dataclass(frozen=True)
class ParsedPage:
    title: str
    description: str
    canonical: str | None
    breadcrumbs: tuple[str, ...]
    links: tuple[str, ...]
    toc_rel: str | None


def _collapse(text: str) -> str:
    return " ".join(text.split())


class _Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.title_text: list[str] = []
        self.in_title = False
        self.jsonld_blocks: list[str] = []
        self._jsonld: list[str] | None = None
        self.meta: dict[str, str] = {}
        self.canonical: str | None = None
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if tag == "title":
            self.in_title = True
        elif tag == "meta":
            key = a.get("name") or a.get("property")
            if key and "content" in a:
                self.meta.setdefault(key.lower(), a["content"])
        elif tag == "link":
            if "canonical" in a.get("rel", "").lower().split() and a.get("href"):
                self.canonical = self.canonical or a["href"]
        elif tag == "a":
            if a.get("href"):
                self.hrefs.append(a["href"])
        elif tag == "script" and a.get("type", "").lower() == "application/ld+json":
            self._jsonld = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
        elif tag == "script" and self._jsonld is not None:
            self.jsonld_blocks.append("".join(self._jsonld))
            self._jsonld = None

    def handle_data(self, data: str) -> None:
        if self._jsonld is not None:
            self._jsonld.append(data)
        elif self.in_title:
            self.title_text.append(data)


def _breadcrumb_names(blocks: list[str]) -> list[str]:
    for block in blocks:
        try:
            data: Any = json.loads(block)
        except ValueError:
            continue
        if isinstance(data, list):
            nodes = data
        elif isinstance(data, dict):
            nodes = data.get("@graph", [data])
        else:
            continue
        for node in nodes:
            if isinstance(node, dict) and node.get("@type") == "BreadcrumbList":
                items = node.get("itemListElement") or []
                names = [_collapse(str(i.get("name", ""))) for i in items if isinstance(i, dict)]
                return [n for n in names if n]
    return []


def _first_part(text: str) -> str:
    return _TITLE_SEPARATORS.split(_collapse(text), maxsplit=1)[0]


def _absolute_links(hrefs: list[str], base_url: str) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for href in hrefs:
        href = href.strip()
        try:
            if href.startswith("#") or urlsplit(href).scheme.lower() in _SKIPPED_SCHEMES:
                continue
            url = urldefrag(urljoin(base_url, href))[0]
            is_web = urlsplit(url).scheme in ("http", "https")
        except ValueError:
            continue
        if is_web:
            seen.setdefault(url)
    return tuple(seen)


def parse_html(html: str, base_url: str) -> ParsedPage:
    collector = _Collector()
    collector.feed(html)
    collector.close()
    crumbs = _breadcrumb_names(collector.jsonld_blocks)
    if crumbs:
        title = crumbs[-1]
    else:
        raw = collector.meta.get("og:title") or "".join(collector.title_text)
        title = _first_part(raw)
    description = _collapse(
        collector.meta.get("description") or collector.meta.get("og:description") or ""
    )
    canonical = urljoin(base_url, collector.canonical) if collector.canonical else None
    return ParsedPage(
        title=title,
        description=description,
        canonical=canonical,
        breadcrumbs=tuple(crumbs[:-1]),
        links=_absolute_links(collector.hrefs, base_url),
        toc_rel=collector.meta.get("toc_rel"),
    )
