from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Literal, Protocol
from urllib.parse import urldefrag, urljoin, urlsplit

from sitemapper.fetcher import Fetcher
from sitemapper.models import Guide, Node, Scope, SitemapEntry
from sitemapper.parse import parse_html
from sitemapper.sitemaps import _NUMBERED_RE, _OPAQUE_RE, list_index, read_sitemap
from sitemapper.urls import canonical_key, in_scope, locale_of, site_of

TocKind = Literal["json", "devsite", "sitemap"]
STRUCTURAL_SEGMENTS = frozenset(
    {"latest", "docs", "dg", "ug", "userguide", "developerguide", "devguide", "en-us"}
)
DEVSITE_FULL_NAV_LINKS = 20
MAX_DEVSITE_TABS = 5
_SKIPPED_DEVSITE_TABS = frozenset({"apis", "samples", "resources", "reference", "blog", "support"})
_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_AWS_PREFIX_RE = re.compile(r"^AWS(?=[A-Z0-9])")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_VERSION_SEGMENT_RE = re.compile(r"^(latest|\d{4}-\d{2}-\d{2})$", re.IGNORECASE)
_EXTENSION_RE = re.compile(r"\.\w+$")


class SiteAdapter(Protocol):
    @property
    def hosts(self) -> frozenset[str]: ...

    @property
    def toc_kind(self) -> TocKind: ...

    async def directory(self, scope: Scope, fetcher: Fetcher) -> tuple[str, list[Guide]]: ...

    def toc_url(self, guide: Guide) -> str | None: ...

    def toc_followup(self, guide: Guide, body: bytes, final_url: str) -> str | None: ...

    def toc_siblings(
        self, guide: Guide, body: bytes, final_url: str, scope: Scope
    ) -> list[str]: ...

    def parse_toc(self, guide: Guide, body: bytes, base_url: str, scope: Scope) -> list[Node]: ...

    def l2_url(self, guide: Guide) -> str | None: ...


# ---- names, tokens, hash


def _words(segment: str) -> list[str]:
    spaced = _CAMEL_RE.sub(" ", _AWS_PREFIX_RE.sub("AWS ", segment))
    return _WORD_RE.findall(spaced)


def _capitalise(words: Iterable[str]) -> str:
    return " ".join(w.capitalize() if w.islower() else w for w in words)


def _deslug(segment: str) -> str:
    stem = _EXTENSION_RE.sub("", segment)
    return _capitalise(w for w in re.split(r"[-_\s]+", stem) if w)


def guide_tokens(root: str, *, name: str = "", aliases: str = "", areas: Sequence[str] = ()) -> str:
    """Searchable words of a guide: name, aliases, areas and de-camel-cased root segments."""
    segments = [s for s in urlsplit(root).path.split("/") if s]
    if locale_of(root):
        segments = segments[1:]
    parts = [name, aliases, *(a.replace("_", " ") for a in areas)]
    parts += [" ".join(_words(s)) for s in segments if not _VERSION_SEGMENT_RE.match(s)]
    words = (w.lower() for part in parts for w in _WORD_RE.findall(part))
    return " ".join(dict.fromkeys(words))


def toc_hash(nodes: Sequence[Node]) -> str:
    """Hash of the parsed node list, so page bytes and lastmod never count as change."""
    rows = sorted(
        ((n.key, n.title, n.parent_key, n.depth, n.ord) for n in nodes),
        key=lambda r: (r[0], r[1], r[2] or "", r[3], r[4]),
    )
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


# ---- tree building shared by the json and devsite adapters


@dataclass(frozen=True)
class _Raw:
    depth: int
    title: str
    href: str | None
    section: bool = False


@dataclass(frozen=True)
class _Open:
    depth: int
    key: str
    title: str
    section: bool


def _build_tree(root: str, raw: Iterable[_Raw], resolve: Callable[[str], str | None]) -> list[Node]:
    """Nest `raw` items by depth. `section` items own the siblings that follow them."""
    nodes: list[Node] = []
    seen: set[str] = set()
    stack: list[_Open] = []
    for item in raw:
        url = None
        if item.href is not None:
            url = resolve(item.href)
            if url is None:
                continue
        while stack and (
            stack[-1].depth > item.depth
            or (stack[-1].depth == item.depth and (not stack[-1].section or item.section))
        ):
            stack.pop()
        key = canonical_key(url) if url else f"{root}#h{len(nodes)}"
        if key not in seen:
            seen.add(key)
            title = item.title or _deslug(urlsplit(key).path.rsplit("/", 1)[-1])
            nodes.append(
                Node(
                    url=url,
                    key=key,
                    title=title,
                    breadcrumbs=tuple(s.title for s in stack),
                    parent_key=stack[-1].key if stack else None,
                    depth=len(stack),
                    ord=len(nodes),
                )
            )
        stack.append(_Open(item.depth, key, item.title, item.section))
    return nodes


def _walk_json(items: Any, title_key: str) -> Iterator[_Raw]:
    """Iterative pre-order walk of `[{title, href, children|contents}]` trees."""
    stack: list[tuple[Iterator[Any], int]] = [(iter(items if isinstance(items, list) else []), 0)]
    while stack:
        pending, depth = stack[-1]
        item = next(pending, None)
        if item is None:
            stack.pop()
            continue
        if not isinstance(item, dict):
            continue
        href = item.get("href")
        yield _Raw(
            depth, str(item.get(title_key) or "").strip(), href if isinstance(href, str) else None
        )
        children = item.get("children") or item.get("contents")
        if isinstance(children, list):
            stack.append((iter(children), depth + 1))


def _json_body(body: bytes) -> dict[str, Any]:
    try:
        data = json.loads(body)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme or 'https'}://{parts.netloc}"


def _root_in_scope(root: str, scope: Scope) -> bool:
    """`in_scope` for a guide root, whose trailing slash an `exclude` entry may name."""
    path = urlsplit(root).path
    return in_scope(root, scope) and not any(part in path for part in scope.exclude)


def _dir_root(child: str) -> str:
    return child.rsplit("/", 1)[0] + "/"


# ---- AWS


class AwsAdapter:
    hosts = frozenset({"docs.aws.amazon.com"})
    toc_kind: Literal["json"] = "json"

    async def directory(self, scope: Scope, fetcher: Fetcher) -> tuple[str, list[Guide]]:
        url = f"{_origin(scope.root)}/sitemap_index.xml"
        _, entries = await read_sitemap(url, fetcher)
        guides: dict[str, Guide] = {}
        for entry in entries:
            child = entry.loc
            if locale_of(child) or "/site_map/" in child or not in_scope(child, scope):
                continue
            root = _dir_root(child)
            if root not in guides:
                first = next(s for s in urlsplit(root).path.split("/") if s)
                name = _capitalise(_words(first))
                guides[root] = Guide(
                    site=site_of(root), root=root, name=name, tokens=guide_tokens(root, name=name)
                )
        return url, list(guides.values())

    def toc_url(self, guide: Guide) -> str | None:
        return guide.root + "toc-contents.json"

    def toc_followup(self, guide: Guide, body: bytes, final_url: str) -> str | None:
        return None

    def toc_siblings(self, guide: Guide, body: bytes, final_url: str, scope: Scope) -> list[str]:
        return []

    def parse_toc(self, guide: Guide, body: bytes, base_url: str, scope: Scope) -> list[Node]:
        def resolve(href: str) -> str | None:
            url = urldefrag(urljoin(base_url, href))[0]
            return url if url.startswith("http") and in_scope(url, scope) else None

        raw = _walk_json(_json_body(body).get("contents"), "title")
        return _build_tree(guide.root, raw, resolve)

    def l2_url(self, guide: Guide) -> str | None:
        return guide.root + "sitemap.xml"


# ---- Microsoft Learn


class LearnAdapter:
    hosts = frozenset({"learn.microsoft.com"})
    toc_kind: Literal["json"] = "json"

    async def directory(self, scope: Scope, fetcher: Fetcher) -> tuple[str, list[Guide]]:
        locale = scope.locale or "en-us"
        url = f"{_origin(scope.root)}/{locale}/azure/bread/toc.json"
        fetched = await fetcher.get(url, kind="toc")
        if fetched is None or fetched.status != 200:
            return url, []
        guides: dict[str, Guide] = {}
        for item in _walk_json(_json_body(fetched.body).get("items"), "toc_title"):
            if not item.href or not item.title:
                continue
            root = canonical_key(urljoin(url, item.href)) + "/"
            if root in guides or not _root_in_scope(root, scope) or root == scope.root:
                continue
            guides[root] = Guide(
                site=site_of(root),
                root=root,
                name=item.title,
                tokens=guide_tokens(root, name=item.title),
            )
        return url, list(guides.values())

    def toc_url(self, guide: Guide) -> str | None:
        return guide.root + "toc.json"

    def toc_followup(self, guide: Guide, body: bytes, final_url: str) -> str | None:
        return None

    def toc_siblings(self, guide: Guide, body: bytes, final_url: str, scope: Scope) -> list[str]:
        return []

    def parse_toc(self, guide: Guide, body: bytes, base_url: str, scope: Scope) -> list[Node]:
        def resolve(href: str) -> str | None:
            url = canonical_key(urljoin(base_url, href))
            return url if url.startswith("http") and in_scope(url, scope) else None

        raw = _walk_json(_json_body(body).get("items"), "toc_title")
        return _build_tree(guide.root, raw, resolve)

    def l2_url(self, guide: Guide) -> str | None:
        return None


# ---- Google devsite


@dataclass(frozen=True)
class _DevsitePage:
    items: list[_Raw]
    nav_hrefs: list[str]
    bars: list[tuple[bool, list[str]]]


def _classes(attrs: list[tuple[str, str | None]]) -> list[str]:
    return next((v or "" for k, v in attrs if k == "class"), "").split()


class _DevsiteParser(HTMLParser):
    """Collects the book-nav entries and the tab bars of a devsite page."""

    def __init__(self) -> None:
        super().__init__()
        self.page = _DevsitePage([], [], [])
        self._nav_depth = 0
        self._skipping: list[bool] = []
        self._sections: list[bool] = []
        self._title: tuple[str, str | None] | None = None
        self._nested = 0
        self._text: list[str] = []
        self._bar: tuple[bool, list[str]] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = _classes(attrs)
        href = next((v for k, v in attrs if k == "href"), None)
        if tag == "devsite-tabs":
            self._bar = ("lower-tabs" in classes, [])
        elif tag == "a" and self._bar is not None and href:
            self._bar[1].append(href)
        if tag == "nav" and (self._nav_depth or "devsite-book-nav" in classes):
            self._nav_depth += 1
        if not self._nav_depth:
            return
        if tag == "ul":
            self._skipping.append("devsite-nav-responsive-tabs" in classes)
        elif tag == "li":
            self._sections.append("devsite-nav-heading" in classes)
        elif self._title is not None:
            self._nested += tag == self._title[0]
        elif tag in ("a", "div", "span") and "devsite-nav-title" in classes and self._sections:
            if tag == "a" and href:
                self.page.nav_hrefs.append(href)
            if not any(self._skipping):
                self._title, self._nested, self._text = (tag, href), 0, []

    def handle_endtag(self, tag: str) -> None:
        if tag == "devsite-tabs" and self._bar is not None:
            self.page.bars.append(self._bar)
            self._bar = None
        if not self._nav_depth:
            return
        if self._title is not None and tag == self._title[0]:
            if self._nested:
                self._nested -= 1
            else:
                title = " ".join("".join(self._text).split())
                if title:
                    depth = len(self._sections)
                    self.page.items.append(_Raw(depth, title, self._title[1], self._sections[-1]))
                self._title = None
        elif tag == "ul" and self._skipping:
            self._skipping.pop()
        elif tag == "li" and self._sections:
            self._sections.pop()
        elif tag == "nav":
            self._nav_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._title is not None:
            self._text.append(data)


def _parse_devsite(body: bytes) -> _DevsitePage:
    parser = _DevsiteParser()
    parser.feed(body.decode("utf-8", errors="replace"))
    parser.close()
    return parser.page


def _product_prefix(root: str) -> str:
    first = next((s for s in urlsplit(root).path.split("/") if s), "")
    return f"/{first}"


def _under(key: str, prefix: str) -> bool:
    return urlsplit(key).path.startswith(prefix + "/")


def _lower_bar_keys(page: _DevsitePage, base: str) -> set[str]:
    return {canonical_key(urljoin(base, h)) for lower, hrefs in page.bars if lower for h in hrefs}


class DevsiteAdapter:
    hosts = frozenset(
        {
            "docs.cloud.google.com",
            "cloud.google.com",
            "developers.google.com",
            "firebase.google.com",
        }
    )
    toc_kind: Literal["devsite"] = "devsite"

    async def directory(self, scope: Scope, fetcher: Fetcher) -> tuple[str, list[Guide]]:
        url = f"{_origin(scope.root)}/docs"
        fetched = await fetcher.get(url, kind="toc")
        if fetched is None or fetched.status != 200:
            return url, []
        page = parse_html(fetched.body.decode("utf-8", errors="replace"), fetched.final_url)
        guides: dict[str, Guide] = {}
        for link in page.links:
            segments = [s for s in urlsplit(link).path.split("/") if s]
            if len(segments) < 2 or segments[-1] != "docs":
                continue
            root = f"https://{site_of(canonical_key(link))}/{'/'.join(segments)}/"
            if root in guides or not _root_in_scope(root, scope):
                continue
            name = " ".join(_deslug(s) for s in segments[:-1])
            guides[root] = Guide(
                site=site_of(root), root=root, name=name, tokens=guide_tokens(root, name=name)
            )
        return url, list(guides.values())

    def toc_url(self, guide: Guide) -> str | None:
        return guide.root

    def toc_followup(self, guide: Guide, body: bytes, final_url: str) -> str | None:
        page = _parse_devsite(body)
        root_key = canonical_key(guide.root)
        prefix = _product_prefix(guide.root)
        links = [canonical_key(urljoin(final_url, h)) for h in page.nav_hrefs]
        if sum(_under(k, prefix) for k in links) >= DEVSITE_FULL_NAV_LINKS:
            return None
        for _, hrefs in page.bars:
            resolved = [urljoin(final_url, h) for h in hrefs]
            if len(resolved) >= 2 and canonical_key(resolved[0]) == root_key:
                return resolved[1]
        for link in (urljoin(final_url, h) for h in page.nav_hrefs):
            key = canonical_key(link)
            if key != root_key and key.startswith(root_key + "/"):
                return link
        return None

    def toc_siblings(self, guide: Guide, body: bytes, final_url: str, scope: Scope) -> list[str]:
        page = _parse_devsite(body)
        root_key = canonical_key(guide.root)
        seen = {canonical_key(final_url), root_key}
        out: list[str] = []
        for lower, hrefs in page.bars:
            if not lower:
                continue
            for href in hrefs:
                url = urldefrag(urljoin(final_url, href))[0]
                key = canonical_key(url)
                tail = key.rsplit("/", 1)[-1].lower()
                if (
                    key in seen
                    or tail in _SKIPPED_DEVSITE_TABS
                    or not key.startswith(root_key + "/")
                    or not in_scope(url, scope)
                ):
                    continue
                seen.add(key)
                out.append(url)
                if len(out) >= MAX_DEVSITE_TABS:
                    return out
        return out

    def parse_toc(self, guide: Guide, body: bytes, base_url: str, scope: Scope) -> list[Node]:
        page = _parse_devsite(body)
        prefix = _product_prefix(guide.root)
        skipped = _lower_bar_keys(page, base_url) | {canonical_key(guide.root)}

        def resolve(href: str) -> str | None:
            url = urldefrag(urljoin(base_url, href))[0]
            ok = in_scope(url, scope) and _under(canonical_key(url), prefix)
            return url if ok and canonical_key(url) not in skipped else None

        return _build_tree(guide.root, page.items, resolve)

    def l2_url(self, guide: Guide) -> str | None:
        return None


# ---- any other site: the sitemap is the tree


def path_hierarchy(urls: Iterable[str], root: str) -> dict[str, tuple[str, ...]]:
    """Ancestor titles of each url, from its path below `root`."""
    return {u: tuple(_deslug(s) for s in _ancestors(u, root) if not _structural(s)) for u in urls}


def _structural(segment: str) -> bool:
    return segment.lower() in STRUCTURAL_SEGMENTS


def _below_root(url: str, root: str) -> list[str]:
    path, root_path = urlsplit(url).path, urlsplit(root).path
    rel = path[len(root_path) :] if path.startswith(root_path) else path
    return [s for s in rel.split("/") if s]


def _page_segments(url: str, root: str) -> tuple[list[str], str | None]:
    """The directory segments above the page, and the segment that names the page."""
    segments = _below_root(url, root)
    if segments and _EXTENSION_RE.sub("", segments[-1]).lower() == "index":
        segments = segments[:-1]
    return (segments[:-1], segments[-1]) if segments else ([], None)


def _ancestors(url: str, root: str) -> list[str]:
    return _page_segments(url, root)[0]


def nodes_from_entries(
    guide: Guide,
    entries: Sequence[SitemapEntry],
    scope: Scope,
    *,
    source: Literal["toc", "sitemap"] = "toc",
) -> list[Node]:
    """Build nodes from sitemap entries; `toc` adds heading nodes for directories."""
    pages: dict[str, SitemapEntry] = {}
    for entry in entries:
        if in_scope(entry.loc, scope):
            pages.setdefault(canonical_key(entry.loc), entry)
    nodes: list[Node] = []
    headings: dict[str, str] = {}
    base = guide.root.rstrip("/")
    for key, entry in pages.items():
        directories, leaf = _page_segments(entry.loc, guide.root)
        crumbs: list[str] = []
        parent: str | None = None
        for i, segment in enumerate(directories):
            if _structural(segment):
                continue
            if source == "toc":
                dir_key = canonical_key(f"{base}/{'/'.join(directories[: i + 1])}")
                if dir_key in pages:
                    parent = dir_key
                else:
                    parent = headings.get(dir_key) or _add_heading(
                        nodes, headings, dir_key, guide.root, segment, crumbs, parent
                    )
            crumbs.append(_deslug(segment))
        title = _deslug(leaf) if leaf else guide.name
        nodes.append(
            Node(
                url=entry.loc,
                key=key,
                title=title,
                breadcrumbs=tuple(crumbs),
                parent_key=parent,
                depth=len(crumbs) if source == "toc" else 0,
                ord=len(nodes),
                lastmod=entry.lastmod,
                source=source,
            )
        )
    return nodes


def _add_heading(
    nodes: list[Node],
    headings: dict[str, str],
    dir_key: str,
    root: str,
    segment: str,
    crumbs: list[str],
    parent: str | None,
) -> str:
    key = f"{root}#h{len(nodes)}"
    nodes.append(
        Node(
            url=None,
            key=key,
            title=_deslug(segment),
            breadcrumbs=tuple(crumbs),
            parent_key=parent,
            depth=len(crumbs),
            ord=len(nodes),
        )
    )
    headings[dir_key] = key
    return key


class GenericAdapter:
    hosts: frozenset[str] = frozenset()
    toc_kind: Literal["sitemap"] = "sitemap"

    async def directory(self, scope: Scope, fetcher: Fetcher) -> tuple[str, list[Guide]]:
        url, children = await list_index(scope, fetcher)
        groups: dict[str, list[tuple[str, str | None]]] = {}
        for child, lastmod in children:
            groups.setdefault(self._root_of(child, scope), []).append((child, lastmod))
        guides = [self._guide(root, kids, scope) for root, kids in groups.items()]
        return url or "", guides

    @staticmethod
    def _root_of(child: str, scope: Scope) -> str:
        name = urlsplit(child).path.rsplit("/", 1)[-1]
        opaque = _OPAQUE_RE.match(name) or _NUMBERED_RE.match(name)
        return scope.root if opaque else _dir_root(child)

    @staticmethod
    def _guide(root: str, kids: list[tuple[str, str | None]], scope: Scope) -> Guide:
        last = next((s for s in reversed(urlsplit(root).path.split("/")) if s), "")
        name = _deslug(last) if last else (urlsplit(root).hostname or root)
        stamps = [lastmod for _, lastmod in kids]
        return Guide(
            site=site_of(scope.root),
            root=root,
            name=name,
            tokens=guide_tokens(root, name=name),
            index_lastmod="|".join(s or "" for s in stamps) if any(stamps) else None,
            sitemaps=tuple(child for child, _ in kids),
        )

    def toc_url(self, guide: Guide) -> str | None:
        return guide.sitemaps[0] if guide.sitemaps else None

    def toc_followup(self, guide: Guide, body: bytes, final_url: str) -> str | None:
        return None

    def toc_siblings(self, guide: Guide, body: bytes, final_url: str, scope: Scope) -> list[str]:
        return []

    def parse_toc(self, guide: Guide, body: bytes, base_url: str, scope: Scope) -> list[Node]:
        return []

    def l2_url(self, guide: Guide) -> str | None:
        return None


_AWS = AwsAdapter()
_LEARN = LearnAdapter()
_DEVSITE = DevsiteAdapter()
_GENERIC = GenericAdapter()


def adapter_for(host: str) -> SiteAdapter:
    for adapter in (_AWS, _LEARN, _DEVSITE):
        if host.lower() in adapter.hosts:
            return adapter
    return _GENERIC
