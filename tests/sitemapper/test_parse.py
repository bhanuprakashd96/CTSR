from __future__ import annotations

import re
from pathlib import Path

from sitemapper.parse import parse_html

FIXTURES = Path(__file__).parent / "fixtures"
BASE = "https://docs.cloud.google.com/run/docs/overview/what-is-cloud-run"


def test_live_devsite_title_with_nbsp_is_stripped() -> None:
    page = parse_html((FIXTURES / "devsite_page.html").read_text(), BASE)
    assert page.title == "What is Cloud Run"
    assert page.breadcrumbs == ("Cloud Run",)


def test_nbsp_separator_in_og_title_and_title_tag_is_stripped() -> None:
    html = (Path(FIXTURES) / "devsite_page.html").read_text()
    html = re.sub(r"<script[^>]*ld\+json.*?</script>", "", html, flags=re.S)
    assert "application/ld+json" not in html
    assert parse_html(html, BASE).title == "What is Cloud Run"


def test_nbsp_separator_in_title_tag_alone_is_stripped() -> None:
    html = "<title>What is Cloud Run &nbsp;|&nbsp; Google Cloud Documentation</title>"
    assert parse_html(html, BASE).title == "What is Cloud Run"


def test_canonical_meta_and_toc_rel() -> None:
    html = (
        "<html><head><title>Intro - Azure Foo | Microsoft Learn</title>"
        '<link rel="canonical" href="/en-us/azure/foo/intro">'
        '<meta name="description" content="  A  short\n summary ">'
        '<meta name="toc_rel" content="../toc.json"></head></html>'
    )
    page = parse_html(html, "https://learn.microsoft.com/en-us/azure/foo/intro")
    assert page.title == "Intro"
    assert page.canonical == "https://learn.microsoft.com/en-us/azure/foo/intro"
    assert page.description == "A short summary"
    assert page.toc_rel == "../toc.json"
    assert page.breadcrumbs == ()


def test_og_title_beats_title_tag() -> None:
    html = '<head><meta property="og:title" content="Og Name | Site"><title>Other</title></head>'
    assert parse_html(html, BASE).title == "Og Name"


def test_relative_links_become_absolute_and_junk_dropped() -> None:
    html = (
        '<a href="../b">b</a><a href="/c">c</a><a href="mailto:x@y.z">m</a>'
        '<a href="javascript:void(0)">j</a><a href="#x">x</a><a href="/c">dup</a>'
        '<a href="//example.com/d">d</a><a>none</a>'
    )
    page = parse_html(html, "https://h.example/a/b/page")
    assert page.links == (
        "https://h.example/a/b",
        "https://h.example/c",
        "https://example.com/d",
    )


def test_empty_html_gives_empty_fields() -> None:
    page = parse_html("", BASE)
    assert (page.title, page.description, page.canonical, page.toc_rel) == ("", "", None, None)


def test_malformed_href_is_skipped_not_raised() -> None:
    html = '<a href="http://[foo">bad</a><a href="/ok">ok</a>'
    page = parse_html(html, "https://example.com/")
    assert page.links == ("https://example.com/ok",)


def test_non_object_jsonld_is_skipped() -> None:
    html = (
        '<title>Fallback | Site</title><script type="application/ld+json">"str"</script>'
        '<script type="application/ld+json">5</script>'
    )
    assert parse_html(html, "https://example.com/").title == "Fallback"
