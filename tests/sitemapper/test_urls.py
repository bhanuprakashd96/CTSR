import ast
from datetime import UTC, datetime
from pathlib import Path

import pytest

from sitemapper.models import MapConfig, Node, Scope
from sitemapper.urls import (
    canonical_key,
    in_scope,
    locale_of,
    normalise,
    parse_lastmod,
    site_of,
)


def test_normalise_drops_noise_params_keeps_view() -> None:
    noisy = "https://docs.cloud.google.com/run/docs/x?hl=de&authuser=1"
    assert normalise(noisy) == normalise("https://docs.cloud.google.com/run/docs/x/")
    assert "view=azure-python" in normalise("https://learn.microsoft.com/x?view=azure-python&toc=1")
    learn = "https://learn.microsoft.com/en-us/azure/cosmos-db/partitioning"
    assert normalise(f"{learn}?context=%2Fazure%2Fcosmos-db%2Fcontext%2Fcontext") == normalise(
        learn
    )


def test_normalise_basics() -> None:
    assert normalise("HTTP://Example.TEST:443/a/b/?z=1&a=2&utm_source=x&WT.mc_id=q#frag") == (
        "https://example.test/a/b?a=2&z=1"
    )
    assert normalise("https://example.test/") == "https://example.test"


def test_canonical_key_aliases() -> None:
    assert canonical_key("https://cloud.google.com/run/docs") == canonical_key(
        "https://docs.cloud.google.com/run/docs"
    )
    assert canonical_key("https://learn.microsoft.com/azure/x") == canonical_key(
        "https://learn.microsoft.com/en-us/azure/x"
    )
    assert canonical_key("https://learn.microsoft.com/de-de/azure/x").endswith("/de-de/azure/x")


def test_root_path_scope_does_not_match_sibling_prefix() -> None:
    azure = Scope(root="https://learn.microsoft.com/en-us/azure/")
    assert in_scope("https://learn.microsoft.com/en-us/azure/storage/x", azure)
    assert not in_scope("https://learn.microsoft.com/en-us/azure-sphere/x", azure)
    lam = Scope(root="https://docs.aws.amazon.com/lambda/latest/dg")
    assert not in_scope("https://docs.aws.amazon.com/lambda/latest/dg-old/x", lam)
    assert in_scope("https://docs.aws.amazon.com/lambda/latest/dg/x.html", lam)
    assert in_scope("https://docs.aws.amazon.com/lambda/latest/dg", lam)


def test_scope_forces_trailing_slash() -> None:
    assert Scope(root="https://example.test/docs").root == "https://example.test/docs/"


def test_scope_modes_and_include_exclude() -> None:
    domain = Scope(root="https://example.test/docs/", mode="domain")
    assert in_scope("https://example.test/blog/x", domain)
    assert not in_scope("https://other.test/docs/x", domain)
    subs = Scope(root="https://example.test/", mode="subdomains")
    assert in_scope("https://api.example.test/x", subs)
    assert not in_scope("https://badexample.test/x", subs)
    scoped = Scope(
        root="https://learn.microsoft.com/en-us/azure/",
        include=("/storage/",),
        exclude=("/azure/templates/",),
    )
    assert in_scope("https://learn.microsoft.com/en-us/azure/storage/x", scoped)
    assert not in_scope("https://learn.microsoft.com/en-us/azure/aks/x", scoped)
    both = Scope(root="https://learn.microsoft.com/en-us/azure/", exclude=("/azure/templates/",))
    assert not in_scope("https://learn.microsoft.com/en-us/azure/templates/x", both)


def test_locale_filter_handles_underscore_and_script_locales() -> None:
    for seg in ("ja_jp", "pt_br", "de-de", "sr-latn-rs"):
        assert locale_of(f"https://docs.aws.amazon.com/{seg}/lambda/") == seg
    assert locale_of("https://docs.cloud.google.com/run/docs") is None
    aws = Scope(root="https://docs.aws.amazon.com/", locale="en-us")
    assert not in_scope("https://docs.aws.amazon.com/ja_jp/lambda/latest/dg/x.html", aws)
    assert in_scope("https://docs.aws.amazon.com/lambda/latest/dg/x.html", aws)


@pytest.mark.parametrize(
    "slug", ["app-mesh", "emr-on-eks", "iot-mi", "sdk-for-go", "sdk-for-java", "web-risk"]
)
def test_aws_guides_that_look_like_locales_are_not_locales(slug: str) -> None:
    assert locale_of(f"https://docs.aws.amazon.com/{slug}/latest/userguide/x.html") is None
    aws = Scope(root="https://docs.aws.amazon.com/", locale="en-us")
    assert in_scope(f"https://docs.aws.amazon.com/{slug}/latest/userguide/x.html", aws)


def test_parse_lastmod_accepts_date_and_datetime() -> None:
    assert parse_lastmod("2026-12-01") == datetime(2026, 12, 1, tzinfo=UTC)
    expected = datetime(2026, 12, 5, 4, 38, 5, tzinfo=UTC)
    assert parse_lastmod("2026-12-05T04:38:05+00:00") == expected
    assert parse_lastmod("2026-12-05T04:38:05Z") == expected
    assert parse_lastmod("2026-12-05T06:38:05+02:00") == expected
    assert parse_lastmod(None) is None
    assert parse_lastmod("junk") is None


def test_directory_index_url_keeps_original_form() -> None:
    original = "https://example.test/docs/guide/index.html?utm_source=x"
    key = canonical_key(original)
    assert key == "https://example.test/docs/guide"
    assert Node(url=original, key=key, title="Guide").url == original


def test_site_of() -> None:
    assert site_of("https://Docs.AWS.amazon.com/lambda/") == "docs.aws.amazon.com"


def test_crawl_and_render_default_false() -> None:
    cfg = MapConfig()
    assert cfg.crawl is False
    assert cfg.render is False
    assert cfg.load_budget_s == 10.0
    assert cfg.cache_max_mb == 100


def test_sitemapper_imports_no_csa_or_llm() -> None:
    banned = ("csa", "langchain", "google.genai", "anthropic", "openai")
    root = Path(__file__).resolve().parents[2] / "src" / "sitemapper"
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for name in names:
                assert not any(name == b or name.startswith(b + ".") for b in banned), (
                    path,
                    name,
                )
