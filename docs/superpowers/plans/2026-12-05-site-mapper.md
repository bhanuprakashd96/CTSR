# Site Mapper Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Given a root URL, discover and map every documentation page of a site, with its title, hierarchy, breadcrumbs and last-modified date, into a local searchable index. The mapper must work for any site and must also give CTSR's agents an accurate, token-cheap way to navigate the AWS, Azure and GCP docs.

**Architecture:** `sitemapper` is a standalone package in `src/sitemapper/` that never imports `csa`. Discovery runs in layers, cheapest first:
1. Sitemaps: robots.txt → sitemap index → child sitemaps. Always on.
2. Publisher tables of contents, for titles and hierarchy. Always on.
3. A bounded crawl of internal links. **Opt-in: `crawl: false` by default.**
4. Headless-browser rendering. **Opt-in: `render: false` by default.**

Every layer writes `PageRecord`s into one SQLite file with an FTS5 index. CTSR builds its three cloud maps offline (`csa docs map`) with crawl and render off. A run only reads the map, through a `browse_docs` tool and through evidence and freshness checks.

**Tech Stack:** Python 3.11. httpx (already a dependency). Stdlib only for the rest: `xml.etree`, `gzip`, `html.parser`, `urllib.robotparser`, and `sqlite3` with FTS5 (checked available under `uv run`). Playwright is an optional extra (`sitemapper[render]`), installed only by whoever turns `render` on. pytest runs on `httpx.MockTransport` fixtures, with no network.

**Spec:** There is no separate spec. The binding decisions come from the 2026-12-05 conversation and are recorded in Global Constraints:
- a root URL in, a full URL map out, with titles and hierarchy as well as URLs;
- reusable for other sites, so crawl and render exist, but they are parameters in config, `false` by default;
- for CTSR, sitemaps and publisher TOCs only: no full crawl, no headless browser, no Markdown/RAG page store, no graph view;
- CTSR agents stay optimised for input tokens.

## Global Constraints

- Branch `feat/site-mapper`, cut from `feat/csa-stage2` after Stage 2 lands. Never force-push. POC: no security work beyond the politeness rules below.
- `src/sitemapper/` has no `csa` imports. Add it to `[tool.hatch.build.targets.wheel] packages`, and add the script `sitemapper = "sitemapper.cli:main"`.
- No new runtime dependency. Playwright appears only in `[project.optional-dependencies] render = ["playwright>=1.48"]` and is imported lazily inside `render.py`.
- **Opt-in layers.** `CrawlConfig.crawl: bool = False` and `CrawlConfig.render: bool = False`. The CLI flags are `--crawl` and `--render`, and they turn the layers on. In CTSR's `docs_map` YAML the keys are `crawl: false` and `render: false`. With both off, the mapper fetches only robots.txt, sitemaps and TOC files, never content pages. `render: true` has no effect unless `crawl: true`, and the mapper logs a warning when that happens.
- Politeness defaults (fields of `CrawlConfig`):
  - `user_agent="sitemapper/0.1 (+docs mapping)"`, with no user or organisation details;
  - honour robots.txt `Disallow` and `Crawl-delay`;
  - `concurrency=4`, `rate_per_host=2.0` requests/s, `timeout_s=15`;
  - `max_retries=2`, with exponential backoff and jitter on 429/5xx/timeouts, and `Retry-After` honoured.
- Scope modes (`Scope`): `root_path` (default: only URLs under the root's path), `domain`, `subdomains`. `include`/`exclude` are regex tuples applied after scope. `locale` (e.g. `"en-us"`), when set, drops URLs whose path carries another `xx-yy` locale segment.
- Limits: `max_pages=200_000`, `max_depth=6` (crawl only), `max_sitemaps=20_000`. Every cap that stops discovery is logged with a count. Nothing is truncated silently.
- Incremental: a child sitemap is re-fetched only when its `<lastmod>` changes. Crawled pages use conditional GET (`ETag`/`Last-Modified`). Upserts key on the canonical URL, so a rerun never duplicates rows.
- `PageRecord` fields, exactly:
  - `url`, `canonical_url`, `site`, `title`, `description`, `parent_url`;
  - `breadcrumbs: tuple[str, ...]`, `section`, `tags: tuple[str, ...]`;
  - `lastmod: date | None`, `last_crawled: datetime | None`, `content_hash: str | None`, `status: int | None`;
  - `source: Literal["sitemap", "toc", "crawl", "render"]`.
- Internal links (crawl only) go in a separate `links(src, dst)` table.
- No page bodies are stored. `content_hash` is a sha256 of the parsed text and exists only for change detection.
- CTSR input-token rule: `browse_docs` returns at most `BROWSE_LIMIT = 15` hits. Each hit is `title`, breadcrumbs joined with `" › "`, `url` and `lastmod`, and nothing else.
- CTSR runs never fetch for the map. A missing or empty map makes `browse_docs` return `UNVERIFIED` with the hint `run: csa docs map --cloud <cloud>`, and the map-based checks are skipped rather than failed.
- Gate before every commit: `uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest -q`. Live tests are gated by `CSA_LIVE=1`.

## Review Focus

1. **A huge sitemap index** (AWS has 13,810 child sitemaps). Children outside the scope are never fetched. Test: `test_out_of_scope_child_sitemaps_are_not_fetched` (Task 3).
2. **A sitemap URL that returns HTML, broken XML or gzip.** Gzip is decoded. HTML and broken XML are skipped with a logged warning, and the run continues. Test: `test_bad_sitemaps_are_skipped_and_gzip_is_read` (Task 3).
3. **Default config fetches no content pages.** With `crawl` and `render` left at their defaults, the only requests are robots.txt, sitemaps and TOC files. Test: `test_defaults_fetch_no_content_pages` (Task 9).
4. **robots.txt `Disallow`, `Crawl-delay` and 429 responses.** Disallowed URLs are never requested, the delay is respected, and a 429 waits for `Retry-After`. Test: `test_robots_and_429_are_obeyed` (Task 2).
5. **An interrupted run started again.** No duplicate rows appear, and unchanged child sitemaps are not fetched again. Test: `test_rerun_is_incremental` (Task 9).

---

### Task 1: Package, models, URL rules

**Files:**
- Create: `src/sitemapper/__init__.py`, `src/sitemapper/models.py`, `src/sitemapper/urls.py`
- Modify: `pyproject.toml` (package list, script, `render` extra)
- Test: `tests/sitemapper/test_urls.py`

**Interfaces:**
- Produces:
  - `PageRecord`: a frozen pydantic model with the fields in Global Constraints.
  - `Scope(root: str, mode: Literal["root_path","domain","subdomains"]="root_path", include: tuple[str,...]=(), exclude: tuple[str,...]=(), locale: str | None = None)`.
  - `CrawlConfig`: the politeness fields, the limits, `crawl: bool = False` and `render: bool = False`.
  - `normalise(url: str) -> str`: lower-cases the scheme and host, drops the fragment and default port, keeps the query, and strips a trailing slash except on the root path.
  - `in_scope(url: str, scope: Scope) -> bool`.
  - `site_of(url: str) -> str`: returns the host.

- [ ] **Step 1: Write the failing tests.**
  - `test_normalise_drops_fragment_and_trailing_slash`: `normalise("HTTPS://Docs.AWS.amazon.com/lambda/latest/dg/welcome.html#x") == "https://docs.aws.amazon.com/lambda/latest/dg/welcome.html"` and `normalise("https://a.com/x/") == "https://a.com/x"`.
  - `test_root_path_scope`: with root `https://docs.aws.amazon.com/lambda/latest/dg/`, `.../dg/foo.html` is in scope and `.../lambda/latest/api/x.html` is not.
  - `test_locale_filter_drops_other_locales`: with `locale="en-us"`, `https://learn.microsoft.com/de-de/azure/x` is out of scope and `/en-us/azure/x` is in.
  - `test_exclude_regex_wins_over_scope`.
  - `test_crawl_and_render_default_false`: `CrawlConfig().crawl is False and CrawlConfig().render is False`.
- [ ] **Step 2:** Run `uv run pytest tests/sitemapper/test_urls.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement with `urllib.parse`. A path segment counts as a locale when it matches `^[a-z]{2}-[a-z]{2}$`, case-insensitively.
- [ ] **Step 4:** Run the tests: PASS. Run the full gate.
- [ ] **Step 5:** Commit `feat(sitemapper): models, scope and url normalisation`.

### Task 2: Polite fetcher

**Files:**
- Create: `src/sitemapper/fetcher.py`
- Test: `tests/sitemapper/test_fetcher.py`

**Interfaces:**
- Consumes: `CrawlConfig`, `site_of`.
- Produces:
  - `Fetched(url: str, final_url: str, status: int, content_type: str, body: bytes, etag: str | None, last_modified: str | None, not_modified: bool)`.
  - `class Fetcher`:
    - `__init__(self, config: CrawlConfig, client: httpx.AsyncClient)`;
    - `async def allowed(self, url: str) -> bool`, which reads robots.txt once per host and caches it;
    - `async def get(self, url: str, *, etag: str | None = None, last_modified: str | None = None) -> Fetched | None`, which returns `None` when the URL is disallowed or still fails after the retries;
    - `async def sitemaps_for(self, host: str) -> list[str]`, which returns the robots.txt `Sitemap:` lines.

- [ ] **Step 1: Write the failing tests** (MockTransport).
  - `test_robots_and_429_are_obeyed`:
    - a `Disallow: /private` URL is never requested (the transport records the calls);
    - with `Crawl-delay: 1`, two requests are at least 1 s apart (monkeypatch the clock and `asyncio.sleep`);
    - a 429 with `Retry-After: 2` sleeps 2 s and then succeeds.
  - `test_gzip_body_is_returned_decoded`.
  - `test_conditional_get_returns_not_modified_on_304`.
  - `test_retries_stop_at_max_retries`: a 503 that keeps repeating gives exactly 3 calls, then `None`.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement with `urllib.robotparser.RobotFileParser.parse`, over robots.txt text fetched through the same client. Per host, use an `asyncio.Semaphore(config.concurrency)` and a minimum interval of `max(1/rate_per_host, crawl_delay)`. The backoff is `min(2**attempt + jitter, 30)` seconds, or the `Retry-After` value.
- [ ] **Step 4:** Run the tests and the gate: PASS.
- [ ] **Step 5:** Commit `feat(sitemapper): polite fetcher with robots, rate limits and retries`.

### Task 3: Sitemap discovery

**Files:**
- Create: `src/sitemapper/sitemaps.py`
- Test: `tests/sitemapper/test_sitemaps.py`, plus fixtures in `tests/sitemapper/fixtures/`: an index, a child, a gzip child and an HTML 200 response.

**Interfaces:**
- Consumes: `Fetcher`, `Scope`, `in_scope`, `normalise`.
- Produces:
  - `SitemapEntry(loc: str, lastmod: date | None)`.
  - `async def discover(root: str, scope: Scope, fetcher: Fetcher, *, known: Mapping[str, date | None], max_sitemaps: int) -> AsyncIterator[tuple[str, date | None, list[SitemapEntry]]]`. It yields `(child_sitemap_url, child_lastmod, in_scope_entries)` for every child that has changed and might be in scope.
  - The root's sitemaps are the robots.txt `Sitemap:` lines, falling back to `{origin}/sitemap.xml` and then `{origin}/sitemap_index.xml`.

- [ ] **Step 1: Write the failing tests.**
  - `test_out_of_scope_child_sitemaps_are_not_fetched`: the index lists `/lambda/latest/dg/sitemap.xml` and `/s3/latest/userguide/sitemap.xml`. With root `/lambda/latest/dg/`, only the lambda child is requested.
  - `test_child_with_uninformative_path_is_fetched_and_its_urls_filtered`: a child named like `sitemap_3_of_80.xml` is fetched, and only its in-scope `<loc>`s are yielded.
  - `test_bad_sitemaps_are_skipped_and_gzip_is_read`.
  - `test_unchanged_child_is_skipped`: when `known` holds the same lastmod, no request is made.
  - `test_max_sitemaps_cap_is_logged`: `caplog` contains `"max_sitemaps"`.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement. Before fetching a child, prune it when its path names a different prefix from the root path. Fetch it when the path says nothing about scope. Parse with `xml.etree.ElementTree.fromstring` and match on local names, so any namespace works. Decompress the body when it starts with `\x1f\x8b`.
- [ ] **Step 4:** Run the tests and the gate.
- [ ] **Step 5:** Commit `feat(sitemapper): robots-driven sitemap discovery with scope pruning`.

### Task 4: Store and search

**Files:**
- Create: `src/sitemapper/store.py`
- Test: `tests/sitemapper/test_store.py`

**Interfaces:**
- Consumes: `PageRecord`.
- Produces:
  - `PageHit(title: str, breadcrumbs: tuple[str, ...], url: str, lastmod: date | None)`.
  - `class MapStore`:
    - `__init__(self, path: Path, *, read_only: bool = False)`. It creates these tables: `pages`; `pages_fts` (FTS5 over title, breadcrumbs, url tokens and description); `links`; `sitemaps(url, lastmod)`; `fetch_state(url, etag, last_modified)`.
    - `upsert(self, records: Iterable[PageRecord]) -> int`. A non-null new value wins over a null one, field by field.
    - `add_links(self, src: str, dsts: Iterable[str]) -> None`.
    - `sitemap_state(self) -> dict[str, date | None]` and `set_sitemap(self, url: str, lastmod: date | None) -> None`.
    - `search(self, query: str, *, limit: int = 15, site: str | None = None, prefix: str | None = None) -> list[PageHit]`. It ranks by bm25 with weights title 5, breadcrumbs 3, url 2, description 1.
    - `get(self, url: str) -> PageRecord | None`.
    - `contains(self, url: str) -> bool`, which checks the normalised URL.
    - `covers(self, url: str) -> bool`, which is true when any stored page shares the URL's site and its first two path segments.
    - `stats(self) -> dict[str, int]`.

- [ ] **Step 1: Write the failing tests.**
  - `test_upsert_merges_fields_and_never_duplicates`: a sitemap record with lastmod only, then a TOC record with title and breadcrumbs, gives one row holding all of them.
  - `test_search_ranks_title_over_url`: for the query `"memory"`, a page titled "Configure memory" outranks a page that has "memory" only in its URL.
  - `test_search_url_tokens_split_on_punctuation`: `configuration-memory.html` matches `memory`.
  - `test_contains_and_covers`.
  - `test_read_only_store_rejects_writes`.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement with `sqlite3` in WAL mode. Read-only opens use `file:{path}?mode=ro` with `uri=True`. URL tokens are the path split on `[/._-]`. Quote every word of the FTS5 query.
- [ ] **Step 4:** Run the tests and the gate.
- [ ] **Step 5:** Commit `feat(sitemapper): sqlite fts5 page store and search`.

### Task 5: Page parsing

**Files:**
- Create: `src/sitemapper/parse.py`
- Test: `tests/sitemapper/test_parse.py`, with fixtures: a devsite page with a JSON-LD BreadcrumbList, a Learn page, and an AWS page.

**Interfaces:**
- Produces:
  - `ParsedPage(title: str, description: str, canonical: str | None, breadcrumbs: tuple[str, ...], links: tuple[str, ...], text: str)`;
  - `parse_html(html: str, base_url: str) -> ParsedPage`. Links are absolute and normalised, with `mailto:`, `javascript:` and fragment-only links dropped.
- Used by: the devsite TOC adapter (Task 6) and the crawler (Task 7).

- [ ] **Step 1: Write the failing tests.**
  - `test_jsonld_breadcrumbs_are_read`: the devsite fixture gives `("Cloud Run", "What is Cloud Run")`.
  - `test_title_strips_site_suffix`: `"What is Cloud Run | Google Cloud Documentation"` becomes `"What is Cloud Run"`. Split on ` | ` and on a spaced ` - `, and keep the first part.
  - `test_canonical_and_meta_description`.
  - `test_relative_links_become_absolute`.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement with a stdlib `HTMLParser` subclass. Read JSON-LD with `json.loads` on each `<script type="application/ld+json">`. When there is none, fall back to the texts of the links inside a `<nav>` whose aria-label contains "readcrumb".
- [ ] **Step 4:** Run the tests and the gate.
- [ ] **Step 5:** Commit `feat(sitemapper): html metadata, breadcrumbs and link parsing`.

### Task 6: Publisher table-of-contents adapters

**Files:**
- Create: `src/sitemapper/toc.py`
- Test: `tests/sitemapper/test_toc.py`, with fixtures trimmed from the live files:
  - `aws_toc-contents.json`, shaped `{"contents":[{"title","href","contents":[...]}]}`;
  - `learn_toc.json`, shaped `{"items":[{"href","toc_title","children":[...]}]}`;
  - `devsite_nav.html`, with `devsite-nav-item` links.

**Interfaces:**
- Consumes: `Fetcher`, `Scope`, `PageRecord`, `parse_html`.
- Produces:
  - `class TocAdapter(Protocol)`:
    - `def matches(self, root: str) -> bool`;
    - `async def records(self, root: str, fetcher: Fetcher) -> list[PageRecord]`, where every record has `source="toc"`, `title`, `parent_url`, `breadcrumbs` and `section`.
  - `AwsTocAdapter`: when the host is `docs.aws.amazon.com`, reads `{root}toc-contents.json`.
  - `LearnTocAdapter`: when the host is `learn.microsoft.com`, reads `{root}toc.json`.
  - `DevsiteNavAdapter`: reads the left nav of the root page (one TOC file fetch, not a crawl) when its HTML contains `devsite-`.
  - `path_hierarchy(urls: Iterable[str], root: str) -> dict[str, tuple[str, ...]]`: breadcrumbs built from path segments, de-slugged and title-cased.
  - `ADAPTERS: tuple[TocAdapter, ...]` and `async def toc_records(root: str, fetcher: Fetcher) -> list[PageRecord]`. It uses the first adapter that matches, or returns `[]` when none does.

- [ ] **Step 1: Write the failing tests.**
  - `test_aws_toc_gives_titles_and_nested_breadcrumbs`: `concepts-basics.html` gets breadcrumbs `("Event Functions", "Core concepts")` and parent `lambda-functions-chapter.html`.
  - `test_learn_toc_resolves_relative_hrefs_under_root`: `functions-overview` becomes `https://learn.microsoft.com/en-us/azure/azure-functions/functions-overview`.
  - `test_devsite_nav_gives_titles`.
  - `test_path_fallback_titles_from_slugs`: `/run/docs/overview/what-is-cloud-run` gives `("Overview", "What Is Cloud Run")`.
  - `test_unknown_site_returns_no_toc_records`.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement. `section` is the first breadcrumb. Drop TOC entries whose href falls outside the scope.
- [ ] **Step 4:** Run the tests and the gate.
- [ ] **Step 5:** Commit `feat(sitemapper): aws, learn and devsite toc adapters with path fallback`.

### Task 7: Link crawler (opt-in)

**Files:**
- Create: `src/sitemapper/crawl.py`
- Test: `tests/sitemapper/test_crawl.py`

**Interfaces:**
- Consumes: `Fetcher`, `Scope`, `CrawlConfig`, `parse_html`, `MapStore`.
- Produces:
  - `async def crawl(seeds: Iterable[str], scope: Scope, config: CrawlConfig, fetcher: Fetcher, store: MapStore, *, strategy: Literal["bfs","dfs"]="bfs", renderer: "Renderer | None" = None) -> CrawlStats`.
  - `CrawlStats(fetched: int, skipped: int, failed: int, capped: bool)`.
  - Behaviour:
    - Each in-scope URL is fetched once, with a conditional GET from `fetch_state`.
    - Each fetched page is upserted with `source="crawl"`, or `"render"` when it was rendered, and with `content_hash` set.
    - Links are recorded, and new in-scope links are queued until `max_depth` or `max_pages` is reached.
  - `map_site` (Task 9) calls this only when `config.crawl` is true.

- [ ] **Step 1: Write the failing tests.**
  - `test_bfs_stops_at_max_depth_and_max_pages`: `capped` is True, and the cap is logged.
  - `test_variants_collapse_to_one_canonical_row`: `/a`, `/a/`, `/a#x`, a 301 from `/old` to `/a`, and a page whose `rel=canonical` is `/a` all end up as exactly one row.
  - `test_redirect_out_of_scope_is_not_recorded`.
  - `test_non_html_responses_are_not_parsed` (PDF, images).
  - `test_dfs_visits_depth_first`.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement. The frontier is a `collections.deque`, popped from the left for BFS and from the right for DFS. Keep a `seen` set of normalised URLs, and process in batches of `concurrency`.
- [ ] **Step 4:** Run the tests and the gate.
- [ ] **Step 5:** Commit `feat(sitemapper): opt-in bounded bfs/dfs internal-link crawler`.

### Task 8: JavaScript rendering (opt-in)

**Files:**
- Create: `src/sitemapper/render.py`
- Modify: `src/sitemapper/crawl.py`
- Test: `tests/sitemapper/test_render.py`

**Interfaces:**
- Produces:
  - `class Renderer(Protocol)`: `async def html(self, url: str) -> str | None`.
  - `class PlaywrightRenderer`, an async context manager:
    - it imports `playwright.async_api` inside `__aenter__`;
    - a missing Playwright raises `RenderUnavailable("install sitemapper[render] and run: playwright install chromium")`;
    - it waits for `networkidle`, with `config.timeout_s` as the timeout.
  - `needs_render(html: str) -> bool`: true when the body text is under 200 characters and an element with id `root`, `app` or `__next` exists.

- [ ] **Step 1: Write the failing tests.**
  - `test_needs_render_detects_empty_spa_shell`.
  - `test_missing_playwright_raises_render_unavailable`: monkeypatch `sys.modules["playwright"] = None`.
  - `test_crawl_uses_renderer_only_when_needed`: a fake `Renderer` is called for the SPA-shell fixture and not for a normal page.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement, and wire it into `crawl`: when `renderer` is given and `needs_render(html)` is true, re-fetch the page through `renderer.html`.
- [ ] **Step 4:** Run the tests and the gate. Add `test_live_render_smoke`, which runs only with `CSA_LIVE=1` and is skipped when Playwright is not installed.
- [ ] **Step 5:** Commit `feat(sitemapper): opt-in playwright rendering for js-built pages`.

### Task 9: Mapper orchestration and CLI

**Files:**
- Create: `src/sitemapper/mapper.py`, `src/sitemapper/cli.py`
- Test: `tests/sitemapper/test_mapper.py`, `tests/sitemapper/test_cli.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `async def map_site(scope: Scope, store: MapStore, config: CrawlConfig, *, client: httpx.AsyncClient, strategy: Literal["bfs","dfs"]="bfs") -> MapReport`. Its order:
    1. upsert sitemap entries (`source="sitemap"`), saving each child's state as soon as that child is done;
    2. upsert TOC records;
    3. only if `config.crawl`, crawl the root plus pages that still lack a title, with a `PlaywrightRenderer` only if `config.render`;
    4. fill `path_hierarchy` breadcrumbs for any page still without breadcrumbs.
  - `MapReport(pages: int, new: int, updated: int, sitemaps_fetched: int, sitemaps_skipped: int, crawl: CrawlStats | None, capped: list[str])`.
  - The CLI, built with argparse like `csa.cli`:
    - `sitemapper map ROOT --db PATH [--mode root_path|domain|subdomains] [--include RE]... [--exclude RE]... [--locale en-us] [--crawl] [--render] [--dfs] [--max-pages N] [--max-depth N] [--rate R]`;
    - `sitemapper search QUERY --db PATH [--limit 15] [--site HOST]`;
    - `sitemapper export --db PATH --format json|csv|md --out FILE`;
    - `sitemapper stats --db PATH`.

- [ ] **Step 1: Write the failing tests.**
  - `test_defaults_fetch_no_content_pages`: the transport records only robots.txt, sitemap and TOC URLs.
  - `test_crawl_flag_merges_layers_into_one_record_per_page`: the sitemap lastmod, the TOC title and the crawl's content_hash all land on one row.
  - `test_render_without_crawl_warns_and_does_nothing`.
  - `test_rerun_is_incremental`: run once. Run again with a transport that raises after the first child sitemap, as if interrupted. Run a third time: there are no duplicate rows, and only children that are missing or changed get fetched.
  - `test_cli_map_then_search_prints_hits`: `main(argv)`, with the client injected through a module-level factory that the test monkeypatches.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement. The CLI prints the `MapReport` as one JSON line. It exits 0, or 1 when nothing was mapped.
- [ ] **Step 4:** Run the tests and the gate.
- [ ] **Step 5:** Commit `feat(sitemapper): layered map_site and sitemapper cli`.

### Task 10: Exports

**Files:**
- Create: `src/sitemapper/export.py`
- Test: `tests/sitemapper/test_export.py`

**Interfaces:**
- Consumes: `MapStore`.
- Produces: `export(store: MapStore, fmt: Literal["json","csv","md"], out: Path, *, site: str | None = None) -> int`, which returns the number of rows written.
  - `json` is a list of `PageRecord` dicts, plus a top-level `links` list when links exist.
  - `csv` has one row per page.
  - `md` is a nested bullet tree built from the breadcrumbs, with each leaf written as `[title](url)`.
  - There is no graph or HTML view, per the agreed scope.

- [ ] **Step 1: Write the failing tests.**
  - `test_md_tree_nests_by_breadcrumbs`.
  - `test_json_roundtrips_into_page_records`.
  - `test_csv_has_one_row_per_page`.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement. Escape `[` and `]` in Markdown titles.
- [ ] **Step 4:** Run the tests and the gate.
- [ ] **Step 5:** Commit `feat(sitemapper): json, csv and markdown tree exports`.

### Task 11: CTSR docs maps and the `browse_docs` tool

**Files:**
- Modify:
  - `config/sources/gcp.yaml`, `aws.yaml` and `azure.yaml`: a new `docs_map:` block;
  - `src/csa/grounding/source_map.py`: parse it;
  - `src/csa/config.py`: `docs_map_path: Path = Path(".csa/docs_map.sqlite")`;
  - `src/csa/grounding/tools.py`: the tool;
  - `config/tool_policy.yaml`: allow `browse_docs` for every lead and specialist role and for framing;
  - `src/csa/cloud/profiles.py`: one line in `cloud_section`;
  - `src/csa/cli.py`: `csa docs map`;
  - `.gitignore`: add `.csa/`.
- Test: `tests/grounding/test_browse_docs.py`, `tests/test_cli_docs_map.py`

**Interfaces:**
- Consumes: `MapStore`, `map_site`, `Scope`, `CrawlConfig`.
- Produces:
  - Source-map schema: `docs_map: {crawl: false, render: false, roots: [ {root: str, mode: str = "root_path", locale: str | None, include: [str], exclude: [str]} ]}`. `crawl` and `render` default to false when absent. The seed values below set both explicitly to `false`:
    - GCP: `https://docs.cloud.google.com/`, with `exclude: ["/dotnet/docs/reference/", "/java/docs/reference/", "/nodejs/docs/reference/", "/python/docs/reference/", "/go/docs/reference/", "/php/docs/reference/", "/ruby/docs/reference/"]`.
    - AWS: `https://docs.aws.amazon.com/`, with `mode: domain` and `exclude: ["/cli/", "/AWSJavaSDK/", "/sdk-for-", "/APIReference/"]`.
    - Azure: `https://learn.microsoft.com/en-us/azure/`, with `locale: en-us`.
  - The command `csa docs map --cloud gcp|aws|azure [--service PREFIX] [--crawl] [--render]`. The flags override the YAML for that one build. `--service` narrows the map to one path root, e.g. `lambda/latest/dg/`.
  - `browse_docs(query: str, service: str | None = None) -> str`, on every cloud's `GroundingTools`:
    - it returns a JSON list of at most `BROWSE_LIMIT = 15` objects `{title, path, url, lastmod}`, where `path` is the breadcrumbs joined with `" › "`;
    - with a missing or empty map, it returns `UNVERIFIED` JSON with the hint `run: csa docs map --cloud <cloud>`.
  - `cloud_section` gains one line: `"browse_docs finds the exact official page by title and section; fetch only the page you pick."`

- [ ] **Step 1: Write the failing tests.**
  - `test_browse_docs_returns_compact_hits_capped_at_15`: seed a temporary store with 40 pages. The output parses into 15 items, each with exactly the 4 keys.
  - `test_browse_docs_without_a_map_is_unverified_with_hint`.
  - `test_browse_docs_filters_by_service_prefix`.
  - `test_docs_map_defaults_to_no_crawl_and_no_render`: the parsed source maps for all three clouds have `crawl is False and render is False`, and a YAML without the keys parses the same way.
  - `test_docs_map_cli_builds_scoped_map`: MockTransport, with `--service lambda/latest/dg/`.
  - `test_every_role_with_docs_search_also_has_browse_docs`: checks tool_policy.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement. Open the store read-only at run time.
- [ ] **Step 4:** Run the tests and the gate.
- [ ] **Step 5:** Commit `feat(grounding): browse_docs over offline official docs maps`.

### Task 12: Map-based accuracy checks

**Files:**
- Modify: `src/csa/grounding/checks.py` (`evidence_defects`), `src/csa/grounding/freshness.py`, `src/csa/cli.py` (`_sources_check`), `src/csa/context.py` (`RunContext`), `src/csa/config.py` / `build_context`
- Test: `tests/grounding/test_map_checks.py`

**Interfaces:**
- Consumes: `MapStore.contains`, `MapStore.covers`, `MapStore.get`.
- Produces:
  - `RunContext.docs_map: MapStore | None`, opened read-only once in `build_context`, and `None` when the file is missing.
  - Evidence check. It applies to evidence on a host in the cloud's `docs_map` roots. When `store.covers(url)` holds and `store.contains(url)` does not, add the defect `"{record_id}: cited page {url} is not in the official {Cloud} docs map"`. Skip the check when there is no store or the URL is not covered.
  - Freshness: `is_stale` returns True when the map's `lastmod` for the cited URL is later than `evidence.retrieved_at`. Without a lastmod it behaves as before.
  - `csa sources check`: targets the map contains are reported `ok (in map)` without a fetch. The rest go through `check_links` as before.

- [ ] **Step 1: Write the failing tests.**
  - `test_made_up_url_in_a_mapped_service_is_a_defect`.
  - `test_unmapped_service_is_not_flagged`.
  - `test_missing_store_skips_the_check`.
  - `test_newer_lastmod_makes_evidence_stale`.
  - `test_sources_check_uses_the_map_before_fetching`: the transport records no request for the mapped URL.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests and the gate.
- [ ] **Step 5:** Commit `feat(grounding): docs-map url and freshness checks`.

### Task 13: Docs and live smoke tests

**Files:**
- Modify: `README.md`, adding a "Site mapper" section covering standalone use, `csa docs map`, scope and politeness, the opt-in `crawl`/`render` settings (default false) with the `render` extra, and where the database lives.
- Test: `tests/sitemapper/test_live.py`, gated by `CSA_LIVE=1`.

- [ ] **Step 1: Write the live tests.** Each maps one service with the default config (no crawl, no render) and `max_pages=300`:
  - `test_live_aws_lambda_guide`: root `https://docs.aws.amazon.com/lambda/latest/dg/`. Expect 300 or more pages, or the cap hit, and `welcome.html` titled "What is AWS Lambda?".
  - `test_live_learn_functions`: root `https://learn.microsoft.com/en-us/azure/azure-functions/`. Expect `functions-overview` to have a title.
  - `test_live_gcp_run`: root `https://docs.cloud.google.com/run/docs/`. Expect `overview/what-is-cloud-run` to have a title from the devsite nav.
- [ ] **Step 2:** Run `CSA_LIVE=1 uv run pytest tests/sitemapper/test_live.py -v`: PASS. Record the runtimes in the commit body.
- [ ] **Step 3:** Run the full gate offline: PASS, with the live tests skipped.
- [ ] **Step 4:** Commit `docs(sitemapper): usage, scope and live smoke tests`.

**Order:** Tasks 1 and 2 first. Tasks 3, 4, 5 and 6 can run in parallel. Then Tasks 7, 8 and 9 in sequence (9 imports the crawler but calls it only when `crawl` is on). Tasks 10 and 11 can run in parallel. Then Task 12, and Task 13 last.
