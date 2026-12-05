# Site Mapper Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Given a root URL, map a site's documentation URLs, with titles, hierarchy, breadcrumbs and last-modified dates, for any site. For CTSR it gives the agents a cheap, fast and accurate way to find the exact official AWS, Azure and GCP page.

**Architecture:** `sitemapper` is a standalone package in `src/sitemapper/` that never imports `csa`. A map has three lazy layers. Each one is fetched only when it is first needed, then cached in one SQLite file with FTS5:
- **L0, guide directory**: one request per site. It lists every guide root and its name tokens.
- **L1, guide TOC tree**: one or two requests per guide, fetched the first time the guide is touched.
- **L2, guide page list**: the guide's own child sitemap, fetched only when a check needs page-level data.

Search runs in two steps: it picks the guide from L0 by name tokens (seed names, aliases and area words included), then runs FTS over that guide's L1 titles and breadcrumbs. When no guide routes, it searches every loaded guide of the site. Crawling and JS rendering exist for other sites. Both are config flags that default to `false`.

**Tech Stack:** Python 3.11, httpx (already a dependency), stdlib (`xml.etree.ElementTree.XMLPullParser`, `html.parser`, `sqlite3` with FTS5, `json`, `hashlib`). Playwright is an optional extra (`csa[render]`). Tests use `httpx.MockTransport` and make no network calls. Live tests use the repo's `live` marker (`CSA_LIVE=1`).

**Spec:** the user's binding brief from 2026-12-05 (`mapper_design_brief.md`), which overrides the review where they differ. The site facts below were checked live on 2026-12-05.

## Decisions

- **D1 Lazy layers.** L0 directory → L1 TOC tree on first touch → L2 page list on demand. No layer is fetched before it is needed, except for the `--all` build, which is L0, then `ensure_guide` for every directory guide, then `ensure_pages` for every guide whose adapter has an `l2_url` (AWS only, D7). `--all` reads no sitemap index children beyond the directory: Learn and GCP children are docset-wide (one child holds many guides), so they are never fetched.
- **D2 No LLM** is used to build, search or walk the map. Code walks the TOC tree (PageIndex-style, without the model).
- **D3 CTSR default scope.** Explicit seed guide roots per cloud (listed in Task 11, slugs verified live), plus any other guide in the directory, loaded on demand. A whole-domain build exists only behind `--all`, which is off by default and prints a time estimate first.
- **D4 Crawl and render are opt-in.** `crawl: false` and `render: false` by default. With them off, a build fetches only robots.txt, sitemaps, TOC files, the devsite directory page (`{origin}/docs`) and the devsite guide-root and guides-tab pages (D6), which count as TOC files. The `is_real` HEAD (D11) is a check, not a build fetch.
- **D5 L0 source per cloud.**
  - AWS: `https://docs.aws.amazon.com/sitemap_index.xml`, with guide = `dirname(child)`, `xx_yy/` locale directories and `/site_map/` children dropped.
  - Azure: `https://learn.microsoft.com/en-us/azure/bread/toc.json` (about 300 href nodes with `toc_title`). It is a breadcrumb tree, not a complete guide list: 13 of the 39 Azure seeds (`aks`, `cosmos-db`, `key-vault/general`, `foundry`, `search`, `well-architected`, `architecture`, `azure-cache-for-redis`, `postgresql`, `mysql`, `defender-for-cloud`, `sentinel`, `reliability`) are absent from it. Known limit: a non-seeded Azure product missing from it has no guide row, so it is not routable and `is_real` falls back to one HEAD (D11).
  - GCP: `https://docs.cloud.google.com/docs` (198 distinct `/…/docs` product links).
  - Generic sites: the sitemap index's child list only (one request, no child fetch); guide root = `dirname(child)`, or the scope root when child names are opaque. Children that share a root (e.g. `/sitemap-0.xml` and `/sitemap-1.xml` at the origin) form one guide whose `Guide.sitemaps` lists them all, and whose `index_lastmod` is their `lastmod_raw` values joined with `|` in child order, so any child's change marks the guide.
  - Seeds are merged in, because some roots are not in the directory pages. `ensure_directory` merges them into the parsed guide list before `replace_directory`. On a root collision the seed's `name`, `tokens`, `areas` and `seeded=True` win and the directory only adds `index_lastmod`/`sitemaps`. Seeds are written even when the directory fetch fails or overruns its budget, so routing never loses them.
- **D6 L1 source per cloud.**
  - AWS: `{guide}/toc-contents.json`.
  - Learn: `{guide}/toc.json`, redirects followed (`azure-sql/toc.json` 301s to `toc.json?view=azuresql`); hrefs resolve against the final URL, which is stored as `toc_url`. A 404 marks the guide `toc_kind="none"`, and `route` skips such guides, so a bare folder (`storage/`) gives way to its sub-guides (`storage/blobs/`).
  - GCP: one or two steps, measured live on 2026-12-05.
    - Step 1 fetches the product root page. When its `nav.devsite-book-nav` already holds ≥ 20 links under the product prefix (the first path segment, e.g. `/gemini-enterprise-agent-platform/`: 33), that nav is the tree and step 2 is skipped.
    - Otherwise (e.g. `/run/docs`: about 7 hrefs, which are only the tab links), step 2 takes the Guides tab from the product's lower `devsite-tabs` bar (the bar whose first link is the guide root; hrefs are absolute and resolved). The Guides tab is the bar's second link (`/run/docs/overview/what-is-cloud-run`, `/monitoring/docs/monitoring-overview`, `/sql/docs/postgres/features`). With no lower bar, it falls back to the first book-nav link under the root. Step 2 parses that page's book-nav (live: about 320 unique hrefs under `/run/docs`).
    - That page's URL is stored as `toc_url`. Rechecks and reloads fetch it directly (1 request) and rerun both steps only when it returns 404 (Task 7).
    - Nodes are kept when they are under the product prefix (`/monitoring/`, not only `/monitoring/docs/`: the monitoring tree spans `/monitoring/agent`, `/monitoring/alerts` and more). The tab links themselves (the root and every lower-bar href such as `apis`, `samples`, `resources`) are dropped, so the Reference, Samples and other tabs are not mapped.
    - Cloud SQL has no Guides tab at `/sql/docs` (one tree per engine), so the seeds are `sql/docs/postgres` and `sql/docs/mysql` (live: 227 nodes from the postgres tree).
  - Any adapter: a parse that yields 0 url nodes sets `toc_kind="none"` (as a 404 does), so `route` skips the guide and it is not refetched on every touch. Live example: the non-seeded `sql/docs` root (book-nav holds only its own tab link, no lower bar).
  - Generic: no TOC. L1 is the guide's child sitemaps (`toc_kind="sitemap"`, every URL in `Guide.sitemaps`), so L1 and L2 are the same fetch.
- **D7 L2 per cloud.** AWS: `{guide}/sitemap.xml` (no lastmod). Learn and GCP have no per-guide sitemap (Learn `azure_en-us_1..8` covers all of Azure; GCP has 80 opaque `sitemap_N_of_80` children with a 27–35 s first byte), so their L2 is their L1: `ensure_pages` on them calls `ensure_guide`.
- **D8 Freshness is per guide.** `toc_hash` is the sha256 of the parsed node list, canonically serialised as sorted `(key, title, parent_key, depth, ord)` tuples, never of the response bytes (devsite pages differ per request, e.g. `<cloudx-track userCountry=…>`). `toc_changed_at` is set only when a stored non-null `toc_hash` differs from the new one; the first load leaves it NULL. Page lastmod never makes evidence stale, because publishers rewrite lastmod in bulk.
- **D9 Change detection.** Generic sites with a per-child index lastmod: the index is re-read every `directory_ttl_hours`, and a guide whose `index_lastmod` changed is marked `complete=0`, so its next touch refetches it; no TTL recheck otherwise. Everywhere else (all three clouds) the guide TOC is rechecked on use, at most once per `toc_ttl_hours`, by conditional GET where honoured (Learn returns 304), then by the parsed-node hash (AWS ignores If-None-Match, GCP ignores If-Modified-Since).
- **D10 Never block a run.** An on-demand load has a hard `load_budget_s`, counted from the call. When the budget runs out or there is no map, the tool returns `UNVERIFIED`, the load finishes in the background, and the run continues. robots.txt fetches do not reserve a per-host slot. `browse` searches a second guide only when it is already loaded; otherwise it starts that load in the background, so one browse touches at most one cold guide. AWS (`Crawl-delay: 5`): directory at t≈0, TOC at t≥5 s, so a cold AWS browse fits the 10 s budget only when the 1.8 MB directory transfers fast; an `UNVERIFIED` first AWS call is expected and acceptable.
- **D11 The "cited page not in map" defect is dropped.** The evidence ledger already proves that every cited URL was fetched successfully. The map only adds a "closest official page" hint to the existing unledgered-citation defect. The is-it-real ladder (any loaded node by key → the guide from the directory, loaded → its TOC/L2 → one HEAD, also for official hosts with no guide) serves `csa sources check --use-map` and the golden accuracy eval.
- **D12 One cache file** `.csa/docs_map.sqlite` with a 100 MB cap on the main file (`-wal` is kept small by `journal_size_limit` and a checkpoint after eviction, Task 4). Guide trees are evicted least recently used first. The directory is never evicted. An evicted guide reloads on its next touch.
- **D13 URLs.** The original URL is kept for output. `canonical_key()` is the only stored and looked-up key. It applies `normalise()` (drops `hl`, `authuser`, `utm_*`, `WT.mc_id`, `toc`, `bc`, `tabs` and `pivots`; keeps `view`), then maps `cloud.google.com` → `docs.cloud.google.com` and a locale-less Learn `/azure/…` → `/en-us/azure/…`. Guide roots are the one exception: `guides.root` is stored as given, with its trailing slash and not canonicalised, because URLs are built from it (`{root}toc.json`, `{root}#h{ord}`). `guide_for` matches a key against a root with `key == root.rstrip("/") or key.startswith(root)`, so a guide's landing page belongs to its guide.
- **D14 Excluded from the directory:** `/azure/templates/` (46k ARM stubs) and `/azure/azure-monitor/reference/`. On GCP, `/(cpp|dotnet|go|java|nodejs|php|python|ruby|rust)/docs/reference/` and `/sdk/gcloud/reference/`. AWS API-reference guides stay: they hold quotas pages, and seeded guides outrank them in routing.

## Measured targets

| Target | Value | Pinned by |
|---|---|---|
| LLM calls to build or search | 0 | no model import in `sitemapper` (`test_sitemapper_imports_no_csa_or_llm`, Task 1) |
| `browse_docs` output | ≤ 15 hits in total and < 600 tokens (`approx_tokens = ceil(len/3)`), search and tree mode | `test_browse_docs_caps_15_hits_and_600_tokens` (Task 11) |
| First use of a cloud | 1 directory request (robots.txt is cached for 24 h and not counted) | `test_cold_start_costs_one_directory_request_and_guide_at_most_two` (Task 7) |
| New guide | ≤ 2 requests (GCP: root + guides-tab page; generic: one per child sitemap of that guide). A browse touches at most one cold guide (D10), so a first browse costs ≤ 1 directory + ≤ 2 guide requests | same test; `test_second_guide_cold_loads_in_background` (Task 7) |
| Disk | ≤ 100 MB, LRU guide eviction, directory kept, evicted guides reload | `test_eviction_keeps_directory_and_drops_lru_guide` (Task 4), `test_evicted_guide_reloads_on_next_touch` (Task 7) |
| Search latency | p95 < 50 ms on 200 guides × 250 nodes | `test_search_p95_under_50ms` (Task 7) |
| On-demand load | returns within `load_budget_s` = 10 s, `UNVERIFIED` on overrun (a cold AWS call may overrun, D10) | `test_slow_guide_load_returns_unverified_within_budget` (Task 7) |
| Recall | recall@5 ≥ 90% on 30 golden questions per cloud (live, loads awaited). **Not met**: title-only full-text search tops out near 8/30 even with the guide known (Task 13 commit body); the test is `xfail` | `test_live_golden_recall_at_5` (Task 13) |
| False "missing page" flags | 0 on golden pages (live) | `test_live_golden_pages_are_real` (Task 13) |
| Bulk lastmod rewrite, first load, page noise | never mark evidence stale | `test_bulk_lastmod_rewrite_does_not_mark_stale`, `test_first_guide_load_does_not_mark_evidence_stale` (Task 12), `test_devsite_noise_does_not_change_toc_hash` (Task 6) |
| Off-site or other-locale results | 0 | `test_results_never_off_site_or_other_locale` (Task 7) |

## Global Constraints

- Branch `feat/site-mapper`, cut from `feat/csa-stage2` after Stage 2 lands. Never force-push. POC: no security work beyond the politeness rules below.
- `src/sitemapper/` imports no `csa` code and no LLM SDK (`csa` may import `sitemapper`). Packaging: `packages = ["src/csa", "src/sitemapper"]`; script `sitemapper = "sitemapper.cli:main"` (added in Task 10, with `cli.py`); `[tool.coverage.run] source = ["csa", "sitemapper"]`.
- No new runtime dependency. Add `[project.optional-dependencies] render = ["playwright>=1.48"]` and `[[tool.mypy.overrides]] module = ["playwright", "playwright.*"] ignore_missing_imports = true`. Playwright is imported lazily, inside `render.py` only. The install hint is always `uv sync --extra render && playwright install chromium`.
- No mutable defaults (ruff `B006`): optional mappings and sequences are `X | None = None`.
- `MapConfig` (in `models.py`) holds these defaults:
  - `crawl=False`, `render=False`;
  - `user_agent="sitemapper/0.1 (+docs mapping)"`;
  - `concurrency=4`, `rate_per_host=2.0`;
  - `page_timeout_s=15`, `sitemap_timeout_s=120` (connect 10 s), `page_retries=2`, `sitemap_retries=1`, `max_sitemap_bytes=150_000_000`;
  - `load_budget_s=10.0`, `toc_ttl_hours=24`, `directory_ttl_hours=24`, `robots_ttl_hours=24`, `l2_ttl_days=7`;
  - `cache_max_mb=100`, `prewarm_max_guides=8`;
  - `max_pages=500_000`, `max_depth=6` (crawl only; pages are counted by distinct `canonical_key`, so `?hl=` variants count once, and a cap is reported in `capped`).
  - Timeouts and retries per `Fetcher.get` kind: `page` and `toc` use `page_timeout_s`/`page_retries` (httpx's read timeout applies per read, so a 5.4 MB Learn TOC is not cut off); `sitemap` uses `sitemap_timeout_s`/`sitemap_retries`.
  - Only `httpx.HTTPError` (timeouts and transport errors included), 429 and 5xx are retried. Any other exception propagates unchanged.
- Politeness:
  - Honour robots.txt `Disallow`/`Allow` with `*` and `$` wildcards, and honour `Crawl-delay`. AWS has `Crawl-delay: 5`, so its effective rate is 0.2 req/s.
  - The per-host interval is `max(1/rate_per_host, crawl_delay)`. It is reserved under a per-host lock, so concurrent workers never burst. The robots.txt fetch itself reserves no slot (once per host per 24 h).
  - A 429 or 503 pushes the whole host back by `Retry-After` (seconds or an HTTP-date, capped at 60 s).
- Lastmod is stored as `datetime | None` (UTC). Both the date-only form (Learn) and the datetime form (GCP) parse. AWS has none.
- Breadcrumbs are ancestors only, never the page's own title. Headings without an href are nodes with `url=None` and a synthetic key `{guide_root}#h{ord}`, so children can name them as `parent_key` and tree mode can step into them. They appear in breadcrumbs and in tree mode, never as search hits.
- CTSR runs fetch for the map only through `DocsMap` (on-demand L1/L2, prewarm), always under `load_budget_s`. A missing map, a missing guide or an overrun gives `UNVERIFIED`, never an exception.
- Gate before every commit: `uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest -q`. CI runs `uv sync --locked` (`ci.yml`, `eval.yml`), so any `pyproject.toml` change is committed together with a regenerated `uv.lock`.
- Lifecycle: whoever creates an `httpx.AsyncClient` or a `MapStore` closes it (`MapStore.close()`). `DocsMap.aclose()` (Task 7) cancels its background tasks and closes neither. Every path that opens a `DocsMap` (the CLI commands, `build`, `GroundingTools.create_all`) calls `aclose()` and then closes the store and client it opened.

## Review Focus

1. **The token cap.** `browse_docs` never returns more than 15 hits or reaches 600 tokens, whatever the titles are, in search mode (one or two guides) and in tree mode. Tree mode says how many children it left out (`more`) so the agent can page with `offset`; search mode never pages and, when it trims, says to narrow the query. Test: `test_browse_docs_caps_15_hits_and_600_tokens` (Task 11).
2. **Laziness.** A cold cloud costs one directory request, a new guide costs at most two, and one browse loads at most one cold guide. No L2 request happens unless a check asks for page data. Test: `test_cold_start_costs_one_directory_request_and_guide_at_most_two` (Task 7).
3. **A run never blocks.** A guide load that hangs returns `UNVERIFIED` within the budget, and the next call is served from the background-completed load. Test: `test_slow_guide_load_returns_unverified_within_budget` (Task 7).
4. **Real robots.txt files.** The fixtures are copies of the live AWS, GCP and Learn files: AWS has a blank line after `User-agent: *`, which stdlib `robotparser` drops as a whole group. Test: `test_real_robots_files_are_obeyed` (Task 2).
5. **Freshness from the parsed TOC hash, not lastmod or bytes.** Rewriting every lastmod marks nothing stale, a first load is not a change, and only a changed node list re-fetches the evidence under the guide. Test: `test_bulk_lastmod_rewrite_does_not_mark_stale` (Task 12).

---

### Task 1: Package, models, URL rules

**Files:**
- Create: `src/sitemapper/__init__.py`, `src/sitemapper/models.py`, `src/sitemapper/urls.py`, `tests/sitemapper/__init__.py`
- Modify: `pyproject.toml` (packages, `render` extra, mypy override, coverage source), `uv.lock` (regenerated), `.github/workflows/ci.yml` (`--cov=csa --cov=sitemapper`, so sitemapper is under the 80% gate)
- Test: `tests/sitemapper/test_urls.py`

**Interfaces:**
- Produces, in `models.py` (frozen pydantic models unless noted):
  - `Scope(root: str, mode: Literal["root_path","domain","subdomains"]="root_path", include: tuple[str,...]=(), exclude: tuple[str,...]=(), locale: str | None = None)`. A validator forces a trailing slash on `root`.
  - `MapConfig`, with the fields in Global Constraints.
  - `Guide(site: str, root: str, name: str, tokens: str, seeded: bool = False, areas: tuple[str,...] = (), index_lastmod: str | None = None, sitemaps: tuple[str,...] = ())`. `sitemaps` is set for generic guides only (D5): the child sitemap URLs that are this guide's L1.
  - `Node(url: str | None, key: str, title: str, breadcrumbs: tuple[str,...] = (), parent_key: str | None = None, depth: int = 0, ord: int = 0, lastmod: datetime | None = None, source: Literal["toc","sitemap","crawl","render"] = "toc")`.
  - `SitemapEntry(loc: str, lastmod: datetime | None)`.
  - `GuideHit(root: str, name: str, score: float)`, `NodeHit(title, breadcrumbs, url, lastmod, key, has_children)`, `GuideState(toc_url, toc_kind, toc_hash, toc_etag, toc_last_modified, toc_changed_at, toc_checked_at, l2_at, index_lastmod, complete: bool, node_count: int)`.
  - `approx_tokens(text: str) -> int`: `ceil(len(text) / 3)`.
  - `class Renderer(Protocol)`: `async def html(self, url: str) -> str | None`. It lives here so that `crawl.py` (Task 8) can type against it before `render.py` exists.
  - `class RenderUnavailable(RuntimeError)`.
- Produces, in `urls.py`:
  - `normalise(url: str) -> str`: lower-cases the scheme and host, treats `http` as `https`, drops the fragment and default port, drops the D13 query params, sorts the remaining params, and strips `/index.html` and a trailing slash. Not stored on its own.
  - `canonical_key(url: str, *, default_locale: str = "en-us") -> str`: `normalise` plus the host alias and Learn locale-insert rules. The only stored and lookup key (D13).
  - `locale_of(url: str) -> str | None`: the first path segment only, matching `^[a-z]{2}([-_][a-z]{4})?[-_][a-z]{2}$`, case-insensitive. A 2-letter language subtag is required, so product slugs such as `app-mesh` or `sdk-for-go` never match.
  - `in_scope(url: str, scope: Scope) -> bool`: compares on segment boundaries (`path == root` or `path.startswith(root_path)`), applies include/exclude after scope, and drops other locales.
  - `parse_lastmod(text: str | None) -> datetime | None`.
  - `site_of(url: str) -> str`.

- [ ] **Step 1: Write the failing tests.**
  - `test_normalise_drops_noise_params_keeps_view`: `normalise("https://docs.cloud.google.com/run/docs/x?hl=de&authuser=1")` equals `normalise("https://docs.cloud.google.com/run/docs/x/")`, and `?view=azure-python` survives.
  - `test_canonical_key_aliases`: `cloud.google.com/run/docs` and `docs.cloud.google.com/run/docs` give the same key, and `learn.microsoft.com/azure/x` equals `/en-us/azure/x`.
  - `test_root_path_scope_does_not_match_sibling_prefix`: with root `/en-us/azure/`, `/en-us/azure-sphere/x` is out of scope. With root `.../lambda/latest/dg` (no slash), `.../dg-old/x` is out and `.../dg/x.html` is in.
  - `test_locale_filter_handles_underscore_and_script_locales`: `ja_jp`, `pt_br`, `de-de` and `sr-latn-rs` are locales; `/run/docs` is not. With `locale="en-us"`, `docs.aws.amazon.com/ja_jp/lambda/...` is out of scope and `docs.aws.amazon.com/lambda/...` is in.
  - `test_aws_guides_that_look_like_locales_are_not_locales`: `locale_of` is `None` for `app-mesh`, `emr-on-eks`, `iot-mi`, `sdk-for-go`, `sdk-for-java` and `web-risk`, and with `locale="en-us"` `docs.aws.amazon.com/app-mesh/latest/userguide/x.html` is in scope.
  - `test_parse_lastmod_accepts_date_and_datetime`: `"2026-12-01"` → `2026-12-01T00:00Z`; `"2026-12-05T04:38:05+00:00"` and `"…Z"` parse; `None` and `"junk"` → `None`.
  - `test_directory_index_url_keeps_original_form`: for `https://example.test/docs/guide/index.html?utm_source=x`, `canonical_key` is `https://example.test/docs/guide`, and a `Node` built from it keeps `url` equal to the original string (D13: original for output, key for lookup).
  - `test_crawl_and_render_default_false`.
  - `test_sitemapper_imports_no_csa_or_llm`: an AST scan of `src/sitemapper` finds no import of `csa`, `langchain`, `google.genai`, `anthropic` or `openai`.
- [ ] **Step 2:** `uv run pytest tests/sitemapper/test_urls.py -v`: FAIL.
- [ ] **Step 3:** Implement with `urllib.parse` and `datetime.fromisoformat` (normalise a trailing `Z`; a date-only value is promoted to midnight UTC).
- [ ] **Step 4:** Run `uv lock` (the `render` extra must resolve; a default `uv sync` still installs no Playwright). Tests PASS. Run the gate, and `uv sync --locked` succeeds.
- [ ] **Step 5:** Commit `feat(sitemapper): models, scope and url keys` with `pyproject.toml`, `uv.lock` and `ci.yml`.

### Task 2: Robots and polite fetcher

**Files:**
- Create: `src/sitemapper/robots.py`, `src/sitemapper/fetcher.py`
- Test: `tests/sitemapper/test_fetcher.py`; fixtures `tests/sitemapper/fixtures/robots_{aws,gcp,learn}.txt`, copied verbatim from the live files on 2026-12-05.

**Interfaces:**
- `robots.py`:
  - `Robots.parse(text: str, user_agent: str) -> Robots`. It drops blank lines and comments before grouping.
  - `Robots.allowed(path: str) -> bool`. Longest match wins, and `Allow` wins ties; `*` and `$` are supported.
  - `Robots.crawl_delay: float | None` and `Robots.sitemaps: tuple[str, ...]`. `Sitemap:` lines are global: they are collected from anywhere in the file, inside or outside any user-agent group.
- `fetcher.py`:
  - `Fetched(url, final_url, status, content_type, body: bytes, etag, last_modified, not_modified: bool)`.
  - `class Fetcher`:
    - `__init__(self, config: MapConfig, client: httpx.AsyncClient, *, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep, robots_cache: RobotsCache | None = None)`;
    - `async def robots(self, host) -> Robots`. It goes through a raw path that skips `allowed()` and reserves no interval slot. Outcomes:
      - 2xx: parse;
      - 401, 403, 404 and other 4xx except 429: allow all (RFC 9309 §2.3.1.3 treats 4xx as "unavailable", which means allow all; the review's 401/403-deny suggestion is not applied for that reason);
      - 429, 5xx or timeout: back off once by `Retry-After` (capped 60 s), then disallow all for this run, with a warning.
    - `async def get(self, url, *, kind: Literal["page","toc","sitemap"]="page", etag=None, last_modified=None) -> Fetched | None`. It sends `follow_redirects=False` and follows up to 5 hops itself, checking `allowed()` on each hop. `kind` picks the timeout (`httpx.Timeout(read, connect=10)`) and retries: `page` and `toc` use the page values, `sitemap` the sitemap values (Global Constraints). Only `httpx.HTTPError`, 429 and 5xx are retried; any other exception escapes at once.
    - `config: MapConfig`, a documented public attribute.
    - `requests: int`, a public counter of network sends by `get` and `head` (each retry and redirect hop counts; robots.txt fetches do not). `build` reads it for `BuildReport.requests`, and the live tests read it for their request counts.
    - `async def head(self, url) -> Fetched | None`: same robots check, interval, redirect handling and `page` timeout and retries as `get`, with method HEAD.
    - `def stream_sitemap(self, url) -> AsyncIterator[bytes]`. It streams with `kind="sitemap"` and aborts past `max_sitemap_bytes`.
    - `def crawl_delay(self, host) -> float | None` (from the cached robots).
  - `RobotsCache` (a Protocol with `robots_get(host) -> tuple[str, datetime] | None` and `robots_put(host, text, fetched_at)`), implemented by `MapStore` (Task 4).

- [ ] **Step 1: Write the failing tests.**
  - `test_real_robots_files_are_obeyed`:
    - AWS: `crawl_delay == 5.0` and `/AmazonRDS/2012-04-23/APIReference/x.html` is disallowed;
    - GCP: `/java/docs/reference/x` is disallowed, while its `Allow` carve-out is allowed;
    - Learn: `/en-us/answers/search?q=x` is disallowed;
    - AWS and GCP: `robots.sitemaps` is non-empty and holds the live index URL (`https://docs.aws.amazon.com/sitemap_index.xml`; GCP's line follows a `User-agent: Google-DevRel` group).
  - `test_requests_counter_excludes_robots`: after the robots fetch, one `get` answered 200 and one answered 503 then 200 give `fetcher.requests == 3`.
  - `test_concurrent_requests_respect_interval`: four `gather`ed gets on one host give recorded send times at least `0.5` s apart (fake clock).
  - `test_robots_fetch_reserves_no_slot`: with Crawl-delay 5, the first `get` after the robots fetch is sent at fake time 0.
  - `test_robots_4xx_allows_all_and_429_disallows_for_run`: 403 → a later `get` is sent; 429 then 429 → a sleep of the `Retry-After` value is recorded and `get` returns `None` without sending.
  - `test_429_delays_all_workers`: a 429 with `Retry-After: 2` puts `2.0` in the recorded sleeps, and the next request on that host by any worker is at least 2 s later.
  - `test_retry_after_http_date_is_capped_at_60`.
  - `test_retries_stop_at_max_retries`: a repeating 503 gives exactly 3 calls to the target URL (robots.txt is not counted), then `None`.
  - `test_sitemap_kind_uses_long_timeout`: the handler records `request.extensions["timeout"]`; `read` is 120 for `kind="sitemap"` and 15 for `kind="page"` and `kind="toc"`, and `connect` is 10 for all three; a repeating 503 on `kind="toc"` gives 3 calls, on `kind="sitemap"` 2.
  - `test_non_http_exception_is_not_retried`: a transport raising `ValueError` makes exactly 1 call and the `ValueError` propagates.
  - `test_redirect_hops_are_robots_checked`: a 301 into a disallowed path returns `None` and never requests it.
  - `test_head_is_robots_checked_and_follows_redirects`: the request method is `HEAD`; a 301 → 200 gives `status == 200` and the final URL; a disallowed path sends nothing.
  - `test_conditional_get_returns_not_modified_on_304`.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement. A per-host `asyncio.Lock` reserves `next_allowed = max(now, next_allowed) + interval`. Sleeping happens outside the semaphore. Backoff is `min(2**attempt + jitter, 30)`; a `Retry-After` value is used without jitter.
- [ ] **Step 4:** Tests and gate PASS.
- [ ] **Step 5:** Commit `feat(sitemapper): wildcard robots and polite fetcher`.

### Task 3: Sitemap streaming and child selection

**Files:**
- Create: `src/sitemapper/sitemaps.py`
- Test: `tests/sitemapper/test_sitemaps.py`; fixtures: an AWS-style index (no lastmod, `ja_jp/` and `site_map/` children), a trimmed Learn index (BOM kept, Learn-style children names), a GCP-style datetime lastmod child, a gzip child, an HTML 200 response and broken XML.

**Interfaces:**
- `async def read_sitemap(url, fetcher) -> tuple[Literal["index","urlset","bad"], list[SitemapEntry]]`. It parses incrementally with `XMLPullParser` fed from `stream_sitemap`, matches `{*}loc` and `{*}lastmod`, clears each `url`/`sitemap` element and ignores `xhtml:link`. A body starting `\x1f\x8b` is gunzipped (only `.xml.gz` bodies; httpx already decodes `Content-Encoding`).
- `async def index_url(scope, fetcher) -> str | None`: the robots `Sitemap:` line, else `{origin}/sitemap.xml`, else `/sitemap_index.xml`.
- `async def list_children(scope, fetcher) -> list[tuple[str, str | None]]`: `(child_url, lastmod_raw)` for in-scope children of the index, one request, no child fetch. A root `<urlset>` gives `[(root_url, None)]`. Used for the generic directory (D5).
- `child_may_contain(child_url: str, scope: Scope) -> bool`:
  - an opaque name `^(?P<product>.+)_(?P<locale>[a-z]{2}[-_][a-z]{2})_\d+\.xml$` is kept when both hold:
    - locale: with `scope.locale` set, it must equal it (case-insensitive, `-`/`_` equivalent); with `scope.locale=None`, any locale is accepted;
    - product: it must equal the root's first path segment after the locale segment, or the root's first path segment when the root has no locale segment; a root with an empty path accepts any product;
  - `sitemap_N_of_M.xml` is kept;
  - any other child is kept when its directory and the root path are prefix-related;
  - the child URL also passes `in_scope`'s locale and exclude rules.
  - `list_children` applies it; nested indexes are followed to depth 3 (one request per nested index).
- There is no whole-index discovery pass: L1 and L2 are per guide (Tasks 6 and 7), and `--all` (Task 10) goes guide by guide, so per-child skip state lives on the guide row (`index_lastmod`, `l2_at`).

- [ ] **Step 1: Write the failing tests.**
  - `test_out_of_scope_and_locale_children_are_dropped`: with root `/lambda/latest/dg/`, `list_children` returns only the lambda child; `ja_jp/lambda/...` is dropped.
  - `test_learn_children_selected_by_docset_and_locale`: from `azure_en-us_1.xml`, `azure_de-de_1.xml` and `azure-sphere_en-us_1.xml`, only the first is kept for root `/en-us/azure/` with locale `en-us`.
  - `test_generic_opaque_children_without_scope_locale`: root `https://example.com/docs/` with `locale=None`: `docs_en-us_1.xml` and `docs_fr-fr_1.xml` are both kept, `blog_en-us_1.xml` is not.
  - `test_generic_opaque_children_root_without_locale_segment`: root `https://example.com/docs/` with `locale="en-us"`: `docs_en-us_1.xml` is kept; `docs_fr-fr_1.xml` and `api_en-us_1.xml` are not.
  - `test_list_children_fetches_index_only`: on a 3-child index, 1 non-robots request, and the result carries each child's `lastmod_raw`.
  - `test_bad_sitemaps_are_reported_and_gzip_is_read`: HTML and broken XML give kind `"bad"` without raising; a gzip child is read.
  - `test_bom_prefixed_index_parses`: the Learn index fixture keeps the live file's leading UTF-8 BOM, and `read_sitemap` returns kind `"index"` with every child.
  - `test_streaming_parse_handles_xhtml_alternates`: a synthetic 20,000-url child with 10 `xhtml:link` alternates per url yields 20,000 entries; `ElementTree.fromstring` is not called (monkeypatched to raise).
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Tests and gate PASS.
- [ ] **Step 5:** Commit `feat(sitemapper): streaming sitemap reading with child selection`.

### Task 4: Store

**Files:**
- Create: `src/sitemapper/store.py`
- Test: `tests/sitemapper/test_store.py`

**Interfaces:**
- `class MapStore`, built with `__init__(self, path: Path)`, one connection opened with `check_same_thread=False`, guarded by a `threading.Lock`, WAL with `journal_size_limit=8388608` and `wal_autocheckpoint=1000`, `busy_timeout=5000` and `auto_vacuum=INCREMENTAL` (set before the first `CREATE TABLE`, since it cannot be turned on later without a full `VACUUM`). Tables:
  - `sites(site PK, directory_url, directory_hash, directory_at)`;
  - `guides(id PK, site, root UNIQUE, name, tokens, seeded, areas, index_lastmod, sitemaps, toc_url, toc_kind, toc_hash, toc_etag, toc_last_modified, toc_changed_at, toc_checked_at, l2_at, last_used_at, complete)`. `root` is stored as given, with its trailing slash (D13);
  - `guides_fts(name, tokens)`; `tokens` already holds the seed aliases and area words (Task 6);
  - `nodes(rowid PK, guide_id, key, url, title, breadcrumbs, parent_key, depth, ord, lastmod, source, etag, last_modified)`, with UNIQUE `(guide_id, key)` (headings use the synthetic key);
  - `nodes_fts(title, breadcrumbs, url_tokens)`: a standalone FTS table whose rowid is `nodes.rowid`, with columns in exactly that order; heading rows are not indexed;
  - `robots(host PK, text, fetched_at)`;
  - `aliases(alias PK, key)` (crawl only);
  - `links(src, dst)` (crawl only).
- Directory and guide methods:
  - `replace_directory(site, guides: Iterable[Guide], directory_url, directory_hash, now) -> None`. It upserts by root and persists every `Guide` field, `sitemaps` included. Seeded guides survive. A stored `seeded=1` row keeps its `name`, `tokens`, `areas` and `seeded` when an unseeded guide with the same root arrives (D5); only `index_lastmod` and `sitemaps` are taken from it. A guide whose stored non-null `index_lastmod` differs from the new one gets `complete=0`.
  - `guide_by_root(root) -> Guide | None`, `guide_state(root) -> GuideState | None`, `iter_guides(site: str | None = None) -> Iterator[Guide]`.
  - `replace_guide_tree(root, nodes: Sequence[Node], *, toc_hash, toc_url, etag, last_modified, now) -> bool`:
    - when the stored hash equals `toc_hash` and `complete=1`, it writes only `toc_checked_at`, `toc_etag`, `toc_last_modified` and `toc_url` (a devsite leaf may have moved while the tree stayed the same) and returns False;
    - otherwise, in one transaction, it deletes the guide's `source="toc"` nodes and their FTS rows, then inserts the new ones with replace-on-conflict on `(guide_id, key)`: a toc row replaces a `sitemap` or `crawl` row with the same key (its FTS row too), keeping that row's `lastmod`. It sets `complete=1`, `toc_checked_at=now` and `toc_url`, and returns True;
    - `toc_changed_at=now` and `l2_at=NULL` are set only when the stored `toc_hash` was non-null and differs (D8). L2 `source="sitemap"` nodes survive a TOC change; `l2_at=NULL` makes the next page check re-merge lastmods.
  - `set_checked(root, now, *, etag, last_modified) -> None` (a 304 recheck).
  - `set_toc_kind(root, kind: Literal["json","devsite","sitemap","none"]) -> None`.
  - `merge_l2(root, nodes: Sequence[Node], now) -> int`. The caller builds the `source="sitemap"` nodes (titles, breadcrumbs, parents) with Task 6's `nodes_from_entries`, so the store derives nothing and imports nothing from `sites.py`. In one transaction it sets `lastmod` on existing nodes with the same key (keeping their title and source), inserts the others as given, deletes earlier `source="sitemap"` nodes (and their FTS rows) that `nodes` no longer lists, and sets `l2_at=now`. It returns the number of inserted nodes.
  - `touch(root, now)`.
- Read methods:
  - `route(query, *, site, limit=3) -> list[GuideHit]`. Like `search`, it ORs the quoted terms, each as a prefix query (`"secrets"*` matches the token `secretsmanager`, `"api"*` matches `apigateway`). It orders by `bm25(guides_fts) - 2.0 * seeded` ascending (SQLite's bm25 is lower for better matches, so seeded guides move up), skips guides with `toc_kind="none"`, and returns `GuideHit.score = -(bm25 - 2.0 * seeded)` (higher is better). No match gives `[]`.
  - `search(query, *, guide_root, limit=15) -> list[NodeHit]`. It ORs the quoted terms and ranks with `bm25(nodes_fts, 5.0, 3.0, 2.0)`. An empty token list gives `[]`. Only nodes with a url are returned.
  - `search_site(query, *, site, limit=15) -> list[tuple[str, NodeHit]]`: the same ranking over every `complete=1` guide of the site, seeded guides first on equal rank; used when `route` gives `[]`.
  - `children_of(guide_root, parent_key: str | None, *, limit: int = 15, offset: int = 0) -> tuple[list[NodeHit], int]`: one page of children in `ord` order and the total child count.
  - `find(key: str) -> tuple[str, NodeHit] | None` (guide root and hit; checks `aliases` too).
  - `guide_for(url) -> Guide | None`: the longest root with `key == root.rstrip("/") or key.startswith(root)`, where `key = canonical_key(url)` (D13).
  - `iter_nodes(root) -> Iterator[Node]`.
- Robots and crawl methods:
  - `robots_get(host)` / `robots_put(host, text, fetched_at)` (the `RobotsCache` protocol).
  - `upsert_crawl_node(root, node: Node, *, etag, last_modified) -> None` (never overwrites a `source="toc"` title), `node_validators(key) -> tuple[str | None, str | None]`.
  - `put_alias(alias, key)`, `put_links(src, dsts: Sequence[str])` (replaces `src`'s rows), `links_of(src) -> list[str]`.
- Housekeeping:
  - `evict(max_bytes: int, *, keep: Sequence[str] = ()) -> list[str]`. While `(page_count - freelist_count) * page_size > max_bytes`, it deletes the least recently used guide tree that still has nodes, clears that guide's `toc_etag`, `toc_last_modified`, `toc_checked_at` and `l2_at`, sets `complete=0` (keeping `toc_hash` and `toc_changed_at`, so freshness survives), then runs `INSERT INTO nodes_fts(nodes_fts) VALUES('optimize')` (FTS5 deletes only add tombstones until segments merge) and `PRAGMA incremental_vacuum` before measuring again. After the last eviction it runs `PRAGMA wal_checkpoint(TRUNCATE)`. The cap covers the main file only; the `-wal` file is bounded by `journal_size_limit`. It never deletes `guides` or `sites` rows and never evicts a root in `keep`. DocsMap calls `touch(root)` and then `evict(cap, keep=(root,))` after each load, so a guide just loaded is never the victim.
  - `stats() -> dict[str, int]`, `close() -> None`.

- [ ] **Step 1: Write the failing tests.**
  - `test_replace_guide_tree_is_atomic_and_dedups_fts`: replacing twice with the same nodes leaves 1 FTS row per url node; a changed tree drops the removed node from `search`.
  - `test_unchanged_hash_writes_nothing`: with `complete=1`, the node rows and `toc_changed_at` stay the same and only `toc_checked_at` moves; a call with the same nodes and a new `toc_url` returns False and `guide_state(root).toc_url` is the new URL.
  - `test_first_load_leaves_toc_changed_at_null_and_change_sets_it`: first load → `toc_changed_at is None`; a second load with a different hash → `toc_changed_at == now`.
  - `test_toc_change_keeps_l2_pages_and_resets_l2_at`: after `merge_l2` adds pages P and Q, a TOC change whose new tree includes Q (not P) succeeds without a UNIQUE error; `find(key(P))` still hits as `source="sitemap"`; Q has exactly one row, now `source="toc"` with the TOC title, and one FTS row; `guide_state(root).l2_at is None`.
  - `test_crawl_title_never_overwrites_toc_title`: a toc node "Configure memory" then `upsert_crawl_node` for the same key with title "Memory | AWS": the title stays "Configure memory", the etag is stored, and `search("memory")` returns 1 hit (one FTS row).
  - `test_removed_sitemap_url_is_deleted_on_l2_remerge`: `merge_l2` with sitemap nodes A and B, then again with only A: B is gone from `find` and from `search`; the guide's toc rows and another guide's rows are untouched.
  - `test_directory_refresh_keeps_seed_tokens`: a seeded guide `secretsmanager/latest/userguide/` with aliases, then `replace_directory` with an unseeded guide of the same root named "Secretsmanager": `name`, `tokens`, `areas` and `seeded` are the seed's, `index_lastmod` is the directory's, and `route("rotation")` still finds it.
  - `test_generic_guide_sitemaps_roundtrip`: a `Guide` with two `sitemaps` and a joined `index_lastmod` reads back equal through `guide_by_root`.
  - `test_heading_nodes_are_parents_not_hits`: a heading `{root}#h0` with two children: `children_of(root, "{root}#h0")` gives both; `search` never returns the heading.
  - `test_l2_merge_keeps_toc_titles_and_removes_retired_sitemap_pages`.
  - `test_search_ranks_title_over_url_and_ors_terms`: `"configure lambda memory size limit"` returns hits, and the title match ranks first.
  - `test_route_prefers_seeded_guide_and_skips_toc_none`: `"lambda"` routes to `lambda/latest/dg/` (seeded) over `lambda/latest/api/`, and its score is higher; a `toc_kind="none"` guide `storage/` is never routed, its sub-guide `storage/blobs/` is.
  - `test_route_ors_prefix_terms_and_uses_aliases`: guides with literal token strings (no Task 6 import; `secretsmanager` with tokens `"aws secrets manager secrets rotation secretsmanager userguide"`, `AWSEC2` with tokens `"amazon ec2 ec2 compute instance aws ec2 user guide"`, a non-seeded guide with tokens `"apigateway api"`): `"rotate secrets manager secret"` routes to `secretsmanager/latest/userguide/` first; `"api throttling"` matches a non-seeded guide with token `apigateway` by prefix; `"ec2 instance"` routes to `AWSEC2/latest/UserGuide/`; `"zzz qqq"` gives `[]`.
  - `test_search_site_covers_loaded_guides_only`: two loaded guides and one with `complete=0`: hits come only from the loaded two, seeded first on a tie.
  - `test_children_of_pages`: a node with 40 children gives 15 then, with `offset=15`, the next 15, in `ord` order, with total 40.
  - `test_eviction_keeps_directory_and_drops_lru_guide`: three guides of about 2,000 nodes each, used at t1 < t2 < t3, cap set to fit two trees: only the t1 guide loses its nodes and gets `complete=0`; the t3 guide keeps every node; every `guides` row stays; `evict(cap, keep=(t1_root,))` evicts t2 instead.
  - `test_index_lastmod_change_marks_guide_incomplete`.
  - `test_robots_cache_roundtrip`, `test_l2_merge_is_atomic` (a failure inside `merge_l2` leaves neither the rows nor `l2_at`), `test_crawl_writes_roundtrip` (`upsert_crawl_node`, `put_alias` → `find`, `put_links` → `links_of`, `node_validators`), `test_iter_guides_and_nodes`.
  - `test_store_usable_from_worker_thread`: `await asyncio.to_thread(store.search, ...)` works.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement. `url_tokens` is the URL path; the unicode61 tokenizer splits it on `/._-`. `guides_fts` is created with `prefix='2 3'` so prefix routing stays fast.
- [ ] **Step 4:** Tests and gate PASS.
- [ ] **Step 5:** Commit `feat(sitemapper): sqlite store with guide trees, fts and lru eviction`.

### Task 5: HTML metadata parsing

**Files:**
- Create: `src/sitemapper/parse.py`
- Test: `tests/sitemapper/test_parse.py`; fixture `devsite_page.html`, captured live from `https://docs.cloud.google.com/run/docs/overview/what-is-cloud-run` with its `&nbsp;|&nbsp;` entities intact.

**Interfaces:**
- `ParsedPage(title: str, description: str, canonical: str | None, breadcrumbs: tuple[str, ...], links: tuple[str, ...], toc_rel: str | None)`.
- `parse_html(html: str, base_url: str) -> ParsedPage`:
  - the title prefers JSON-LD BreadcrumbList's last item, then `og:title`, then `<title>`, with whitespace including U+00A0 collapsed and the text split on ` | ` / ` - ` (first part kept);
  - breadcrumbs are the BreadcrumbList without its last item;
  - `toc_rel` is Learn's `<meta name="toc_rel">`.
- Used by Task 6 (devsite nav) and Task 8 (crawl).

- [ ] **Step 1: Write the failing tests.**
  - `test_live_devsite_title_with_nbsp_is_stripped`: the title is `"What is Cloud Run"` and the breadcrumbs are `("Cloud Run",)`.
  - `test_canonical_meta_and_toc_rel`.
  - `test_relative_links_become_absolute_and_junk_dropped` (`mailto:`, `javascript:`, `#x`).
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement with a stdlib `HTMLParser` subclass and `json.loads` per `application/ld+json` block.
- [ ] **Step 4:** Tests and gate PASS.
- [ ] **Step 5:** Commit `feat(sitemapper): html title, breadcrumb and canonical parsing`.

### Task 6: Site adapters (L0 directory, L1 TOC)

**Files:**
- Create: `src/sitemapper/sites.py`
- Test: `tests/sitemapper/test_sites.py`; fixtures trimmed from the live files: `aws_sitemap_index.xml`, `aws_toc-contents.json`, `learn_bread_toc.json`, `learn_functions_toc.json` (with `../x?toc=&bc=`, `/azure/…`, `https://github.com/…`, `./` and no-href heading nodes), `gcp_docs_directory.html`, `gcp_run_docs_root.html` (the root page: tab links plus the product switcher), `gcp_run_docs_leaf.html` (from `/run/docs/overview/what-is-cloud-run`: full Guides book-nav, tabs wrapper, product switcher links), `gcp_agent_platform_root.html` (from `/gemini-enterprise-agent-platform`), `gcp_monitoring_leaf.html` (from `/monitoring/docs/monitoring-overview`).

**Interfaces:**
- `class SiteAdapter(Protocol)`:
  - `hosts: frozenset[str]`, `toc_kind: Literal["json","devsite","sitemap"]`;
  - `async def directory(self, scope: Scope, fetcher: Fetcher) -> tuple[str, list[Guide]]`, returning the directory URL and the guides;
  - `toc_url(self, guide: Guide) -> str | None`;
  - `toc_followup(self, guide: Guide, body: bytes, final_url: str) -> str | None`: a second URL to fetch for the tree, or `None`;
  - `parse_toc(self, guide: Guide, body: bytes, base_url: str, scope: Scope) -> list[Node]` (`base_url` is the final URL after redirects);
  - `l2_url(self, guide: Guide) -> str | None`.
- `toc_hash(nodes: Sequence[Node]) -> str`: sha256 of the sorted `(key, title, parent_key, depth, ord)` tuples as compact JSON (D8). Every adapter's result is hashed through it.
- `guide_tokens(root: str, *, name: str = "", aliases: str = "", areas: Sequence[str] = ()) -> str`, shared by every adapter. It joins the name, the aliases, the area keys with `_` turned into spaces, and the root's path segments, de-camel-cased with acronym runs kept together: split before an upper-case letter that follows a lower-case letter or a digit, and before the last capital of an upper-case run that is followed by a lower-case letter (`AWSEC2` → `aws ec2`, `AWSSimpleQueueService` → `aws simple queue service`, `AmazonElastiCache` → `amazon elasti cache`, `AmazonRDS` → `amazon rds`, `AmazonS3/latest/userguide` → `amazon s3 userguide`). `latest` and version segments (`2012-04-23`) are dropped. Joined lower-case slugs (`secretsmanager`, `apigateway`) are reached by `route`'s prefix terms and, for seeds, by the seed name and aliases.
- `AwsAdapter` (`docs.aws.amazon.com`), as D5–D7. A non-seeded guide's name is its de-camel-cased first segment, title-cased.
- `LearnAdapter` (`learn.microsoft.com`):
  - the directory comes from `bread/toc.json` `href`/`toc_title`, with the locale inserted;
  - the TOC is `{root}toc.json`; hrefs are resolved with `urljoin` against `base_url`; `toc` and `bc` are stripped, `view` is kept, the locale is inserted;
  - external and out-of-scope hrefs are dropped (`/training/`, `/samples/`);
  - no-href nodes become headings with key `{root}#h{ord}`;
  - `toc_followup` and `l2_url` are `None`.
- `DevsiteAdapter` (hosts `docs.cloud.google.com`, `cloud.google.com`, `developers.google.com`, `firebase.google.com`):
  - the directory is the distinct `/…/docs` links on `{origin}/docs`;
  - `toc_url` is the guide root page. `toc_followup` (D6) returns `None` when the root page's book-nav already has ≥ 20 links under the product prefix; otherwise the second link of the product's lower `devsite-tabs` bar (the bar whose first resolved link is the guide root; absolute hrefs resolved), else the first book-nav link under the root that is not the root itself, else `None`;
  - parsing walks only `nav.devsite-book-nav` with a ul/li depth stack, so `devsite-nav-title` texts (including no-href ones, keyed `{root}#h{ord}`) become breadcrumbs;
  - hrefs must be in scope and under the product prefix (the root's first path segment, e.g. `/monitoring/`), with `#…` stripped; the root itself and every lower-tab-bar href (`…/apis`, `…/samples`, `…/resources`, `…/quotas`) are dropped;
  - `l2_url` is `None`.
- `GenericAdapter` (any other host, `toc_kind="sitemap"`):
  - `directory` calls `list_children` (one request) and groups children by root (D5): root = `dirname(child)`, or the scope root when the child names are opaque; `Guide.sitemaps` holds the group's child URLs in index order and `Guide.index_lastmod` their `lastmod_raw` values joined with `|`;
  - `toc_url(guide)` is `guide.sitemaps[0]`; `ensure_guide` reads every URL in `guide.sitemaps` with `read_sitemap` (L1 = the L2 fetch);
  - `nodes_from_entries(guide, entries, scope, *, source: Literal["toc","sitemap"] = "toc") -> list[Node]` builds the tree with `path_hierarchy`; each node's title is its de-slugged, title-cased last path segment (crawl, when on, replaces it with the page title). Generic L1 uses `source="toc"` (the sitemap is this guide's TOC, so `replace_guide_tree` retires pages the sitemap drops); AWS L2 (Task 7) uses `source="sitemap"` and passes the result to `store.merge_l2`;
  - `l2_url` is `None`.
- `path_hierarchy(urls, root) -> dict[str, tuple[str, ...]]`. It de-slugs and title-cases segments, and drops `{latest, docs, dg, ug, userguide, developerguide, devguide, en-us}` and the file name.
- `adapter_for(host) -> SiteAdapter`.

- [ ] **Step 1: Write the failing tests.**
  - `test_aws_directory_drops_locales_and_site_map`: the 6-child fixture gives 3 guides, with roots ending `/lambda/latest/dg/` and so on.
  - `test_aws_directory_tokens_split_acronyms`: `AWSEC2/latest/UserGuide` gives tokens containing `aws`, `ec2`, `user`, `guide`; `AWSSimpleQueueService/latest/SQSDeveloperGuide` gives `simple`, `queue`, `service`, `sqs`, `developer`; `AmazonRDS/latest/UserGuide` gives `rds`; `latest` is absent.
  - `test_aws_toc_gives_titles_and_ancestor_breadcrumbs`: `concepts-basics.html` ("Core concepts") gets breadcrumbs `("Event Functions",)` and parent `lambda-functions-chapter.html`; its child `concepts-how-lambda-runs-code.html` ("Running code") gets `("Event Functions", "Core concepts")`.
  - `test_learn_directory_from_bread_toc`: `azure-functions` gets name `"Azure Functions"` and root `https://learn.microsoft.com/en-us/azure/azure-functions/`.
  - `test_learn_toc_dotdot_and_toc_query_stripped`, `test_learn_toc_localeless_azure_path`, `test_learn_toc_headings_are_keyed_nodes_never_hits` (heading key `{root}#h{ord}`, `url is None`, its children's `parent_key` is that key), `test_learn_toc_drops_external_and_training`.
  - `test_learn_toc_redirect_resolves_against_final_url`: with `base_url=".../azure-sql/toc.json?view=azuresql"`, a `./x` href becomes `.../azure-sql/x`.
  - `test_gcp_directory_from_docs_page`: it holds `/run/docs/` and `/bigquery/docs/`, and the `/java/docs/reference/` links are excluded by scope.
  - `test_devsite_toc_followup_picks_guides_tab`: on the run root fixture it returns `https://docs.cloud.google.com/run/docs/overview/what-is-cloud-run` (the lower bar's second link, an absolute href).
  - `test_devsite_root_with_full_nav_needs_no_followup`: fixture `gcp_agent_platform_root.html` (≥ 20 book-nav links under `/gemini-enterprise-agent-platform/`): `toc_followup` is `None` and `parse_toc` on the root gives ≥ 20 url nodes.
  - `test_devsite_root_without_tab_bar_falls_back_to_book_nav`: a synthetic root with no lower `devsite-tabs` bar and book-nav links `/x/docs` and `/x/docs/intro`: `toc_followup` returns `/x/docs/intro`; with neither, it returns `None`.
  - `test_devsite_root_with_only_its_tab_link_parses_to_zero_nodes`: a `sql/docs`-style root whose book-nav holds only `/sql/docs` and no lower bar: `toc_followup` is `None` and `parse_toc` gives 0 url nodes (Task 7 then sets `toc_kind="none"`).
  - `test_generic_directory_groups_children_sharing_a_root`: an index with `https://example.test/sitemap-0.xml` and `sitemap-1.xml` (lastmods `a`, `b`) gives one guide with root `https://example.test/`, `sitemaps` both URLs and `index_lastmod == "a|b"`.
  - `test_devsite_leaf_nav_has_at_least_50_nodes`: the leaf fixture gives ≥ 50 url nodes under `/run/`, and none of `/run/docs`, `/run/docs/apis`, `/run/docs/samples`, `/run/docs/resources`.
  - `test_devsite_tree_keeps_sibling_prefixes`: fixture `gcp_monitoring_leaf.html` (from `/monitoring/docs/monitoring-overview`) keeps `/monitoring/alerts/…` and `/monitoring/agent/…` nodes, ≥ 150 url nodes in total.
  - `test_devsite_nav_headings_become_breadcrumbs`, `test_devsite_nav_ignores_product_switcher`: `/`, `/docs`, `//console.cloud.google.com/` and `/bigquery/docs` (another product) are absent.
  - `test_devsite_noise_does_not_change_toc_hash`: the leaf fixture and a copy with a different `<cloudx-track userCountry=…>` element and header attributes give equal `toc_hash`.
  - `test_toc_hash_changes_when_a_node_is_added`.
  - `test_generic_nodes_from_entries_have_titles_and_hierarchy`: `/guide/getting-started/install-cli.html` gets title `"Install Cli"` and breadcrumbs `("Getting Started",)`.
  - `test_path_fallback_drops_structural_segments`: `/lambda/latest/dg/foo-bar.html` → `("Lambda",)`.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement. The Learn TOC is up to 5.4 MB: it is parsed with one `json.loads` and walked iteratively, with no extra request per node.
- [ ] **Step 4:** Tests and gate PASS.
- [ ] **Step 5:** Commit `feat(sitemapper): aws, learn, devsite and generic adapters`.

### Task 7: DocsMap, the lazy layers

**Files:**
- Create: `src/sitemapper/docsmap.py`
- Test: `tests/sitemapper/test_docsmap.py`

**Interfaces:**
- `class DocsMap`, built with `__init__(self, store: MapStore, config: MapConfig, *, client: httpx.AsyncClient, fetcher: Fetcher | None = None, clock: Callable[[], datetime] = utcnow, seeds: Mapping[str, Sequence[Guide]] | None = None, scopes: Mapping[str, Scope] | None = None)`, where `scopes` is keyed by site; a site with no entry uses `Scope(root=f"https://{site}/", mode="domain")`. With `fetcher=None` it builds one `Fetcher(config, client, robots_cache=store)`; tests pass a fake-clock `Fetcher`. The caller owns and closes `client` and `store`.
  - `async def ensure_directory(self, site) -> bool` (L0). It builds once, then re-reads after `directory_ttl_hours`, under the budget. It merges `seeds[site]` into the parsed guides before `replace_directory` (seed wins on a root collision, D5), and writes the seeds alone when the directory fetch fails or overruns.
  - `async def ensure_guide(self, root, *, budget_s: float | None = None, wait: bool = False) -> Literal["ready","loading","none","failed"]` (L1):
    - which URL: when `GuideState.toc_url` is set (any earlier load, including an evicted guide), it is fetched directly and `toc_followup` is skipped (1 request). Only when no `toc_url` is stored does it fetch `adapter.toc_url(guide)` and then `toc_followup` if any (≤ 2 requests);
    - a 404 on a stored devsite `toc_url` reruns root plus followup once (2 more requests), and the new leaf is written by `replace_guide_tree` (which stores `toc_url` even when the hash is unchanged, Task 4); a 404 on the adapter's own TOC URL, or a parse with 0 url nodes, sets `toc_kind="none"` and returns `"none"`;
    - a transient failure (`Fetcher.get` returns `None` after retries, or the body does not parse) returns `"failed"`: it leaves `complete`, `toc_kind` and `toc_url` unchanged, so the next touch tries again. `build` lists failed roots in `BuildReport.failed`;
    - first touch is `guide_state` missing or `complete=0` (never loaded, evicted, or generic index lastmod changed): fetch as above, parse, `replace_guide_tree`;
    - `toc_kind="sitemap"` (generic): read every URL in `guide.sitemaps` with `read_sitemap`, build with `nodes_from_entries`; guides with `index_lastmod` are never TTL-rechecked (D9);
    - other later touches recheck when `toc_checked_at` is older than `toc_ttl_hours`: conditional GET on the stored `toc_url` (304 → `set_checked`), else parse and `replace_guide_tree` (the parsed hash decides);
    - after each write it calls `store.touch(root)` and then `evict()`;
    - it runs in a shielded background task kept in `self._loads[root]` and waits at most `budget_s` (default `config.load_budget_s`), then returns `"loading"`; `wait=True` awaits completion (eval and CLI only).
  - `async def ensure_pages(self, root) -> bool` (L2). With an `l2_url` (AWS) it fetches it when `l2_at` is NULL or older than `l2_ttl_days`, builds `source="sitemap"` nodes with `nodes_from_entries` and calls `store.merge_l2`. Without one (Learn, GCP, generic: L2 is L1, D7) it calls `ensure_guide(root)` under the budget. It returns True when the guide's page data is loaded.
  - `async def browse(self, site, query, *, guide: str | None = None, node: str | None = None, limit: int = 15, offset: int = 0) -> BrowseResult`:
    - search mode routes with `store.route` and loads the top guide under the budget, then calls `store.search`. When the top guide gives fewer than 5 hits, the second routed guide is searched too if it is already ready; if not, its load starts in the background and this call does not wait (D10: one cold guide per browse). `limit` caps the total: the second guide is searched with `limit - len(first_hits)`. `offset` is ignored in search mode;
    - when `route` gives `[]`, it calls `store.search_site(query, site=site, limit=limit)` over the loaded guides, grouped by guide, and fetches nothing; with no loaded guide it starts background loads of the 2 seeded guides of the site tagged with the most areas (ties by seed order; the framework seed first) and returns `"unverified"`;
    - tree mode (`query == ""` and `guide` set) returns one page of `children_of(guide, node, limit=limit, offset=offset)`;
    - `BrowseResult.more` is `total - offset - len(hits)` in tree mode and always 0 in search mode (search never pages; the agent narrows the query or walks the tree).
  - `def nearest(self, url_or_claim: str, *, site: str) -> str | None`: store only (`route` + `search` on loaded guides), never fetches.
  - `async def is_real(self, url) -> Literal["mapped","head_ok","missing","unknown"]`. The ladder: `store.find(canonical_key(url))` over every loaded node (keys are unique per URL, so a GCP node under `/monitoring/alerts/` outside its guide root `/monitoring/docs/` is found here) → `guide_for` (L0) picks the guide to load, then `find` after `ensure_guide` and again after `ensure_pages` → one `fetcher.head` (200 → `head_ok`, 404/410 → `missing`). An official host (any `scopes` site or adapter host) with no guide still gets the HEAD. Only a non-official host or a budget overrun gives `"unknown"`. A HEAD on a renamed Learn folder (e.g. `azure/ai-foundry/`) returns 200 without redirecting, while a GET redirects to the new folder; `head_ok` is accepted there, since the URL still serves a page.
  - `def guide_changed_at(self, url) -> datetime | None`, from the store only, with no fetch.
  - `async def prewarm(self, site, areas: Iterable[str]) -> None`. It loads up to `prewarm_max_guides` seeded guides whose `areas` intersect, sequentially, and never raises.
  - `def start_prewarm(self, site, areas: Iterable[str]) -> None`: wraps `prewarm` in a task kept in `self._tasks` (a set; done tasks remove themselves), so it is never garbage-collected mid-run.
  - `def evict(self, keep: Sequence[str] = ()) -> list[str]`, called after each L1/L2 write with the just-written root in `keep`.
  - `async def aclose(self) -> None`: cancels and awaits every task in `self._loads` and `self._tasks` (cancellation errors swallowed). Idempotent. It closes neither `client` nor `store`.
- `BrowseResult(status: Literal["ok","unverified"], reason: str | None, groups: list[GuideGroup], more: int = 0)`, with `GuideGroup(title, base, hits: list[NodeHit])`.

- [ ] **Step 1: Write the failing tests.** All tests inject a `Fetcher` whose `clock`/`sleep` are fake, so no test sleeps for real.
  - `test_cold_start_costs_one_directory_request_and_guide_at_most_two`: the transport counts non-robots requests. The first `browse("docs.aws.amazon.com", "lambda memory")` makes 1 directory request and 1 TOC request; a second call makes 0. A GCP guide costs 2 (root + guides-tab page). A Learn guide whose `toc.json` 404s costs 1 and is never routed again.
  - `test_aws_cold_browse_with_crawl_delay`: robots with `Crawl-delay: 5`, fake clock: the directory is sent at t=0 and the TOC at t=5; the result is `"ok"`.
  - `test_no_l2_request_without_page_check`: `browse` never requests `{guide}/sitemap.xml`; `is_real` on a URL missing from the TOC does.
  - `test_slow_guide_load_returns_unverified_within_budget`: the TOC handler awaits an `asyncio.Event`; with `load_budget_s=0.2`, `browse` returns `status="unverified"` in under 0.5 s of wall time. The test then sets the event and awaits `self._loads[root]`; the next `browse` is `"ok"`.
  - `test_toc_recheck_respects_ttl_and_304`: within 24 h there is no request; after it, one conditional GET; a 304 leaves `toc_changed_at` unchanged.
  - `test_evicted_guide_reloads_on_next_touch`: load, `store.evict` to a tiny cap, then `browse` inside the TTL: the nodes are back, at the cost of 1 TOC request, and `toc_changed_at` is still NULL.
  - `test_gcp_recheck_uses_stored_leaf_and_recovers_from_404`: a GCP guide loaded with 2 requests (root + Guides tab); after the TTL, the recheck requests only the stored leaf URL (1 request, never the root); after eviction, the reload is also 1 request to the leaf; when the leaf then returns 404, the root and the new Guides-tab page are requested (2 more), and although the new leaf's book-nav parses to the identical tree, the new leaf is stored as `toc_url` and the next recheck requests it.
  - `test_transient_failure_returns_failed_and_retries_next_touch`: a TOC answering 500 for every retry gives `"failed"`; `toc_kind` is still `"json"`, `complete` is still 0, and the next touch with a 200 gives `"ready"`.
  - `test_zero_node_guide_becomes_none`: a devsite root that parses to 0 url nodes gives `"none"`, `toc_kind="none"`, and a later `browse` routes past it with 0 requests to it.
  - `test_second_guide_cold_loads_in_background`: the top guide has 2 hits, the second guide is cold: the browse makes ≤ 2 guide requests (only the top guide's), returns the top guide's hits, and `self._loads` holds the second guide; once it completes, the same browse returns both groups with 0 requests.
  - `test_directory_refresh_keeps_seeds`: `seeds` holding `secretsmanager/latest/userguide/` with aliases, a directory listing the same root, and a directory that returns 500: in both cases `route("secrets rotation")` gives the seed with its aliases.
  - `test_unrouted_query_searches_loaded_guides`: with two loaded guides whose names share no word with `"set up paging for on-call"`, `route` gives `[]` and `browse` still returns `"ok"` hits from a loaded guide that has a node titled "Paging on-call responders", with 0 requests.
  - `test_browse_caps_total_hits_across_two_guides`: both guides loaded, the top guide has 3 matching nodes and the second 20, all with short titles: `browse(..., limit=15)` returns 2 groups with 15 hits in total.
  - `test_tree_mode_pages_children`: a node with 40 short children: `browse(site, "", guide=root, node=key)` gives 15 hits and `more == 25`; `offset=15` gives the next 15 and `more == 10`; `offset=30` gives 10 and `more == 0`.
  - `test_aclose_cancels_background_loads_and_prewarm`: with a hanging TOC handler, a `"loading"` browse and a `start_prewarm` leave tasks; `aclose()` returns, every task is done, the store still answers `stats()`, and a second `aclose()` is a no-op.
  - `test_site_without_scope_uses_domain_scope`: `DocsMap(scopes=None)` browsing `example.test` keeps nodes anywhere on `https://example.test/` and drops other hosts.
  - `test_generic_directory_costs_one_index_request`: a generic site with a 3-child index: `ensure_directory` makes 1 request; the first `browse` on one guide adds 1 (its child sitemap), and its hits have titles and breadcrumbs.
  - `test_generic_guide_refetched_only_when_index_lastmod_changes`: after 48 h with the same index lastmod, a browse re-reads the index only; with a changed lastmod for that child, the child is fetched again; other guides are not.
  - `test_results_never_off_site_or_other_locale`: TOC fixtures with `github.com`, `/de-de/` and `/ja_jp/` hrefs never appear in any `browse` output.
  - `test_tree_mode_returns_one_level`: `browse(site, "", guide=root)` gives the top-level nodes only, with `has_children` set, including heading nodes; `node="{root}#h0"` gives that heading's children.
  - `test_is_real_ladder`: a mapped URL gives `"mapped"` with 0 requests; a guide's landing page (`.../azure-functions`, root `.../azure-functions/`) resolves to that guide through `guide_for`; a URL missing from the TOC but in L2 gives `"mapped"`; a URL missing from both with HEAD 200 gives `"head_ok"`; HEAD 404 gives `"missing"`; an official-host URL with no guide gets one HEAD; a non-official host gives `"unknown"` with 0 requests; with the monitoring guide (root `/monitoring/docs/`) loaded, `/monitoring/alerts/x` gives `"mapped"` with 0 requests; for an unloaded Learn guide, a URL in its TOC gives `"mapped"` after 1 TOC request and no HEAD.
  - `test_nearest_never_fetches`: on an empty store it returns `None` with 0 requests.
  - `test_search_p95_under_50ms`: a module-scoped fixture seeds 200 guides × 250 nodes in one `executemany` transaction; the test times only `browse` over 50 varied queries on loaded guides: p95 under 50 ms, or under 150 ms when `sys.gettrace()` or coverage is active.
  - `test_prewarm_never_raises_and_caps_guides`.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Tests and gate PASS.
- [ ] **Step 5:** Commit `feat(sitemapper): lazy three-layer docs map with budgeted loads`.

### Task 8: Link crawler (opt-in)

**Files:**
- Create: `src/sitemapper/crawl.py`
- Test: `tests/sitemapper/test_crawl.py`

**Interfaces:**
- `CrawlStats(fetched: int, skipped: int, failed: int, capped: bool)`.
- `async def crawl(seeds, scope, config, fetcher, store, *, strategy: Literal["bfs","dfs"]="bfs", renderer: Renderer | None = None) -> CrawlStats`:
  - each page is stored with `store.upsert_crawl_node` as a `Node` with `source="crawl"` under the scope root's pseudo-guide, with its `etag`/`last_modified`;
  - the key is `canonical_key(rel=canonical)` when that is in scope, else `canonical_key(final_url)`; a differing request URL or redirect source goes to `store.put_alias`;
  - the GET is conditional on `store.node_validators(key)`; a 304 re-queues `store.links_of(key)`; a 200 calls `store.put_links`;
  - crawled titles never overwrite `source="toc"` titles;
  - `max_depth` and `max_pages` are logged and set `capped`.
- Called only when `config.crawl` is true.

- [ ] **Step 1: Write the failing tests.**
  - `test_bfs_stops_at_max_depth_and_max_pages`.
  - `test_variants_collapse_to_one_canonical_row`: `/a`, `/a/`, `/a#x`, a 301 `/old`→`/a` and a canonical pointing at `/a` give 1 node; `find(canonical_key("/old"))` hits it.
  - `test_rerun_crawl_follows_links_of_304_pages`.
  - `test_redirect_out_of_scope_is_not_recorded`, `test_non_html_responses_are_not_parsed`, `test_dfs_visits_depth_first`.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement with a `collections.deque` frontier and a `seen` set of keys.
- [ ] **Step 4:** Tests and gate PASS.
- [ ] **Step 5:** Commit `feat(sitemapper): opt-in bounded link crawler`.

### Task 9: JavaScript rendering (opt-in)

**Files:**
- Create: `src/sitemapper/render.py`
- Modify: `src/sitemapper/crawl.py`
- Test: `tests/sitemapper/test_render.py`

**Interfaces:**
- `PlaywrightRenderer(config: MapConfig)`, an async context manager. It imports `playwright.async_api` in `__aenter__` (results typed `Any`), waits for `networkidle` up to `page_timeout_s`, and raises `RenderUnavailable("uv sync --extra render && playwright install chromium")` when Playwright is missing.
- `needs_render(html) -> bool`: body text under 200 characters and an element with id `root`, `app` or `__next`.

- [ ] **Step 1: Write the failing tests.** `test_needs_render_detects_empty_spa_shell`; `test_missing_playwright_raises_render_unavailable` (`sys.modules["playwright"] = None`); `test_crawl_uses_renderer_only_when_needed`, with a fake `Renderer`.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement and wire it into `crawl`.
- [ ] **Step 4:** Gate PASS. Add `test_live_render_smoke` with `@pytest.mark.live`, skipped when Playwright is absent.
- [ ] **Step 5:** Commit `feat(sitemapper): opt-in playwright rendering`.

### Task 10: sitemapper CLI, `--all` and export

**Files:**
- Create: `src/sitemapper/cli.py`, `src/sitemapper/build.py`
- Modify: `pyproject.toml` (`[project.scripts] sitemapper = "sitemapper.cli:main"`, added here so no earlier commit installs a broken entry point), `uv.lock` (regenerated)
- Test: `tests/sitemapper/test_build.py`, `tests/sitemapper/test_sitemapper_cli.py`

**Interfaces:**
- `async def build(scope, store, config, *, client, fetcher: Fetcher | None = None, all_guides: bool = False, guides: Sequence[str] = ()) -> BuildReport`. It opens its own `DocsMap` over `store` and `aclose`s it before returning. Phases:
  - L0: `ensure_directory` (robots.txt is fetched first, as for any request).
  - L1 through `DocsMap.ensure_guide(..., wait=True)`, for: the `guides` given; else every directory guide with `all_guides`; else the guide containing ROOT (`store.guide_for(scope.root)`); else, for a generic site, every directory guide (L1 there is its sitemaps); else nothing (a cloud site root without `--guide`/`--all`: directory only, and the CLI prints `directory only: N guides; pass --guide URL or --all`).
  - L2 only with `all_guides`: `ensure_pages` for every guide whose adapter has an `l2_url` (AWS, D7). Learn and GCP sitemap children are never read (D1).
  - crawl only with `config.crawl`.
  - Every `"failed"` outcome adds its root to `BuildReport.failed`; `requests` is `fetcher.requests`.
  - With `render` true and `crawl` false it logs a warning and does nothing more. `RenderUnavailable` propagates.
- `BuildReport(guides: int, nodes: int, requests: int, failed: list[str], capped: list[str], crawl: CrawlStats | None)` and `complete = not (failed or capped)`.
- `estimate(guides: Sequence[Guide], adapter: SiteAdapter, interval_s: float) -> tuple[int, float]`: called after L0, so the guide list and the robots Crawl-delay are known. Requests = per guide not `complete`: 1 TOC request (devsite 2, generic `len(sitemaps)`), plus 1 for an `l2_url`; seconds = requests × `interval_s` (the per-host interval, `max(1/rate_per_host, crawl_delay)`).
- CLI (argparse; the client and fetcher come from module-level `_client()` and `_fetcher(config, client)` factories that tests monkeypatch):
  - `sitemapper map ROOT --db PATH [--guide URL]... [--all] [--mode …] [--include RE]... [--exclude RE]... [--locale L] [--crawl] [--render] [--dfs] [--max-pages N]`. `--all` builds L0, prints `estimate: N requests, ~M min`, then continues.
  - `sitemapper search QUERY --db PATH [--guide URL]` (`--guide` resolved with `store.guide_by_root`);
  - `sitemapper tree --db PATH --guide URL [--node KEY]`;
  - `sitemapper export --db PATH --format json|md --out FILE`, via `iter_guides`/`iter_nodes`. JSON is `{"guides": [...], "nodes": [n.model_dump(mode="json")...]}`; md is a nested bullet tree per guide with `[title](url)` leaves and `[`/`]` escaped;
  - `sitemapper stats --db PATH`.
  - Exit codes: 0 complete, 3 partial, 1 when the store has 0 guides, 2 on `RenderUnavailable`.

- [ ] **Step 1: Write the failing tests.** All use a fake-clock fetcher.
  - `test_defaults_fetch_no_content_pages`: on AWS, Learn and GCP fixtures, the recorded GET URLs are a subset of {robots, sitemaps, `toc-contents.json`/`toc.json` (incl. Learn `bread/toc.json`), the devsite directory page `{origin}/docs`, devsite guide-root and guides-tab pages}. HEAD requests are not part of a build and are not checked here.
  - `test_generic_site_default_map_has_titles_and_hierarchy`: `sitemapper map https://example.test/docs/` on a 2-child index exits 0, and `export` shows titled nodes nested by path.
  - `test_map_cloud_guide_root_loads_that_guide`: `sitemapper map https://docs.aws.amazon.com/lambda/latest/dg/` requests the directory and that guide's `toc-contents.json` only, and exits 0 with nodes.
  - `test_map_cloud_site_root_is_directory_only`: `sitemapper map https://docs.aws.amazon.com/` requests only the directory, prints the `directory only` hint and exits 0.
  - `test_all_prints_estimate_with_crawl_delay`: an AWS-style fixture with `Crawl-delay: 5` and 6 directory guides (6 TOCs + 6 L2 = 12 planned requests): the output contains `estimate: 12 requests, ~1 min`, printed after the directory request and before any TOC request.
  - `test_all_on_learn_and_gcp_reads_no_sitemap_children`: `--all` on Learn and GCP fixtures requests no sitemap URL (the mixed-product GCP `sitemap_N_of_80` child is never fetched) and loads every directory guide's L1.
  - `test_one_guide_500_is_reported_and_retried_next_run`: a generic 3-child index (each with lastmod) where one child answers 500: the exit code is 3 and `failed` lists its guide; the next run requests the index and that child only.
  - `test_interrupted_build_resumes`: a transport raising a test-local `_Abort(BaseException)` after 3 requests (so no retry or `except Exception` swallows it); `pytest.raises(_Abort)` around the first build; then a rerun: no duplicate nodes, and the completed guides are not refetched.
  - `test_all_build_removes_dropped_sitemap_urls`: an AWS-style `--all` build whose `{guide}/sitemap.xml` lists A and B (neither in the TOC), then, after `l2_ttl_days`, lists only A: after the rebuild B is gone from `export`.
  - `test_render_without_crawl_warns_and_does_nothing`.
  - `test_export_json_roundtrips_and_md_nests`.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement. A guide's rows and its `complete`/`l2_at` state are written in one transaction (`replace_guide_tree`, `merge_l2`), and only after a successful parse.
- [ ] **Step 4:** Run `uv lock`. Tests and gate PASS; `uv run sitemapper --help` works.
- [ ] **Step 5:** Commit `feat(sitemapper): cli, whole-site build with estimate, export` with `pyproject.toml` and `uv.lock`.

### Task 11: CTSR seeds, `browse_docs` and wiring

**Files:**
- Modify:
  - `config/sources/{aws,azure,gcp}.yaml` (a `docs_map:` block);
  - `src/csa/grounding/source_map.py` (`DocsMapSeed`, `DocsMapConfig` models and the validator);
  - `config/csa.yaml` and `src/csa/config.py` (`Paths.docs_map: str = ".csa/docs_map.sqlite"`, plus a `grounding.docs_map` block holding the `MapConfig` overrides);
  - `src/csa/grounding/tools.py` (`docs_map` kwarg, `browse_docs`, `docs_guide_changed_at`);
  - `src/csa/graph/build.py` (`production_context` passes the tools' DocsMap to `build_context`);
  - `src/csa/context.py` (`RunContext.docs_map: Any | None = None`);
  - `src/csa/cloud/design_agent.py` (`cloud_design_node` starts `prewarm` as a background task);
  - `config/tool_policy.yaml` (`browse_docs` added to `gcp_lead`, `aws_lead` and `azure_lead` and every other role that has a `search_*_docs` tool);
  - `tests/hooks/test_tool_policy_config.py` (`test_tool_policy_mirrors_gcp_for_each_cloud` must still pass: `browse_docs` carries no cloud name, so all three leads hold it);
  - `src/csa/cli.py` (`csa docs map`, with `_docs_client()` and `_docs_fetcher(config, client)` factories);
  - `.gitignore` (`.csa/`);
  - `tests/conftest.py` (the `s` fixture sets `paths.docs_map` to a `tmp_path` file);
  - `tests/grounding/test_backend.py` (`STAGE1_GCP_TOOLS` + `browse_docs`), `tests/grounding/test_tools.py:116-125`, `tests/stages/test_ideation.py:36-39`.
- Test: `tests/grounding/test_browse_docs.py`, `tests/test_cli_docs_map.py`

**Interfaces:**
- Schema:
  - `DocsMapSeed(Frozen)`: `root: str` (a full guide-root URL with trailing slash), `name: str` (required: the human product name, e.g. `AWS Secrets Manager`), `aliases: str = ""` (space-separated words people use for it, e.g. `ec2 compute instance vm`), `areas: list[CoverageArea] = []`. The seed's guide tokens are `guide_tokens(root, name=name, aliases=aliases, areas=areas)` (Task 6).
  - `DocsMapConfig(Frozen)`: `crawl: bool = False`, `render: bool = False`, `site: str`, `root: str`, `mode: Literal["root_path","domain"]`, `locale: str | None = None`, `exclude: list[str] = []`, `seeds: list[DocsMapSeed] = []`; `scope() -> sitemapper.models.Scope` builds `Scope(root, mode, exclude=tuple(exclude), locale=locale)`. Values: AWS `root: https://docs.aws.amazon.com/`, `mode: domain`; Azure `root: https://learn.microsoft.com/en-us/azure/`, `mode: root_path` (so `/en-us/entra/…` and `/en-us/training/…` TOC links are dropped); GCP `root: https://docs.cloud.google.com/`, `mode: domain`. `GroundingTools.create_all` and `csa docs map` pass `scopes={cfg.site: cfg.scope()}` for all three clouds.
  - `SourceMap.docs_map: DocsMapConfig | None = None`.
  - The validator requires that `site`, `root`'s host and every seed root's host are in `official_hosts()`, that every seed area is a key of `areas`, and that every key of `areas` has at least one seed.
- Seed names and aliases. Every seed has a `name` (the product's official name) and, where people use other words, `aliases`. Required aliases include: `AWSEC2` → `ec2 compute instance vm`; `AWSSimpleQueueService` → `sqs queue`; `AmazonElastiCache` → `elasticache redis valkey memcached cache`; `AmazonRDS/latest/UserGuide` → `rds postgres mysql relational`; `amazondynamodb` → `dynamodb nosql`; `apigateway` → `api gateway rest http websocket`; `secretsmanager` → `secrets rotation`; `awscloudtrail` → `cloudtrail audit`; `AmazonCloudWatch` → `cloudwatch metrics alarms logs`; `aks` → `kubernetes k8s cluster`; `cosmos-db` → `nosql document`; `key-vault/general` → `keys secrets certificates`; `foundry` → `ai foundry openai models agents`; `search` → `ai search vector index`; `azure-cache-for-redis` → `redis cache`; `postgresql`/`mysql` → `flexible server database`; `defender-for-cloud` → `security posture`; `sentinel` → `siem`; `role-based-access-control` → `rbac role assignment access authorization`; `reliability` → `availability zones resiliency`; `kubernetes-engine/docs` → `gke kubernetes k8s cluster`; `gemini-enterprise-agent-platform` → `vertex ai models agents`; `managed-spark/docs` → `dataproc spark hadoop`; `memorystore/docs/redis` → `redis cache`; `armor/docs` → `cloud armor waf ddos`.
- Seeds (verified 2026-12-05). The YAML stores full URLs built from the slugs below: AWS `https://docs.aws.amazon.com/{slug}/`, Azure `https://learn.microsoft.com/en-us/azure/{slug}/`, GCP `https://docs.cloud.google.com/{slug}/`.
  - **AWS** (`site: docs.aws.amazon.com`, `locale: en-us`; every root was found in `sitemap_index.xml`): `lambda/latest/dg`, `AmazonS3/latest/userguide`, `bedrock/latest/userguide`, `bedrock-agentcore/latest/devguide`, `amazondynamodb/latest/developerguide`, `AWSEC2/latest/UserGuide`, `AmazonECS/latest/developerguide`, `eks/latest/userguide`, `AmazonRDS/latest/UserGuide`, `AmazonRDS/latest/AuroraUserGuide`, `AWSSimpleQueueService/latest/SQSDeveloperGuide`, `sns/latest/dg`, `eventbridge/latest/userguide`, `step-functions/latest/dg`, `apigateway/latest/developerguide`, `AmazonCloudFront/latest/DeveloperGuide`, `cognito/latest/developerguide`, `IAM/latest/UserGuide`, `kms/latest/developerguide`, `secretsmanager/latest/userguide`, `waf/latest/developerguide`, `AmazonCloudWatch/latest/monitoring`, `vpc/latest/userguide`, `Route53/latest/DeveloperGuide`, `sagemaker/latest/dg`, `wellarchitected/latest/framework`, `general/latest/gr`, `streams/latest/dev`, `redshift/latest/mgmt`, `opensearch-service/latest/developerguide`, `AmazonElastiCache/latest/dg`, `awscloudtrail/latest/userguide`, `efs/latest/ug`, `ebs/latest/userguide`, `apprunner/latest/dg`, `msk/latest/developerguide`, `athena/latest/ug`, `glue/latest/dg`.
  - **Azure** (`site: learn.microsoft.com`, `locale: en-us`, exclude per D14; 38 `{root}toc.json` return 200, and `azure-sql/toc.json` 301s to `?view=azuresql`, D6): `azure-functions`, `app-service`, `aks`, `container-apps`, `virtual-machines`, `azure-monitor`, `cosmos-db`, `azure-sql`, `storage/blobs`, `key-vault/general`, `event-hubs`, `service-bus-messaging`, `event-grid`, `logic-apps`, `api-management`, `frontdoor`, `application-gateway`, `firewall`, `ddos-protection`, `governance/policy`, `virtual-network`, `foundry`, `search`, `well-architected`, `architecture`, `azure-resource-manager/management`, `backup`, `site-recovery`, `azure-cache-for-redis`, `postgresql`, `mysql`, `defender-for-cloud`, `sentinel`, `data-factory`, `synapse-analytics`, `private-link`, `dns`, `cost-management-billing`, `reliability`, `role-based-access-control` (added in round 3 for the auth areas; not yet checked live, so `test_live_every_seed_loads_a_real_tree` is its check). Entra ID pages (`/en-us/entra/…`, which hold managed identities and Conditional Access) are outside the Azure map scope: `is_real` answers them with one HEAD, and the Azure auth golden questions use in-scope pages (RBAC, Key Vault). The bare `storage`, `key-vault`, `service-bus`, `governance`, `azure-resource-manager`, `ai-services` and `ai-foundry` folders have no `toc.json` (404); a GET on the `ai-foundry/` folder page redirects to `foundry/`, while a HEAD returns 200 without redirecting (Task 7 `is_real`).
  - **GCP** (`site: docs.cloud.google.com`, exclude per D14; every root returned 200 with a book-nav; tree sizes per D6 are checked by `test_live_every_seed_loads_a_real_tree`, Task 13): `run/docs`, `gemini-enterprise-agent-platform` (`vertex-ai/docs` now 301s here), `bigquery/docs`, `spanner/docs`, `kubernetes-engine/docs`, `pubsub/docs`, `firestore/native/docs`, `bigtable/docs`, `sql/docs/postgres`, `sql/docs/mysql` (D6: `sql/docs` has no Guides tab), `alloydb/docs`, `memorystore/docs/redis`, `dataflow/docs`, `managed-spark/docs` (formerly `dataproc`), `storage/docs`, `iam/docs`, `secret-manager/docs`, `kms/docs`, `armor/docs`, `cdn/docs`, `load-balancing/docs`, `vpc/docs`, `api-gateway/docs`, `apigee/docs`, `functions/docs`, `compute/docs`, `monitoring/docs`, `logging/docs`, `architecture/framework`, `resource-manager/docs`, `billing/docs`, `workflows/docs`, `eventarc/docs`, `composer/docs`, `datastream/docs`, `looker/docs`.
- Seed areas. The three clouds share the same 62 `areas` keys. Each row tags its seeds (AWS / Azure / GCP); every key not named in a row is tagged on the cloud's framework seed (`wellarchitected/latest/framework` / `well-architected` / `architecture/framework`), which is also tagged with every `availability_slo`, `disaster_recovery` and `multizone_failover` area:

  | Areas | AWS | Azure | GCP |
  |---|---|---|---|
  | `compute_model`, `scale_capacity`, `latency` | lambda, ECS, EKS, EC2, apprunner | azure-functions, app-service, aks, container-apps, virtual-machines | run, kubernetes-engine, functions, compute |
  | `models`, `agent_framework`, `tool_mcp_layer`, `skill_registry`, `prompt_model_versioning`, `ai_evaluation`, `guardrails` | bedrock, bedrock-agentcore, sagemaker | foundry, search | gemini-enterprise-agent-platform |
  | `operational_db`, `data_consistency` | dynamodb, RDS, Aurora | cosmos-db, azure-sql, postgresql, mysql | spanner, firestore, sql/postgres, sql/mysql, alloydb, bigtable |
  | `analytical_db`, `etl_elt`, `data_catalog_lineage` | redshift, athena, glue, streams, msk | synapse-analytics, data-factory | bigquery, dataflow, managed-spark, datastream, looker |
  | `vector_db` | opensearch-service | search, cosmos-db | alloydb, gemini-enterprise-agent-platform |
  | `caching` | ElastiCache | azure-cache-for-redis | memorystore |
  | `storage`, `backup_retention` | S3, efs, ebs | storage/blobs, backup | storage |
  | `messaging_eventing`, `backpressure_queueing`, `idempotency_dedup` | SQS, sns, eventbridge, msk | service-bus-messaging, event-hubs, event-grid | pubsub, eventarc |
  | `workflow_orchestration`, `timeouts_retries` | step-functions | logic-apps | workflows, composer |
  | `api_gateway`, `rate_limiting`, `api_integration` | apigateway | api-management | api-gateway, apigee |
  | `cdn`, `waf_ddos` | CloudFront, waf | frontdoor, application-gateway, firewall, ddos-protection | cdn, armor, load-balancing |
  | `networking`, `regions_residency` | vpc, Route53, general | virtual-network, private-link, dns | vpc, load-balancing |
  | `authentication`, `authorization`, `access_control` | IAM, cognito | role-based-access-control, key-vault/general | iam |
  | `secrets`, `encryption`, `dlp` | secretsmanager, kms | key-vault/general | secret-manager, kms |
  | `monitoring`, `observability`, `alerting`, `audit_logging` | CloudWatch, cloudtrail | azure-monitor, sentinel | monitoring, logging |
  | `resource_hierarchy`, `org_policies`, `environments`, `compliance_mapping` | IAM, general | governance/policy, azure-resource-manager/management, defender-for-cloud | resource-manager, iam |
  | `cost`, `tagging_cost_governance`, `quotas_limits` | general | cost-management-billing, azure-resource-manager/management | billing, resource-manager |
  | `disaster_recovery`, `multizone_failover` | (framework) | site-recovery, reliability | (framework) |

- `GroundingTools.__init__(…, docs_map: sitemapper.docsmap.DocsMap | None = None)` and a read-only `docs_map` property; `create_all` builds it (see Lifecycle below).
- `browse_docs(query: str = "", guide: str | None = None, node: str | None = None, offset: int = 0) -> str`:
  - the site is `source_maps[self.cloud].docs_map.site`; with no `docs_map` block it returns UNVERIFIED;
  - it calls `DocsMap.browse(..., limit=15, offset=offset)`, so the 15-hit cap holds in total across groups and in tree mode;
  - on success it returns compact JSON `{"guides":[{"t": title, "base": root, "hits": [[title, path, url, lastmod?], …]}], "more": n}`, with `"more"` present only when `n > 0`, where `path` is the ancestors joined with `" › "`, `url` is relative to `base` when it is under `base` and absolute otherwise (Learn TOCs link across folders), lastmod is ISO-date and omitted when null, titles are cut at 80 characters and paths at 60;
  - hits are dropped from the end while `sitemapper.models.approx_tokens(text) >= 600`. In tree mode each dropped hit adds 1 to `more`, so `offset + len(hits)` is always the next page's offset. In search mode there is no `more` and `offset` is ignored; when hits were dropped the JSON carries `"hint": "narrow the query"`;
  - otherwise it returns `status_json("UNVERIFIED", "<reason>; retry shortly or use search_<cloud>_docs")`.
  - The tool description carries the hint: "Find the exact official page by guide, title and section; tree mode walks a guide one level at a time (pass offset to page through `more`); search results do not page, so narrow the query instead. Fetch only the page you pick."
- Lifecycle: `GroundingTools.create_all` already creates the one shared `httpx.AsyncClient`, so it also opens the `MapStore` (`settings.paths.docs_map`) and one `DocsMap` on that client (`MapConfig` from `settings.grounding.docs_map`, `scopes` from the three `DocsMapConfig.scope()`, seeds from the YAML) and passes the same DocsMap to all three tool boxes. `GroundingTools.aclose()` calls `docs_map.aclose()` and `docs_map.store.close()` (`store` is a public DocsMap attribute; both are idempotent) before closing the client. `cloud_design_node` calls `docs_map.start_prewarm(...)`, never a bare `asyncio.create_task`. `csa docs map` closes its DocsMap, store and client in a `finally`.
  - It is deliberately in neither `EVIDENCE_TOOLS` nor `TOOL_KINDS`.
- `docs_guide_changed_at(url) -> datetime | None`: delegates to `DocsMap.guide_changed_at`.
- Tool policy rule: every role that has any `search_*_docs` tool also gets `browse_docs`. `framing` does not.
- `csa docs map --cloud aws|azure|gcp [--guide URL]... [--all] [--crawl] [--render]`:
  - by default it builds L0 and L1 for the seeds (`ensure_guide(..., wait=True)`);
  - `--all` is Task 10's whole-site build with an estimate;
  - it needs the usual env; `sitemapper map` needs none.

- [ ] **Step 1: Write the failing tests.**
  - `test_browse_docs_caps_15_hits_and_600_tokens`, parametrised over three cases; in each the output parses, has ≤ 15 hits in total, and `ceil(len(out)/3) < 600`:
    - long: 40 matching nodes in one guide with 150-character titles and 4-deep breadcrumbs (the token rule binds);
    - two guides: the top guide has 3 short-titled matches and the second 20 (the hit cap binds across groups: exactly 15);
    - tree: a node with 40 short-titled children: 15 hits and `"more": 25`; `offset=15` returns the next 15 with `"more": 10`;
    - search trim: the long case has no `"more"` key, carries `"hint": "narrow the query"`, and the same call with `offset=5` returns the same hits.
  - `test_browse_docs_token_trim_reports_more`: a tree node with 40 children whose titles are 80 characters and paths 60: fewer than 15 hits come back, `"more"` equals 40 minus the hits returned, and calling again with `offset=len(hits)` returns the next child in `ord` order.
  - `test_browse_docs_url_relative_under_base_absolute_across_folders`: a hit under `base` is relative; a cross-folder Learn hit (`functions` → `azure-monitor`) is absolute.
  - `test_browse_docs_without_a_map_is_unverified`: `docs_map=None` gives `{"status":"UNVERIFIED",…}`.
  - `test_browse_docs_tree_mode`.
  - `test_docs_map_seeds_validate`: all three YAMLs load; `crawl` and `render` are False; the seed hosts are official; each cloud has ≥ 30 seeds; every seed has a non-empty `name`; every `areas` key has ≥ 1 seed; `scope()` gives the root and mode listed above.
  - `test_docs_map_validator_rejects_off_host_unknown_area_and_unseeded_area`: three invalid copies of the AWS block (a seed on `example.com`, a seed area not in `areas`, an `areas` key with no seed) each raise `ValidationError` naming the problem.
  - `test_d14_excludes_match_real_urls_and_spare_seeds`: the Azure and GCP `exclude` patterns match `https://learn.microsoft.com/en-us/azure/templates/microsoft.compute/virtualmachines`, `https://learn.microsoft.com/en-us/azure/azure-monitor/reference/supported-metrics/metrics-index`, `https://docs.cloud.google.com/java/docs/reference/google-cloud-storage/latest/overview` and `https://docs.cloud.google.com/sdk/gcloud/reference/run/deploy`, and match no seed root of that cloud.
  - `test_seed_queries_route_to_seed`: on a store holding only the AWS, Azure and GCP seed guide rows, `route` sends `"rotate secrets manager secret"` to `secretsmanager/latest/userguide/`, `"sqs dead letter queue"` to `AWSSimpleQueueService/…`, `"aks node pool autoscaling"` to `aks/` and `"gke autopilot"` to `kubernetes-engine/docs/`.
  - `test_every_role_with_docs_search_has_browse_docs_and_framing_does_not`.
  - `test_browse_docs_is_not_evidence_or_cached`: `"browse_docs" not in EVIDENCE_TOOLS | set(TOOL_KINDS)`.
  - `test_docs_map_cli_builds_seeds_only`: MockTransport via `_docs_client` and a fake-clock fetcher via `_docs_fetcher`; for AWS the requests are the directory plus one TOC per seed; for GCP, the directory plus ≤ 2 per seed (1 for a full-nav root such as `gemini-enterprise-agent-platform`, D6).
  - `test_tests_never_read_the_real_map`: `s.paths.docs_map` is under `tmp_path`.
  - `test_grounding_tools_aclose_closes_docs_map`: after `GroundingTools.aclose()`, the DocsMap has no pending task and its store is closed.
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement. `production_context` passes the tool boxes' shared DocsMap to `build_context(..., docs_map=...)`; `build_context` itself never opens files.
- [ ] **Step 4:** Tests and gate PASS.
- [ ] **Step 5:** Commit `feat(grounding): browse_docs over lazy official docs maps`.

### Task 12: Map-assisted checks

**Files:**
- Modify:
  - `src/csa/grounding/checks.py` (`evidence_defects(..., docs_map: DocsMap | None = None)`) and its callers `src/csa/stages/grounded.py:105`, `src/csa/review/critics.py:112` and `src/csa/cloud/design_agent.py:170` (pass `ctx.docs_map`);
  - `src/csa/grounding/freshness.py` (`is_stale(..., *, guide_changed_at: Callable[[str], datetime | None] | None = None)`; `revalidate` passes `tools.docs_guide_changed_at`);
  - `src/csa/cli.py` (`csa sources check --use-map`).
- Test: `tests/grounding/test_map_checks.py`

**Interfaces:**
- Unledgered citation: the existing defect text is unchanged, with `"; closest official page: <url>"` appended from `DocsMap.nearest(cited_url, site=...)`. Store only, no fetch: if no guide is loaded, there is no hint. There is no new defect type.
- Freshness: `is_stale` also returns True when `guide_changed_at(url)` is set and later than `evidence.retrieved_at`. Because a first load leaves `toc_changed_at` NULL (D8), only a real TOC change triggers it. That only triggers the existing re-fetch and `judge_claim`, which stay the authority. The age rule is unchanged. Without a map the behaviour is exactly as today.
- `csa sources check --use-map`: each target goes through `is_real`. `mapped` and `head_ok` count as ok; `missing` and `unknown` fall through to `check_links`. The summary reads `"x/y links ok (n from map)"`. Without the flag the output is unchanged.

- [ ] **Step 1: Write the failing tests.**
  - `test_unledgered_citation_gets_nearest_map_hint`, and with an empty store no hint and 0 requests.
  - `test_ledgered_citation_never_flagged_by_map`: a cited URL missing from the map, but in the ledger, adds no defect.
  - `test_bulk_lastmod_rewrite_does_not_mark_stale`: an L2 merge rewrites every lastmod to today while the TOC hash is unchanged, and `is_stale(...)` is False for evidence retrieved yesterday.
  - `test_first_guide_load_does_not_mark_evidence_stale`: evidence retrieved yesterday, the guide first loaded today: `is_stale` is False.
  - `test_changed_guide_toc_marks_evidence_stale`: a second load with one node added today: `is_stale` is True for evidence retrieved yesterday.
  - `test_is_stale_positional_call_unchanged`: `is_stale(e, s, clock)` works.
  - `test_sources_check_use_map_counts_map_hits`, and `test_sources_check_default_is_live` (the existing `check_links` monkeypatch still sees every target).
- [ ] **Step 2:** Run the tests: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Tests and gate PASS.
- [ ] **Step 5:** Commit `feat(grounding): docs-map hints, guide-hash freshness, map-first link check`.

### Task 13: Golden sets, live eval and docs

**Files:**
- Create: `tests/sitemapper/golden/{aws,azure,gcp}.yaml` (30 entries each: `question`, `expected_url`, `area`), `tests/sitemapper/test_golden.py`, `tests/sitemapper/test_live.py`
- Modify: `README.md` ("Site mapper" section: standalone use, `csa docs map`, the three layers, the opt-in `crawl`/`render` settings with the `csa[render]` extra, the cache file and its cap, the Azure directory limit from D5)

**Golden set rules:**
- Write the questions from the cloud's coverage areas before running any search. Each area of that cloud gets at least 1 question.
- At most 10 of the 30 questions may reuse the expected page's title words verbatim.
- `expected_url` is the official page a human confirmed answers the question.
- After the first live run, questions are never edited to raise the score. A wrong `expected_url` may be fixed, with the reason in the commit body.

- [ ] **Step 1: Write the offline test** `test_golden_files_are_well_formed`: exactly 30 entries per cloud, unique URLs, every host official for that cloud, every `area` a key of the cloud's `areas`.
- [ ] **Step 2: Write the live tests** (`pytestmark = pytest.mark.live`):
  - `test_live_golden_recall_at_5`: per cloud, a cold store; for each question, `browse(question)`; if it is `"unverified"`, await the loads that `browse` itself started (the tasks in `DocsMap._loads`, so an unrouted question uses the same 2-seed fallback as production, never the question's `area` label) and browse again. The top-5 `canonical_key`s contain the expected key for at least 27 of 30. It reports misses, request counts and budget overruns separately (overruns are not misses).
  - `test_live_golden_pages_are_real`: `is_real(expected_url)` is in {`mapped`, `head_ok`} for all 90.
  - `test_live_cold_cloud_costs`: per cloud, the first browse makes ≤ 1 directory and ≤ 2 guide requests (`fetcher.requests`, robots excluded); a second guide it needs is loaded in the background and not counted against that browse (D10).
  - `test_live_every_seed_loads_a_real_tree`: for every seed of the three clouds, `ensure_guide(root, wait=True)` is `"ready"` and the guide has ≥ 20 url nodes; the report lists each seed's node count and request count (≤ 2, from `fetcher.requests`), so a GCP seed whose Guides tab moved fails here rather than in recall.
  - `test_live_aws_lambda_guide`: `welcome.html` is titled "What is AWS Lambda?".
- [ ] **Step 3:** Run `CSA_LIVE=1 uv run pytest tests/sitemapper/test_live.py -v`: PASS. Record recall per cloud, overruns and the runtimes in the commit body.
- [ ] **Step 4:** Run the full gate offline: PASS, with the live tests skipped.
- [ ] **Step 5:** Commit `test(sitemapper): golden recall eval, live smoke tests and docs`.

**Order:** 1 → 2 → 3 → (4 ∥ 5, each in its own worktree) → 6 → 7 → 8 → 9 → 10 → 11 → 12 → 13. Task 4 imports only `models.py` and `urls.py` (its tests use literal tokens and ready-made `Node`s); Task 6 uses `list_children` (3); Task 7 uses 3, 4 and 6; Task 11's `--all` uses Task 10's `build`.

## Review findings not applied

- **One SQLite file per cloud:** not applied. Lazy layers make "empty" a per-guide state (`complete=0`), run-time writes are small, and one file keeps the 100 MB LRU cap simple. The test-isolation part (the `s` fixture points at `tmp_path`) is applied.
- **Map-membership defect, `covers()` and the `map_roots` table:** superseded by D11. The ledger already proves that a citation exists.
- **Lastmod-based staleness, including gating on the map's build time:** superseded by D8 (per-guide parsed-TOC hash, with no change recorded on first load).
- **A per-run cap on map-triggered evidence re-fetches:** not applied. With first loads and noise no longer counting as changes, only real TOC changes trigger re-fetches, and `judge_claim` already bounds the work per evidence item.
- **Per-site locale regexes (AWS underscore only, Learn hyphen only, GCP allowlist):** not applied. One regex that requires a 2-letter language subtag rejects every product slug found live (`app-mesh`, `emr-on-eks`, `iot-mi`, `sdk-for-*`, `web-risk`, `app-hub`) and still accepts every real AWS and Learn locale; the negative test pins it.
- **A second Azure L0 source (Learn sitemap child names):** not applied. Learn children are docset-wide (`azure_en-us_N`), so they name no guides; the gap is covered by seeds and documented in D5 and the README.
- **Seed-by-seed area lists:** replaced by the area table in Task 11 plus the validator rule that every area has a seed.
- **GCP per-service sitemap builds (`only_children`, the 80-child pass), the Learn 8-child download for CTSR, and AWS exclude-list tuning:** superseded by D5–D7 and D14. CTSR never reads those sitemaps, and since round 3 neither does `--all` (D1). Child selection stays in Task 3 for the generic directory.
- **`--service` forcing `root_path`:** superseded by explicit guide roots (`--guide`).
- **A read-only store mode and WAL-on-a-read-only-volume handling:** obsolete. Runs write lazily now.
- **Map age hint (`docs_map_max_age_days`) and `--refresh-toc`:** superseded by the per-guide TTL recheck on use.
- **Free-disk preflight (3× the estimated DB size):** superseded by the 100 MB cache cap.
- **Interactive confirmation above 500 requests:** not applied. The brief asks only that `--all` print an estimate, and the CLI stays non-interactive.
- **401/403 on robots.txt means disallow:** not applied. RFC 9309 §2.3.1.3 treats 4xx as "unavailable" (allow all); only 429 joins 5xx as "unreachable" (Task 2).
- **Routing by `areas` as a separate empty-route fallback:** not applied as a separate step. Area words are folded into each seed's `guides_fts` tokens (Task 6 `guide_tokens`), and an empty route searches every loaded guide of the site (Task 7), which covers the same case with one rule.
- **Round 3, collapsing `?hl=` variants before `max_pages` counts in `discover`:** superseded. `discover`, its `children` table, `known_children` and `put_child_with_rows` are removed: `--all` now loads per guide (L1 for every guide, L2 only where a per-guide sitemap exists), so GCP's docset-wide children are never read and the duplicate-heavy count cannot arise. The crawler counts distinct `canonical_key`s, which already drop `hl`. This also resolves the "which guide do mixed-product child rows belong to" finding without a per-entry `guide_for` assignment.
- **Round 3, a second Azure scope root `/en-us/entra/` for the auth areas:** not applied. `Scope` has one root, and a second root is new machinery for three areas. The auth areas are re-tagged to the in-scope `role-based-access-control` and `key-vault/general` seeds; Entra pages are documented as out of map scope and answered by one HEAD.
- **Round 3, `Fetcher.head` falling back to GET when HEAD returns 200 at the same URL:** not applied. A renamed Learn folder still serves a page (GET redirects), so `head_ok` is not a false positive for "is this URL real"; the note in Task 11 is reworded instead.
- **Round 3, dropping the GCP language-SDK `…/docs` roots from the directory:** not applied. They stay routable; one that parses to 0 nodes becomes `toc_kind="none"` (D6) and is not fetched again.
