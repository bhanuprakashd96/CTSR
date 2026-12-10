# CSA: cloud solution architect agents

A LangGraph + LangChain v1 + Deep Agents multi-agent chatbot that turns business requirements into
defended, evidence-grounded cloud designs on **GCP, AWS or Azure**. This is a local,
single-user POC: security (auth, multi-org isolation, SSRF guards, PII masking, prompt-injection
defence) is deferred, so do not expose it to a network.

Design: `docs/superpowers/specs/2026-12-04-cloud-solution-architect-agents-design.md`.
Plan: `docs/superpowers/plans/2026-12-04-csa-stage1-gcp.md`.

## Setup

Prerequisites: Python 3.11, [uv](https://docs.astral.sh/uv/), and optionally Postgres with
pgvector and Graphviz.

```bash
uv sync                      # installs the pinned dependencies (use --locked in CI)
cp .env.example .env         # secrets and the required model ids; see below
```

1. **Environment (`.env`).** Secrets come only from the environment: `GOOGLE_API_KEY`,
   `GOOGLE_CLOUD_PROJECT`, `GOOGLE_APPLICATION_CREDENTIALS`, `ANTHROPIC_API_KEY`,
   `CSA_WEB_SEARCH_API_KEY`, `CSA_POSTGRES_URI`, and optionally `LANGFUSE_PUBLIC_KEY`,
   `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`. The model ids ship empty and are required at startup:
   set `CSA__MODELS__REASONING`, `CSA__MODELS__FAST`, `CSA__MODELS__EMBEDDING_MODEL` and
   `CSA__MODELS__EMBEDDING_DIMS` (or the matching keys under `models:` in `config/csa.yaml`).
   **Claude Code instead of an API key**: set `CSA__MODELS__REASONING=claude-code` (Sonnet 5.5)
   and e.g. `CSA__MODELS__FAST=claude-code:claude-haiku-5-5`. Each model turn runs the signed-in
   `claude` CLI (`claude -p`) with its own tools, settings, hooks and MCP servers switched off.
   **AWS designs** read live prices and the Bedrock model catalog through boto3's default
   credential chain: set `AWS_PROFILE` (or `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`) and
   optionally `AWS_REGION` or `AWS_DEFAULT_REGION` (the Bedrock region; `AWS_REGION` wins, default `us-east-1`). The identity needs
   `pricing:GetProducts`, `pricing:DescribeServices` and `bedrock:ListFoundationModels`. Without
   credentials those lookups report `UNVERIFIED` and the run still completes. GCP needs no AWS
   setup. **Azure designs need no keys**: docs come from the Microsoft Learn MCP server and prices
   from the public Azure Retail Prices API.
   **Cloud selection.** One cloud is designed per run: the one the requirement names; if it names
   several, the first one named (with a note); if it names none, GCP (with a note). This holds for
   GCP, AWS and Azure alike.
2. **Postgres + pgvector (optional).** With `CSA_POSTGRES_URI` set, threads (checkpoints) and the
   semantic store persist in Postgres; without it both are in memory and vanish on restart.
   Locally:
   ```bash
   docker run -d --name csa-pg -p 5432:5432 -e POSTGRES_USER=csa -e POSTGRES_PASSWORD=csa \
     -e POSTGRES_DB=csa pgvector/pgvector:pg17
   export CSA_POSTGRES_URI=postgresql://csa:csa@localhost:5432/csa
   ```
   Tables are created on first use.
3. **Graphviz.** Install it (`brew install graphviz`) so `dot` is on `PATH`; without it the
   package is still produced but diagram PNG/SVG files are skipped, with a note in the package.
4. **Dev server and dedicated chat UI.** Generate `langgraph.json` (it carries the store's embedding model
   and dimensions from config), start the LangGraph dev server, and launch the dedicated Architect Studio UI:
   ```bash
   uv run csa config emit-langgraph
   uv run langgraph dev --allow-blocking
   uv run csa ui              # http://127.0.0.1:3000
   ```
   Open `http://127.0.0.1:3000` (or [Agent Chat UI](https://github.com/langchain-ai/agent-chat-ui) pointed at `:2024`). Chat there: the first message is the requirement, human pauses appear as interactive forms, and generated `arc42` deliverables/diagrams preview inline in the right workbench.

## Configuration

Every non-secret tunable lives in `config/` and is read only through `Settings`:

| File | Holds |
|------|-------|
| `config/csa.yaml` | models, review limits, grounding, resilience, cache, roles, hooks, skills, standards, retention, refinement, planning, program, export, paths |
| `config/thresholds.yaml` | numeric thresholds used by checks |
| `config/tool_policy.yaml` | the tools each agent role may use (override per role under `hooks.tool_policy`) |
| `config/vendors.yaml` | domains trusted for third-party and OSS facts |
| `config/sources/{gcp,aws,azure}.yaml` | official source maps per cloud |

Override any key from the environment as `CSA__<SECTION>__<KEY>[__<SUBKEY>]`; the value is parsed
as YAML, e.g. `CSA__REVIEW__MAX_DEBATE_ROUNDS=2` or
`CSA__RESILIENCE__RUN_SPEND_LIMIT_USD=25`.

Key sections of `config/csa.yaml`:

- `models`: `reasoning` and `fast` model ids, per-role `overrides`, `fallbacks` (one is tried per
  failed request), `embedding_model`, `embedding_dims`.
- `review`: `max_debate_rounds` (3), `max_clarification_rounds`, `max_external_rounds`,
  `external_review_default`, `review_gates_default`.
- `grounding`: official-first research, `max_evidence_age_days` per evidence kind, retry and
  backoff, web-search provider, community-source limits.
- `resilience`: model and tool timeouts, `run_model_call_ceiling` (runaway guard) and
  `run_spend_limit_usd`.
- `org_id`: the organisation every store namespace starts with (default `default`).

### Organisation profile

The profile holds the organisation's guardrails. It is a YAML or JSON file; load it with
`uv run csa profile set --org profile.yaml`. All fields are optional:

```yaml
identity_provider: Okta
approved_regions: [europe-west1, europe-west4]
compliance: [gdpr, soc2]            # switches on the matching standards packs
preferred_services: [Cloud Run, BigQuery]
banned_services: [App Engine]
banned_licenses: [AGPL-3.0]
sops:                               # inline text, or a path (relative to this file) to a document
  - sops/change-management.md
budget_monthly_usd: 40000
budget_one_time_usd: 150000
discounts: {compute: 0.2}
team_skills: [python, terraform]
rto_rpo_standards: {tier1: "RTO 1h / RPO 5m"}
tagging_rules: ["every resource carries cost-center and owner labels"]
external_stakeholder_title: Client stakeholder
```

## Extending

### Skills

Skills follow the Agent Skills format: `skills/<name>/SKILL.md` with front-matter `name` (must equal
the directory name) and `description`, optional `references/` and `templates/`. Roles get skills
through `skills.assignments` in `config/csa.yaml` (`{role: [skill names]}`). To add an enterprise
skill, create `skills/enterprise/<name>/SKILL.md` and assign it to a role; an enterprise skill with
the same name as a shipped one wins. A bad assignment fails at startup.

### Standards packs

Packs are curated control sets in `standards/<id>.yaml`; applicable controls are injected into the
specialists before design, and the owning stakeholders assess conformance. Enable compliance packs
in `standards.enabled`, or via the profile's `compliance` list. Add enterprise packs under
`standards/enterprise/`.

Eight **seed packs** ship in the repo (`pack_build: seed`): `google-well-architected`,
`twelve-factor`, `owasp-top10`, `nist-csf-2`, `gdpr`, `hipaa`, `pci-dss`, `soc2`. They are
hand-curated summaries with source URLs. The **live build from the official documents is
deferred**: it needs `GOOGLE_API_KEY` and network access.

```bash
CSA_LIVE=1 uv run python standards/build_packs.py build   [--pack ID ...]   # first build
CSA_LIVE=1 uv run python standards/build_packs.py refresh [--pack ID ...]   # re-download, rebuild on change
```

`standards/sources.yaml` lists each pack's official URLs and host allow-list. `refresh` prints the
control ids that changed and records them, so `csa versions` flags the designs that cite them.

### Source maps

`config/sources/<cloud>.yaml` tells the specialists where to look first. It has `roots` (the
official hosts), `entry_points` (each must be on a root), `link_samples` (values for placeholder
links) and `areas`: for each of the 62 coverage areas, a list of entries with `name`,
`url_pattern`, `holds`, `tool` (`docs_mcp`, `fetch`, `pricing_api`, `model_catalog`, `oss`),
`when`, `queries`, `evidence_kind` and `max_age_days`. Shared entries are defined once under
`x-entries` and referenced with YAML anchors. Placeholders: `{product}`, `{model_slug}`,
`{topic}`, `{package}`, `{owner_repo}`.

To add an official page for an area: add an entry under that area in the cloud's file, reuse an
anchor where one fits, then link-check:

```bash
uv run csa sources check [--cloud gcp|aws|azure]    # non-zero exit if any link is broken
```

Research order for every fact is the official source, then `config/vendors.yaml` domains for
third-party picks, then community sources; a decision-critical fact backed only by community
evidence is marked `community_unverified`, and the official source wins on a conflict.

## Site mapper

`src/sitemapper/` is a standalone package that maps a documentation site: URLs with titles,
hierarchy, breadcrumbs and last-modified dates. It never imports `csa` and uses no LLM. CTSR uses
it for the `browse_docs` tool, which finds the exact official AWS, Azure or GCP page for an agent
without fetching whole sites.

```bash
uv run sitemapper map https://docs.example.com/ --db map.sqlite    # directory, then each --guide
uv run sitemapper map https://docs.example.com/ --db map.sqlite --all   # every guide, prints an estimate first
uv run sitemapper search "retry policy" --db map.sqlite
uv run sitemapper tree --guide https://docs.example.com/guide/ --db map.sqlite
uv run sitemapper export --format md --out map.md --db map.sqlite
uv run csa docs map --cloud gcp [--guide URL]...                  # CTSR seeds, cached in .csa/docs_map.sqlite
```

A map has three lazy layers, each fetched only when first needed and cached in one SQLite file
with FTS5:

- **L0, guide directory**: one request per site, listing every guide root with its name tokens.
- **L1, guide TOC tree**: one or two requests per guide, on first touch.
- **L2, guide page list**: the guide's own sitemap, only when a check needs page-level data (AWS only;
  Learn and GCP have none, so their L2 is their L1).

Search first routes to a guide by name, then runs full-text search over that guide's titles and
breadcrumbs. A load that overruns `load_budget_s` (10 s) returns `UNVERIFIED` and finishes in the
background, so a run never blocks on the map.

Crawling and JavaScript rendering are for sites without a usable sitemap or TOC. Both are opt-in and
default to `false` (`--crawl`, `--render`, or `crawl`/`render` in a source map's `docs_map` block).
Rendering needs the optional extra: `uv sync --extra render && playwright install chromium`.

The cache is `paths.docs_map` (default `.csa/docs_map.sqlite`, git-ignored) with a 100 MB cap
(`grounding.docs_map.cache_max_mb`). Guide trees are evicted least recently used first; the
directory is kept and an evicted guide reloads on its next touch. Requests honour robots.txt and
`Crawl-delay` (AWS asks for 5 s, so its map fills slowly).

Known limit: the Azure directory comes from Learn's breadcrumb tree, which omits some products (for
example `aks`, `cosmos-db` and `foundry`, which are seeded). A product that is neither seeded nor in that tree has no guide row, so it is
not routable and a link check on it falls back to one HEAD request.

Retrieval quality is measured against hand-checked golden sets in `tests/sitemapper/golden/`: 30
questions per cloud, each with the official page that answers it. The questions were written before
any search was run and are not edited to raise the score. The live eval needs network access and is
slow (minutes per cloud, mostly the polite delay):

```bash
CSA_LIVE=1 uv run pytest tests/sitemapper/test_live.py -v -s
```

Known limit: the golden questions name no product and paraphrase the page, and search is full-text
over titles and breadcrumbs with no model. Even when the right guide is known, the expected page is
in the top 5 for only about 8 of 30 questions, so the 90% recall target is not met and
`test_live_golden_recall_at_5` is marked `xfail`. Queries that name the product or reuse the page's
words (what the agents send) rank far better. Closing the gap needs semantic ranking, which
the design excludes.

## Review

Each design is argued by agents, then reviewed by a board of stakeholder agents. Debate is bounded
by `review.max_debate_rounds`; an arbiter rules on agent objections. Objections raised by the human
or imported from real stakeholders' documents can be rebutted but never overruled, and
profile/enterprise `must` objections are never overruled.

**External-stakeholder review** (on by default, `review.external_review_default`; set
`external_review` false per thread to skip it) pauses for a real reviewer with the title from the
profile. The package can only be `final` once that stakeholder signs.

### Pause types

Every human pause is its own graph node and re-validates its resume value: an invalid answer
re-interrupts with the validation error.

| Pause (`type`) | Raised when | Resume with |
|----------------|-------------|-------------|
| `missing_facts` | the brief lacks critical facts | free text answer (or `{"answer": "..."}`) |
| `decomposition_proposal` | the requirement splits into several projects | `{"decision": "approve"}`, `{"decision": "edit", "projects": [...]}` or `{"decision": "reject"}` |
| `requirement_placement` | a new requirement relates to existing ones | `{"decision": "accept"}`, `{"decision": "edit", "placement": "new_project" \| "existing_project" \| "program_member", "target_project_id": ..., "target_program_id": ...}` or `{"decision": "reject"}` |
| `compliance_conflict` | the requirement conflicts with an org rule | `{"decision": "change_requirement", "requirement": "..."}`, `{"decision": "approved_exception", "rules": [...], "approver": "...", "reason": "..."}` or `{"decision": "stop"}` |
| `budget_infeasible` | even the cheapest option exceeds the budget | `{"action": "accept_overrun"}`, `{"action": "new_budget", "monthly_usd": N}` or `{"action": "reduce_scope", "text": "..."}` |
| `review_gate` | a stage listed in the thread's `review_gates` finishes | `"continue"` |
| `external_stakeholder_review` | the board is done and external review is on | `{"decision": "approve"}`, `{"decision": "object", "items": [{"record_id" \| "target", "text"}]}`, or on a rebuttal `accept_rebuttal`, `reject_rebuttal`, `dismiss` with `"ids": [...]` |

## Lifecycle

- **Refinement** is unlimited. Each message about an existing design is classified as `question`,
  `component_challenge`, `component_override`, `constraint_change`, `requirement_change`,
  `continue_after_buy` or `start_next_project`. A question or a first challenge is answered from the
  records; any other kind computes its earliest affected stage and re-runs from there in canonical
  order (`framing`, `ideation`, `feasibility`, `cloud_design`, `cost_review`, `review_board`,
  `external_review`, `planning`, `composer`), limiting design to the affected areas. Diagrams, FMEA
  and the threat model are always regenerated after a design re-run. Stale evidence is re-validated
  on reopen.
- **Imports.** Attach documents in the chat, or from the CLI:
  `uv run csa import --project P [--org O] [--scope org|project] FILES...`. Allowed types:
  md, txt, pdf, docx, pptx (up to `documents.max_file_mb`). Each is chunked, indexed and mined for
  insights (requirements, objections raised by named stakeholders) with verbatim quotes.
- **Retention and purge.** Imported documents expire after `retention.imported_docs_days`.
  `uv run csa purge --expired` deletes expired chunks and their index entries;
  `uv run csa purge --doc ID` removes one document.
- **Versions and sign-off.** Every completed run saves a numbered, immutable version (status
  `draft`, `final` or `incomplete`) with its package and manifest. `uv run csa versions --project P`
  lists them and any controls changed in a standards pack since. A design is `final` only with
  the external stakeholder's signature and no open human objection or uncovered blocking risk.
- **Requirements.** A requirement registry (live, superseded or withdrawn) tracks every
  requirement across projects and is trace-linked to decisions. It is driven from the chat: new
  requirements are classified against existing ones (independent, extends, depends on, overlaps,
  duplicates, conflicts), and a conflicting one supersedes or withdraws the old one after the
  `requirement_placement` pause. There is no separate requirements CLI.
- **Programs.** Related projects are grouped in a program with shared decisions (areas in
  `program.shared_areas`) and interfaces:
  ```bash
  uv run csa program create --goal "..." [--id ID]
  uv run csa program add-project --program ID --title T [--scope S] [--project-id P] [--depends-on P2]
  uv run csa program show --program ID
  uv run csa program remove-project --program ID --project P    # flags impacted consumers
  ```
- **Forking.** Try a "what if" without touching the original thread: copy the state at a checkpoint
  onto a new thread, optionally changing values (each parsed as YAML):
  ```bash
  uv run csa fork --thread T --checkpoint C --set external_review=false --set "review_gates=[cost_review]"
  ```
  It prints the new thread id; continue it like any design. Find checkpoint ids in the chat UI's
  thread history.
- **Org profile.** `uv run csa profile set --org profile.yaml`.

## Quality

```bash
uv run pytest -m "not live and not integration"             # the default suite (no network)
uv run pytest -m integration                                # needs CSA_POSTGRES_URI (Postgres + pgvector)
uv run ruff check src tests
uv run mypy --strict src
uv run pytest -m "not live and not integration" --cov=csa --cov-fail-under=80
```

- **Live suites** (real models and web) are marked `live` and run **only behind `CSA_LIVE=1`**
  (with the model keys set); otherwise they are skipped.
- **CI** (`.github/workflows/ci.yml`): ruff, `mypy --strict src` and the non-live suite with
  coverage of at least 80% overall (enforced); a separate job runs the `integration` tests
  against a pgvector service. The target for `review/`, `requirements/trace.py`,
  `graph/routing.py` and `grounding/source_map.py` is 95%, but CI does not enforce it per module.
- **Evals** (`.github/workflows/eval.yml`, manual or nightly, never on push): a golden set is built
  with `CSA_LIVE=1 uv run python -m evals.build_golden --count 15`, then scored with
  `CSA_LIVE=1 uv run python -m evals.run_eval`, which writes `evals/report.md` and
  `evals/report.json` and exits non-zero when a score drops more than the tolerance below
  `evals/baseline.json`. Add `--write-baseline` to record a new baseline. Without `CSA_LIVE=1`
  both scripts print `SKIPPED` and do nothing.

## Limits

- **One cloud per run.** A requirement that names several clouds gets the first one named, and one
  that names none gets GCP, each with a visible note at framing (three-cloud mode is Stage 3).
- **Single user, local.** `org_id` comes from config and `user_id` from
  `config["configurable"]`; there is no authentication, authorization, multi-org isolation, SSRF
  guard, PII masking or prompt-injection scanning.
- **Seed standards packs.** The eight packs are seed summaries until the live build from the
  official documents is run (needs `GOOGLE_API_KEY`). Some official hosts refuse automated
  downloads; `build` then reports the pack as failed and keeps the existing file.
- **Without Postgres** threads and the semantic store are in memory and lost on restart.
- **PDF export** happens only when `export.pdf_engine` is set; diagram images need Graphviz.
- **Evidence freshness.** Evidence older than `grounding.max_evidence_age_days` is re-validated on
  reopen or refine, and unverifiable facts are marked `UNVERIFIED` rather than dropped.
