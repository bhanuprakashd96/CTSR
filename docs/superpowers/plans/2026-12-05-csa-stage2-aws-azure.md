# CSA Stage 2 (AWS and Azure cloud agents) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A requirement that names AWS or Azure gets a defended design on that cloud. The design is built by that cloud's lead agent and its coverage-group specialists, grounded in that cloud's official docs, live pricing and model catalog. This mirrors the Stage 1 GCP design.

**Architecture:** Stage 1 hardwires GCP in about 30 places. This plan makes the cloud a value that runs through the pipeline: `DesignState.cloud`, picked once by Framing from `brief.named_clouds`. Everything per-cloud hangs off one `CloudProfile` registry plus one `CloudBackend` per cloud (docs search, price lookup, model catalog). `GroundingTools` becomes one instance per cloud that keeps the cloud-specific tool names (`search_gcp_docs`, `search_aws_docs`, ...), so every Stage 1 GCP name, test and config row stays valid. The graph keeps one design stage, renamed from `gcp_design` to `cloud_design`, that dispatches on `state["cloud"]`.

**Tech Stack:** Python 3.11, LangGraph, LangChain v1, Deep Agents, `langchain-mcp-adapters`, httpx, boto3 (new: AWS Price List Query API and Bedrock), pydantic v2, pytest, `diagrams`.

**Spec:** `docs/superpowers/specs/2026-12-04-cloud-solution-architect-agents-design.md`. Read §9 (grounding layer, per-cloud table, source roots), §10 (agent architecture) and §15/§16 (stages). Stage 1 plan: `docs/superpowers/plans/2026-12-04-csa-stage1-gcp.md`.

## Global Constraints

- Branch `feat/csa-stage2`, cut from `feat/csa-stage1` (Stage 1 is not merged to `main`). Never force push, `--force-with-lease` included.
- This build is a POC: security is out of scope (no auth, SSRF hardening, PII masking or injection-scanning work). Don't add any.
- Keys and model ids are set by the user at the very end. Every task must pass the offline suite with no keys. Live tests are gated by `CSA_LIVE=1`, like Stage 1's `tests/grounding/test_live.py`.
- No hardcoded secrets. AWS credentials come only from boto3's default chain (`AWS_PROFILE` or `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`). Azure needs no keys.
- Official sources first (spec §9): every grounding call falls back from the docs MCP to an official page fetch to an `UNVERIFIED` marker. It never guesses.
- Stage 1 GCP behaviour is unchanged: all GCP tool names, source-map entries and tests keep passing (the only rename is `gcp_design` → `cloud_design` in Task 2).
- Per-cloud facts copied verbatim from spec §9:
  - AWS docs: **AWS Knowledge MCP server** (managed, remote). Pricing: AWS Price List API. Models: Bedrock `ListFoundationModels` (ACTIVE vs LEGACY lifecycle). Framework: AWS Well-Architected.
  - Azure docs: **Microsoft Learn MCP server** (remote, free, no auth). Pricing: **Azure Retail Prices API** (`prices.azure.com`, public, no auth). Models: **no documented REST list for the Foundry catalog**, so fall back to the Learn MCP's Foundry model pages. Framework: Azure Well-Architected.
- Third-party picks need the closest *native* service of the design's cloud among their alternatives (spec §9, "Third-party services").
- Quality gates as in Stage 1: ruff, mypy on `src`, and the per-file 95% coverage gate in CI.
- Out of scope (Stage 3): three-cloud `Send` fan-out and the comparator agent.

## Cloud selection (a ruling; confirm at plan review)

Stage 2 designs **one** cloud per run:
- exactly one cloud named → that cloud;
- none named → `gcp`, with the note "No cloud was named; this is a GCP design (three-cloud mode arrives in Stage 3).";
- several named → the first one named, with the note "You named {names}; Stage 2 designs one cloud per run, so this is {a/an} {Cloud} design (three-cloud mode arrives in Stage 3)."

## Review Focus

1. A requirement naming AWS reaches the AWS lead, and every decision record says `provider="aws"`. A stray GCP default anywhere (composer, package, `CloudDesign(cloud="gcp")` fallbacks) would silently relabel it. Task 1 pins this with `test_aws_run_never_falls_back_to_gcp`.
2. No AWS credentials while designing on AWS: price and model tools return `UNVERIFIED`, and the run still completes with stage notes instead of crashing. Task 5 pins this with `test_aws_tools_without_credentials_are_unverified`.
3. Azure model records: there's no catalog API, so the catalog critic must not raise "model not in catalog" for every Azure model. It skips with one note instead. Task 9 pins this with `test_azure_models_skip_catalog_check_with_note`.
4. A refinement on an existing AWS design re-runs on AWS, not GCP. `cloud` must survive refine and restart. Task 2 pins this with `test_refine_keeps_the_design_cloud`.
5. Azure Retail Prices paging: `NextPageLink` is followed up to a limit, and an OData filter with a quote in the service name doesn't break the query. Task 6 pins this with `test_azure_prices_follow_next_page_and_escape_quotes`.

---

### Task 1: The cloud as a first-class value

**Files:**
- Create: `src/csa/schemas/cloud.py`
- Modify: `src/csa/schemas/brief.py:23`, `src/csa/schemas/design.py:47`, `src/csa/schemas/decision.py:193-197`, `src/csa/graph/state.py` (DesignState), `src/csa/graph/routing.py:54-62`, `src/csa/stages/framing.py:~127`, `src/csa/stages/composer.py:227`, `src/csa/deliverables/package.py:150,642`, `src/csa/prompts/framing.md:41`
- Test: `tests/schemas/test_cloud.py`, `tests/graph/test_routing.py`, `tests/deliverables/test_package.py`

**Interfaces:**
- Produces: `Cloud = Literal["gcp", "aws", "azure"]`, `CLOUDS: tuple[Cloud, ...] = ("gcp", "aws", "azure")`, `DEFAULT_CLOUD: Cloud = "gcp"` in `csa/schemas/cloud.py`. `select_cloud(named: Sequence[str]) -> Cloud` and `cloud_note(named: Sequence[str]) -> str | None` in `csa/graph/routing.py`. `DesignState["cloud"]: Cloud`. `design_cloud(state) -> Cloud` in `csa/graph/state.py` (`state.get("cloud") or DEFAULT_CLOUD`).
- `CloudDesign.cloud: Cloud`. `DecisionRecord.provider: Literal["gcp", "aws", "azure", "third_party", "oss", "none"]`. `DecisionRecord.model_surface: Literal["vertex_ai", "gemini_api", "bedrock", "azure_foundry"] | None`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize(
    ("named", "cloud"), [([], "gcp"), (["aws"], "aws"), (["azure", "gcp"], "azure")]
)
def test_select_cloud(named, cloud):
    assert select_cloud(named) == cloud


def test_cloud_note_texts():
    assert (
        cloud_note([])
        == "No cloud was named; this is a GCP design (three-cloud mode arrives in Stage 3)."
    )
    assert cloud_note(["aws"]) is None
    assert cloud_note(["azure", "aws"]) == (
        "You named Azure, AWS; Stage 2 designs one cloud per run, "
        "so this is an Azure design (three-cloud mode arrives in Stage 3)."
    )
```

`test_aws_run_never_falls_back_to_gcp`: a state with `cloud="aws"` and no `design` passes through `composer` and `write_package`. Assert the package's design has `cloud == "aws"` and that `design.md` doesn't contain "GCP design".

- [ ] **Step 2: Run, expect failure** (`uv run pytest tests/schemas/test_cloud.py tests/graph/test_routing.py -q`: ImportError on `csa.schemas.cloud`).
- [ ] **Step 3: Implement.** Framing writes `cloud = select_cloud(brief.named_clouds)` into the state update next to the note. Composer and package build their fallback `CloudDesign(cloud=design_cloud(state), records=[])`. Update the framing prompt's "Stage 1 designs for GCP only" paragraph to the selection rule above.
- [ ] **Step 4: Run the full suite** (`uv run pytest -q`): all pass.
- [ ] **Step 5: Commit** `feat(schemas): make the design cloud a state value picked by framing`.

### Task 2: One `cloud_design` stage

**Files:**
- Modify: `src/csa/graph/build.py:24,83,108,124,133,151-158`, `src/csa/graph/routing.py:13,25,37`, `src/csa/stages/gates.py:298-300`, `src/csa/review/board.py:342`, `src/csa/review/external.py:203`, `src/csa/review/stakeholders.py:138`, `src/csa/cloud/specialists.py:26`, `src/csa/prompts/specialist.md:21`, `standards/sources.yaml` (`stages:` lists), `config/csa.yaml` if it names the stage, every test referencing `"gcp_design"`
- Test: `tests/graph/test_routing.py`, `tests/graph/test_build.py`

**Interfaces:**
- Produces: the stage name `STAGE = "cloud_design"` (in `csa/cloud/specialists.py`) and the node `cloud_design_node(state, *, ctx) -> Command[str]` (Task 8 fills in the per-cloud body; for now it is today's `gcp_design_node`, renamed).

- [ ] **Step 1: Failing tests.** `test_graph_has_cloud_design_and_no_gcp_design` asserts `"cloud_design" in graph.nodes and "gcp_design" not in graph.nodes`. `test_refine_keeps_the_design_cloud`: a refine delta on a state with `cloud="aws"` routes to `"cloud_design"`, and the update doesn't touch `cloud`.
- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Rename** with `grep -rn 'gcp_design' src tests standards config` until only historical docs mention it. Leave `gcp_lead` as it is (it's a role, not the stage).
- [ ] **Step 4: Full suite passes.**
- [ ] **Step 5: Commit** `refactor(graph): rename the gcp_design stage to cloud_design`.

### Task 3: Cloud profiles and per-cloud tool boxes

**Files:**
- Create: `src/csa/cloud/profiles.py`
- Modify: `src/csa/context.py` (`RunContext.tools`), `src/csa/stages/grounded.py:40`, `src/csa/stages/gates.py:46`, `src/csa/stages/framing.py:111`, `src/csa/review/stakeholders.py:185`, `src/csa/review/critics.py:170`, `src/csa/cloud/specialists.py:41-43,162`, `src/csa/cloud/gcp_agent.py:89`, the wiring that builds `ctx.tools` (`csa/graph/build.py` `make_graph`)
- Test: `tests/cloud/test_profiles.py`

**Interfaces:**
- Produces, in `csa/cloud/profiles.py`:

```python
class CloudProfile(Frozen):
    cloud: Cloud
    display_name: str           # "GCP", "AWS", "Azure"
    lead_role: str              # "gcp_lead", "aws_lead", "azure_lead"
    docs_tool: str              # "search_gcp_docs", "search_aws_docs", "search_azure_docs"
    price_tool: str             # "gcp_price_lookup", "aws_price_lookup", "azure_price_lookup"
    model_tool: str             # "gcp_model_catalog", "aws_model_catalog", "azure_model_catalog"
    framework_pack: str         # "google-well-architected", "aws-well-architected", "azure-well-architected"
    framework_name: str         # "Google Cloud Well-Architected Framework", "AWS Well-Architected Framework", "Azure Well-Architected Framework"
    model_surfaces: tuple[str, ...]  # ("vertex_ai", "gemini_api"), ("bedrock",), ("azure_foundry",)
PROFILES: Mapping[Cloud, CloudProfile]
def profile_for(cloud: Cloud) -> CloudProfile
def tools_for(ctx: RunContext, cloud: Cloud) -> Any   # ctx.tools[cloud]
def source_map_for(ctx: RunContext, cloud: Cloud) -> SourceMap   # replaces gcp_source_map
def cloud_section(cloud: Cloud) -> str   # "## Your cloud" prompt section: display name, provider value, tool names, model surfaces
```

- `RunContext.tools` becomes `Mapping[Cloud, GroundingTools]`. Every call site in the Files list switches to `tools_for(ctx, design_cloud(state))`. Where a function has no state (specialist specs, lead factory), it takes a `cloud: Cloud` parameter.

- [ ] **Step 1: Failing tests.** `test_profiles_cover_every_cloud` (`set(PROFILES) == set(CLOUDS)`). `test_tools_for_picks_the_state_cloud`: a ctx whose `tools` maps each cloud to a distinct sentinel; `tools_for(ctx, "azure")` returns the azure sentinel. `test_cloud_section_names_provider_and_tools` (azure → contains `"azure"`, `search_azure_docs`, `azure_foundry`).
- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement.** Until Tasks 5 and 6 land, `make_graph` builds `{"gcp": <today's GroundingTools>}`, and `tools_for` raises `KeyError(f"no grounding tools for {cloud}")` for a missing cloud. Update test fixtures that set `ctx.tools` to a single object so they wrap it as `{"gcp": obj}`.
- [ ] **Step 4: Full suite passes.**
- [ ] **Step 5: Commit** `refactor(cloud): per-cloud profiles and grounding tool boxes`.

### Task 4: `CloudBackend`, extracted from the GCP tools

**Files:**
- Create: `src/csa/grounding/backend.py`, `src/csa/grounding/gcp_backend.py`
- Modify: `src/csa/grounding/tools.py` (`GroundingTools.__init__`, `create`, `publisher_models`, `billing_service_names`, `_build_tools`), `src/csa/hooks/cache.py:20-23`, `src/csa/hooks/evidence.py:31-34`
- Test: `tests/grounding/test_backend.py`, existing `tests/grounding/test_tools.py`

**Interfaces:**
- Produces, in `csa/grounding/backend.py`:

```python
class CloudBackend(Protocol):
    cloud: Cloud
    credentialed_hosts: frozenset[str]
    models_fallback_entry: str   # source-map entry fetched when the catalog fails: "vertex_model_versions", "bedrock_models", "foundry_models"
    async def search_docs(self, query: str) -> str | None        # None: docs search unavailable
    async def price_lookup(self, service: str, region: str | None, query: str | None, limit: int) -> str  # JSON text; raises on transport failure
    async def catalog_models(self, model: str | None) -> list[PublisherModel] | None  # None: the cloud has no catalog API
    async def service_names(self) -> set[str] | None              # lower-cased billable service names
```

- `GroundingTools(settings, *, cloud: Cloud, backend: CloudBackend, source_maps, vendors, client, clock=utcnow)` builds the tools named by `profile_for(cloud)`: docs, price and model tools plus the shared ones (`fetch_official_page`, `source_map_lookup`, `oss_project_info`, `web_search`, `fetch_community_page`, `verify_claim`, `search_documents`, `search_standards`). `GroundingTools.create_all(settings, *, source_maps, vendors) -> dict[Cloud, GroundingTools]` replaces `create`. `publisher_models` → `catalog_models`, and `billing_service_names` → `service_names` (update both callers in `critics.py` and `freshness.py`). `CREDENTIALED_API_HOSTS` moves onto each backend.
- The cache and evidence hooks map tool names via `PROFILES` (the docs tool is `"docs"`, the price tool is `"price"`, the model tool is `"model"`), not via a hardcoded GCP list.
- `PublisherModel` keeps its fields and name, and moves to `csa/grounding/backend.py` (re-export it from `gcp_models.py` for evals).

- [ ] **Step 1: Failing test.** `test_gcp_backend_tools_keep_their_names`: `GroundingTools` over a fake GCP backend exposes exactly the Stage 1 GCP tool names. Run the whole existing `tests/grounding/test_tools.py` unchanged against the new wiring.
- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Move** the GCP code (Developer Knowledge MCP search, `GcpPricingClient`, `GcpModelCatalog`) behind `GcpBackend` without changing its behaviour.
- [ ] **Step 4: Full suite passes.**
- [ ] **Step 5: Commit** `refactor(grounding): put per-cloud docs, pricing and catalogs behind CloudBackend`.

### Task 5: AWS backend

**Files:**
- Create: `src/csa/grounding/aws_backend.py`, `tests/grounding/test_aws_backend.py`
- Modify: `pyproject.toml` + `uv.lock` (add `boto3`; `boto3-stubs[pricing,bedrock]` to dev), `src/csa/grounding/tools.py` (`create_all`), `tests/grounding/test_live.py`

**Interfaces:**
- Produces: `AwsBackend(client: httpx.AsyncClient, *, docs_tools: Sequence[BaseTool], pricing: Any, bedrock: Any)`. `pricing` and `bedrock` are boto3 clients (`boto3.client("pricing", region_name="us-east-1")`, `boto3.client("bedrock")`), called through `asyncio.to_thread`. `async def load_aws_docs_tools() -> list[BaseTool]` loads the AWS Knowledge MCP server (remote, streamable HTTP, `https://knowledge-mcp.global.api.aws`). Its search tool is whichever MCP tool name contains `search_documentation`, resolved at load time.
- `price_lookup`: Price List Query API `get_products(ServiceCode=<resolved from describe_services by name match>, Filters=[TERM_MATCH regionCode=<region>], MaxResults=100)`, filtered by `query`. Returns JSON `{"service", "source_url": "https://aws.amazon.com/<service>/pricing/" or the price-list URL, "region", "total_matches", "products": [...][:limit]}`.
- `catalog_models`: `list_foundation_models()` → `PublisherModel` per model, with lifecycle from `modelLifecycle.status`; `LEGACY` counts as retired/deprecated via `RETIRED_MARKERS`.
- `service_names`: `describe_services()` service codes, lower-cased.
- `models_fallback_entry = "bedrock_models"`.

- [ ] **Step 1: Failing tests** with stub boto3 clients (plain objects with the same method names), no network:
  - `test_aws_price_lookup_filters_by_region_and_query`
  - `test_aws_catalog_maps_legacy_to_retired`
  - `test_aws_tools_without_credentials_are_unverified`: the stub raises `botocore.exceptions.NoCredentialsError`, and `aws_price_lookup` and `aws_model_catalog` return the `UNVERIFIED` status JSON. The model tool falls back to fetching the `bedrock_models` page.
  - `test_aws_docs_search_unavailable_is_unverified`
- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement.** Wire `create_all` to build `"aws"`. A failure to load the MCP is logged and leaves docs search `UNVERIFIED`, as GCP does.
- [ ] **Step 4: Live test** (`CSA_LIVE=1`): `test_live_aws_knowledge_mcp_search` returns text for "Lambda quotas". The live price/Bedrock tests skip when `boto3.Session().get_credentials()` is None.
- [ ] **Step 5: Commit** `feat(grounding): AWS backend (Knowledge MCP, Price List API, Bedrock catalog)`.

### Task 6: Azure backend

**Files:**
- Create: `src/csa/grounding/azure_backend.py`, `tests/grounding/test_azure_backend.py`
- Modify: `src/csa/grounding/tools.py` (`create_all`), `tests/grounding/test_live.py`

**Interfaces:**
- Produces: `AzureBackend(client: httpx.AsyncClient, *, docs_tools: Sequence[BaseTool])`. `async def load_azure_docs_tools() -> list[BaseTool]` loads the Microsoft Learn MCP server (`https://learn.microsoft.com/api/mcp`, no auth). Its search tool is the MCP tool whose name contains `docs_search`.
- `price_lookup`: `GET https://prices.azure.com/api/retail/prices?$filter=serviceName eq '<svc>' [and armRegionName eq '<region>']`. Escape `'` as `''`. Follow `NextPageLink` up to `AZURE_MAX_PAGES = 10`. Filter `productName`/`meterName`/`skuName` by `query`. Returns JSON `{"service", "source_url": <the request URL>, "region", "total_matches", "items": [...][:limit]}`.
- `catalog_models` returns `None` (spec §9: no Foundry catalog API). `service_names` returns the distinct `serviceName`s from one unfiltered page, or `None` on failure. `models_fallback_entry = "foundry_models"`, so the `azure_model_catalog` tool always returns the Foundry models page text through the fallback.

- [ ] **Step 1: Failing tests** with `httpx.MockTransport`:
  - `test_azure_prices_follow_next_page_and_escape_quotes` (asserts the second request URL and the `''` escape)
  - `test_azure_prices_stop_at_max_pages`
  - `test_azure_model_tool_reads_the_foundry_page`
  - `test_azure_docs_search_unavailable_is_unverified`
- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement** and wire `"azure"` into `create_all`.
- [ ] **Step 4: Live tests** (`CSA_LIVE=1`): a Learn MCP search for "Azure Functions scale limits", and Retail Prices for `serviceName eq 'Functions'` in `westeurope`.
- [ ] **Step 5: Commit** `feat(grounding): Azure backend (Learn MCP, Retail Prices API, Foundry pages)`.

### Task 7: AWS and Azure source maps

**Files:**
- Modify: `config/sources/aws.yaml`, `config/sources/azure.yaml`, `config/sources/gcp.yaml:44` (`gcp_markers` → `native_markers`), `src/csa/grounding/source_map.py:62-63`, `src/csa/grounding/checks.py:26-27,72-73`
- Test: `tests/grounding/test_source_map.py`, `tests/grounding/test_checks.py`

**Interfaces:**
- `SourceMap.native_markers: list[str]` replaces `gcp_markers`, and `_lacks_gcp_alternative` becomes `_lacks_native_alternative`. The defect text becomes `f"{rid}: third-party pick {record.chosen!r} lacks the {display_name} alternative"` (`display_name` from `profile_for(source_map.cloud)`). `google_model_families` stays and is empty for AWS/Azure.
- Each map has the same shape as `gcp.yaml`: `x-entries` anchors, `roots`, `entry_points`, `link_samples`, `native_markers`, and an `areas` entry for **every** `CoverageArea`. Required entry names: `bedrock_models` in `aws.yaml` (url `https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html`, tool `fetch`, kind `model`) and `foundry_models` in `azure.yaml` (the Foundry models page under `learn.microsoft.com/azure/ai-foundry/`, tool `fetch`, kind `model`). Docs entries use tool `docs_mcp`, pricing entries use `pricing_api`, and the AWS Bedrock catalog uses `model_catalog`. Roots and entry points are the spec §9 table rows, verbatim.

- [ ] **Step 1: Failing tests.** `test_every_cloud_maps_every_coverage_area` (parametrised over the three clouds: `set(m.areas) == set(CoverageArea)`). `test_third_party_pick_needs_the_native_alternative` (AWS record, `provider="third_party"`, no AWS-native alternative, so the defect names AWS).
- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Seed both maps.** Every URL must be a real official page: read it before adding it. Mirror `gcp.yaml`'s kinds (docs, quotas, pricing, SLA, release notes or what's new, region availability, Architecture Center, Well-Architected pillar, security bulletins, compliance).
- [ ] **Step 4:** `uv run csa sources check --cloud aws` and `--cloud azure` report every link OK (needs network; run once and paste the summary into the task report). Full suite passes.
- [ ] **Step 5: Commit** `feat(sources): seed the AWS and Azure source maps`.

### Task 8: The per-cloud design agent

**Files:**
- Rename: `src/csa/cloud/gcp_agent.py` → `src/csa/cloud/design_agent.py`
- Create: `src/csa/prompts/aws_lead.md`, `src/csa/prompts/azure_lead.md`
- Modify: `src/csa/cloud/specialists.py` (`specialist_specs`, `design_sections`, `agent_skill_files`, description text), `src/csa/prompts/specialist.md`, `src/csa/graph/build.py` (import), `config/tool_policy.yaml`, `config/csa.yaml` (model roles `aws_lead`, `azure_lead` like `gcp_lead`)
- Test: `tests/cloud/test_node.py`, `tests/cloud/test_specialists.py`, `tests/hooks/test_tool_policy_config.py`

**Interfaces:**
- Consumes: `profile_for`, `tools_for`, `source_map_for`, `cloud_section` (Task 3) and `design_cloud` (Task 1).
- Produces: `default_design_agent_factory(ctx, cloud: Cloud, areas, *, profile, library, shared=()) -> Any` (new `cloud` parameter, second position; `ctx.design_agent_factory` callers pass `design_cloud(state)`). `specialist_specs(ctx, cloud, areas, *, profile, library, shared=())`. `lead_prompt(ctx, cloud, areas, *, profile, library, shared)` uses the prompt named `profile_for(cloud).lead_role`. `precheck(records, ctx, profile, *, cloud, library, ...)`. `cloud_design_node(state, *, ctx)` builds `CloudDesign(cloud=design_cloud(state), ...)`.
- The specialist prompt is cloud-neutral, and `specialist_specs` appends `cloud_section(cloud)`. The specialist description reads `f"{display_name} specialist for the {group} coverage group: ..."`.
- Tool policy: rows `aws_lead` and `azure_lead` mirror `gcp_lead` with that cloud's tool names. Every specialist row and `ideation`, `feasibility`, `finops` and `business_sponsor` add the AWS and Azure equivalents of each GCP tool they already have. A role still only *receives* its run cloud's tools, because each `GroundingTools` builds only its own.

- [ ] **Step 1: Failing tests:**
  - `test_aws_node_uses_the_aws_lead_and_tools`: a fake factory records `cloud`, the node runs with `cloud="aws"`, and the resulting design has `cloud == "aws"`. The lead prompt is `aws_lead`, and the specialists' tools are named `search_aws_docs`/`aws_price_lookup`.
  - `test_specialist_cloud_section_names_the_provider` (azure → `provider "azure"`, surface `azure_foundry`).
  - `test_tool_policy_mirrors_gcp_for_each_cloud`: for every role, replacing `gcp` with `aws` or `azure` in its GCP tool names yields names also in the row.
- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement.** Write `aws_lead.md` and `azure_lead.md` from `gcp_lead.md`, replacing only cloud-specific nouns: Google Cloud → AWS / Azure, Architecture Framework → AWS / Azure Well-Architected, and the cloud's tool names.
- [ ] **Step 4: Full suite passes.**
- [ ] **Step 5: Commit** `feat(cloud): AWS and Azure design leads over the shared specialists`.

### Task 9: Checks and critics per cloud

**Files:**
- Modify: `src/csa/grounding/checks.py:18,80-95` (`model_surface_defects`), `src/csa/review/critics.py:31,69-72,137-180`, `src/csa/grounding/freshness.py:~99`
- Test: `tests/review/test_critics.py`, `tests/grounding/test_checks.py`

**Interfaces:**
- `model_surface_defects(record, source_map, cloud: Cloud)`: GCP keeps its two-surface rule. For AWS and Azure, a models record must cite the map's `bedrock_models` / `foundry_models` page (an evidence URL on that entry's host and path prefix), and `model_surface` must be in `profile_for(cloud).model_surfaces`.
- `catalog_critic` reads `tools_for(ctx, design_cloud(state))`. `_catalog_defects` messages use the display name (`"... is not in the AWS price list"`). `model_defects(records, catalog, cloud)` checks only records with `provider == cloud`. When `catalog_models` returns `None` (Azure), it returns no model defects and adds one stage note: `"catalog check skipped: Azure has no model catalog API; models are checked against the Foundry pages"`.

- [ ] **Step 1: Failing tests:**
  - `test_azure_models_skip_catalog_check_with_note`
  - `test_aws_model_not_in_bedrock_catalog_is_flagged`
  - `test_aws_models_record_needs_the_bedrock_page`
  - `test_gcp_model_rules_unchanged` (the existing GCP cases parametrised with `cloud="gcp"`)
- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Full suite passes.**
- [ ] **Step 5: Commit** `feat(review): cloud-aware grounding, catalog and model checks`.

### Task 10: Cloud-neutral downstream stages and Well-Architected packs

**Files:**
- Modify: prompts `ideation.md:9,26`, `feasibility.md:18`, `finops.md:4,9,14`, `solution_architect.md:4-5`, `project_manager.md:4`. `src/csa/stages/grounded.py:23` (drop `CLOUD`; append `cloud_section(design_cloud(state))` to the system prompt). `src/csa/review/stakeholders.py:58` (solution architect pack = `profile_for(cloud).framework_pack`). `standards/sources.yaml` (new pack entries).
- Create: `standards/aws-well-architected.yaml`, `standards/azure-well-architected.yaml`, `skills/aws-cost-estimation/SKILL.md`, `skills/azure-cost-estimation/SKILL.md`
- Test: `tests/stages/test_cost_review.py`, `tests/review/test_stakeholders.py`, `tests/standards/test_packs.py`

**Interfaces:**
- The packs follow `google-well-architected.yaml`'s schema exactly: `id`, `version: "1.0+seed"` (Stage 1's seed-pack ruling), `owner_role: solution_architect`, one control per pillar (AWS: operational excellence, security, reliability, performance efficiency, cost optimization, sustainability; Azure: reliability, security, cost optimization, operational excellence, performance efficiency), each citing its official pillar page. The `sources.yaml` entries carry `hosts: [docs.aws.amazon.com]` / `[learn.microsoft.com]` and `stages` with `cloud_design`. The FinOps role loads `{cloud}-cost-estimation`.

- [ ] **Step 1: Failing tests:**
  - `test_finops_prices_with_the_run_cloud_tool` (cloud `azure`: the tools offered include `azure_price_lookup` and not `gcp_price_lookup`)
  - `test_solution_architect_reviews_against_the_cloud_framework` (aws → `aws-well-architected`)
  - `test_new_packs_load_and_cite_official_hosts`
- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement.** Prompts say "the {cloud} design" through the cloud section rather than hardcoding GCP; keep every GCP-specific instruction, but scope it inside `gcp_lead.md` or the GCP cloud section.
- [ ] **Step 4: Full suite passes.**
- [ ] **Step 5: Commit** `feat(stages): cloud-neutral ideation, feasibility, finops and review with AWS/Azure packs`.

### Task 11: Diagrams with each cloud's icons

**Files:**
- Modify: `src/csa/deliverables/render.py:1-40`, `src/csa/deliverables/package.py` (pass `design.cloud`)
- Test: `tests/deliverables/test_render.py`

**Interfaces:**
- `render_views(views, out, cloud: Cloud = "gcp")` picks the icon table for `cloud`: `diagrams.aws.*` (Lambda, ECS, EKS, EC2, S3, RDS, DynamoDB, ElastiCache, APIGateway, CloudFront, WAF, ELB, SQS, SNS, Kinesis, Sagemaker/Bedrock, IAM, KMS, SecretsManager, Cloudwatch, Codebuild) or `diagrams.azure.*` (FunctionApps, ContainerApps, AKS, VM, BlobStorage, SQLDatabases, CosmosDb, CacheForRedis, APIManagement, FrontDoors, ApplicationGateway, ServiceBus, EventHubs, AzureOpenAI or MachineLearning, ActiveDirectory or EntraID, KeyVaults, Monitor, Devops). Keep the keyword → icon structure GCP already uses, plus the generic fallback. Check each import name against the installed `diagrams` version before using it.

- [ ] **Step 1: Failing test.** `test_aws_view_uses_aws_icons`, with Graphviz present (skip when `shutil.which("dot")` is None, as Stage 1 does): render one view with nodes "lambda" and "s3", and assert the SVG references the AWS icon files.
- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Full suite passes.**
- [ ] **Step 5: Commit** `feat(deliverables): render AWS and Azure diagrams with their official icons`.

### Task 12: Golden set and evals across clouds

**Files:**
- Modify: `evals/build_golden.py:1,34`, `evals/run_eval.py:290-326`, `evals/checks.py:117`, `src/csa/prompts/eval_builder.md`
- Test: `tests/evals/test_build_golden.py`, `tests/evals/test_run_eval.py`

**Interfaces:**
- `ARCHITECTURE_HOSTS: Mapping[Cloud, str] = {"gcp": "cloud.google.com", "aws": "aws.amazon.com", "azure": "learn.microsoft.com"}`, with the URL prefixes `/architecture/` (GCP and AWS) and `/azure/architecture/` (Azure). Each golden case carries `cloud: Cloud`. `run_eval` uses `ctx.source_maps[case.cloud]` and sets `named_clouds=[case.cloud]` in the case's requirement brief. `build_golden --cloud {gcp,aws,azure}` (default: all).

- [ ] **Step 1: Failing tests.** `test_architecture_url_accepts_each_cloud_center`. `test_case_runs_on_its_cloud` (fake runner: an AWS case yields a design with `cloud == "aws"`).
- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement.** Building the golden set itself stays a keys-time step, as in Stage 1.
- [ ] **Step 4: Full suite passes.**
- [ ] **Step 5: Commit** `feat(evals): golden cases from all three architecture centers`.

### Task 13: Docs and config for keys-time

**Files:**
- Modify: `README.md`, `.env.example`
- Test: `tests/test_cli.py` (`csa sources check --cloud aws` accepted; already present, keep it green)

- [ ] **Step 1:** In the README's "Run it" section, add three things: AWS credentials through boto3's default chain (`AWS_PROFILE`, or `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`), with Price List and Bedrock reads needing `pricing:GetProducts`, `pricing:DescribeServices` and `bedrock:ListFoundationModels`; Azure needs no keys; and the cloud-selection rule. In `.env.example`, add commented `AWS_PROFILE=` and `AWS_REGION=`.
- [ ] **Step 2:** `uv run ruff check . && uv run mypy src && uv run pytest -q`: all green.
- [ ] **Step 3: Commit** `docs: Stage 2 cloud selection and AWS/Azure credentials`.

---

## Self-review

- **Spec coverage:** Stage 2 (spec §16) needs AWS and Azure cloud agents with their grounding tools (Tasks 4–8). Per-cloud source maps and roots (§9): Task 7. Research-completeness and third-party native alternative rules per cloud: Tasks 7 and 9. Framework pillar review per cloud (§10 step 5): Task 10. Diagrams (§11): Task 11. Golden set from three centers (§15): Task 12. The comparator and three-cloud fan-out are deferred to Stage 3 on purpose.
- **Type consistency:** `Cloud`, `design_cloud`, `profile_for`, `tools_for`, `source_map_for` and `cloud_section` are used with the same names in Tasks 1–12. `cloud` is always the second positional parameter after `ctx`.
- **Order:** Tasks 1–4 are refactors that keep GCP green and run in sequence. Tasks 5–7 can run in parallel. Task 8 needs 3–7. Tasks 9–12 need 8 and can run in parallel. Task 13 is last.
