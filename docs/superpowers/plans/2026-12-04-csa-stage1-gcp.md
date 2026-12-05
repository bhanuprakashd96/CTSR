# Cloud Solution Architect — Stage 1 (GCP end to end) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A LangGraph chatbot that turns plain-English business requirements into fully defended, right-sized, standards-compliant, failure-analysed GCP solution designs. Requirements may be single, many, evolving, or part of a program. The designs are produced by specialist, stakeholder and critic agents, with the chatting human as the external stakeholder, and can be refined without limit with persistent memory.

**Architecture:**
- An explicit LangGraph `StateGraph` runs a fixed stage order. Every human pause is its own small node that reads saved results.
- All model work goes through one injectable `AgentRunner` seam: LangChain v1 `create_agent` plus structured output plus a shared hook middleware layer.
- The GCP design stage is a Deep Agent. Its subagents are per-coverage-group specialists, each with its own skills, tools and guardrails.
- Research follows an official-source map: official sources first, always cited.
- Postgres holds checkpoints and a pgvector-indexed `Store` for long-term memory.

**Tech Stack:**
- Python 3.11, uv
- langgraph 1.2.25, langchain 1.5.2, deepagents 0.7.44
- langgraph-checkpoint-postgres 3.2.1
- langchain-mcp-adapters 0.3.2 (or `langchain.mcp` if importable)
- langchain-google-genai 4.5.4, langchain-anthropic 1.8.0
- pydantic 2.14.4, httpx, pyyaml, markitdown
- diagrams (plus system graphviz), pypandoc_binary
- langfuse 5.3.0
- Dev: pytest 9.2.0, pytest-asyncio, pytest-cov, respx, ruff, mypy

**Spec:** `docs/superpowers/specs/2026-12-04-cloud-solution-architect-agents-design.md`

## Global Constraints

- **Python and tooling.** Python `>=3.11,<3.12`. Deps are pinned exactly in `pyproject.toml`; use `uv` only. CI enforces:
  - `ruff` clean
  - `mypy --strict` on `src/`
  - coverage ≥80% overall, and ≥95% on `review/`, `requirements/trace.py`, `graph/routing.py` and `grounding/source_map.py`
- **One global config.**
  - Every non-secret tunable lives in `config/csa.yaml`, `config/thresholds.yaml`, `config/sources/{gcp,aws,azure}.yaml` and `config/vendors.yaml`. It is read only via `Settings`.
  - Env override: `CSA__<SECTION>__<KEY>`.
  - Model ids, the embedding model and fallbacks ship empty and are required at startup.
  - Secrets come only from env: `GOOGLE_API_KEY`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_APPLICATION_CREDENTIALS`, provider API keys, `CSA_POSTGRES_URI`, optional `LANGFUSE_*`.
- **POC scope: security is deferred** (user decision, 2026-12-04). Out of scope for this build:
  - authentication and authorization;
  - multi-org isolation;
  - SSRF/network guards;
  - PII masking;
  - prompt-injection scanning and untrusted-content wrapping.

  These are listed under "Deferred: post-POC" at the end of this plan. Secrets still stay in env, never in code.
- **Dependency injection.** Every node is `async def node(state: DesignState, *, ctx: RunContext) -> dict | Command`, bound at build time with `functools.partial(node, ctx=ctx)`. The store is always read via `get_store()` at call time, never held on ctx.
- **Identity (POC).** `org_id` comes from config (`org_id`, default `"default"`), and `user_id` from `config["configurable"].get("user_id", "local")`. Intake owns `project_id`: it reuses the thread's existing `project_id`, else creates one. Every store namespace starts with `org_id`, so multi-org isolation can be added later without moving data. No node constructs clients or models itself.
- **Every human pause is its own node** and only reads state written by earlier nodes. On resume, LangGraph re-executes an interrupted node from its start.
- **Official sources first; community with verification** (spec §9). Research order for every fact:
  1. The cloud's official sources from `config/sources/<cloud>.yaml` (docs MCP / official page / official API).
  2. For third-party or OSS picks, `config/vendors.yaml` domains.
  3. Community blogs and forums (any public https host, e.g. Medium, dev.to, MarkTechPost, Stack Overflow) via web search.

  Rules for community evidence:
  - A decision-critical fact (capability, limit, price, SLA, region, launch stage, lifecycle) backed only by community evidence is `verification="community_unverified"` until an official source confirms it.
  - Where community and official sources conflict, the official source wins and the conflict is noted.
  - Model memory is never evidence.
- **Evidence and grounding.**
  - Every service, model, limit, price and OSS fact carries `Evidence`.
  - URLs are canonicalised before storage (tracking params stripped).
  - An unverifiable fact is marked with the literal `UNVERIFIED`; it is never dropped and never invented.
  - Evidence older than `grounding.max_evidence_age_days[kind]` is re-validated on reopen/refine.
- **Models.** A model capability claim (modalities, context, output limits, regions, lifecycle/retirement) cites the provider's own model page. A Google model available on both surfaces cites both:
  - the Gemini API / AI Studio docs page;
  - the Vertex AI model page.

  The record states the chosen surface and why.
- **Coverage:** exactly spec §6a (14 groups, 62 areas; see Task 2). Every area has a decision record or a `not_needed` record with a reason and a flip condition.
- **Decision records.** Each one has:
  - ≥2 alternatives with requirement-specific `why_rejected`;
  - `requirement_ids` ≥1;
  - `controls_satisfied` / `controls_deviated`;
  - the evidence kinds required by the source map.

  A preview-stage service needs an explicit defence.
- **Diagrams:**
  - one `overview` plus detail views;
  - every record that isn't `not_needed` appears in ≥1 view;
  - every node maps to a record (external actors excepted);
  - `expands_to` is valid, all views are reachable, and there are no orphan nodes.
- **FMEA** per spec §6b:
  - ≥1 entry per node and per connection;
  - all 28 categories covered or justified;
  - each entry names detection, mitigation, recovery and test.
- **Threat model and data classification:** a STRIDE threat model per component and per data flow, plus a data classification inventory.
- **Standards are guardrails during design** (spec §6c):
  - applicable controls are injected before design;
  - `must` controls with machine checks are enforced before a record leaves its specialist;
  - conformance is assessed by the owning stakeholders;
  - pack versions are recorded.
- **Review:**
  - Debate is bounded by `review.max_debate_rounds` (default 3).
  - The arbiter rules on agent objections.
  - Objections from the human or from imported real-stakeholder documents can be rebutted but never overruled.
  - Profile/enterprise `must` objections are never overruled.
- **Refinement:**
  - Unlimited.
  - A change computes its earliest affected stage, and the run proceeds in canonical order from there, with design limited to `rerun_areas`.
  - Diagrams, FMEA and threat model are always regenerated after a design re-run.
- **Hooks** (spec §15b) wrap every agent:
  - a tool policy per role (which tools each role may use);
  - a tool-result cache;
  - evidence stamping;
  - output validation;
  - an audit log;
  - a run-scoped call/spend budget.
- **Stage 1 is GCP only.** A requirement that names AWS or Azure, or names no cloud, gets a GCP design and a visible note emitted at framing. The AWS/Azure source-root files are shipped (roots only) and link-checked, but not used.
- **Git:** conventional commits; never force push.

## Review Focus

Each item below is tested in the named tasks.

1. **A human resumes a paused run** (missing facts, budget, external review). Nothing they already saw is regenerated; the run continues from saved results. Tested in Tasks 10, 13 and 14.
2. **A grounding source is down, or the preview docs MCP errors.** The run falls back to the official page, then to `UNVERIFIED`, and continues. Tested in Task 7.
3. **A specialist produces a bad record.** This covers:
   - a malformed record or an unknown service;
   - a preview pick without a defence;
   - a model claim without the provider's model page;
   - missing evidence kinds.

   Each is caught before or at review and sent back, never accepted silently. Tested in Tasks 12 and 14.
4. **The architect reopens a finished design and changes one constraint.** Only the affected areas re-run; old review state, sign-offs and review-derived risks are cleared; a new draft version is created; the human reviews again before `final`. Tested in Task 17.
5. **The debate never converges.** It stops at the round limit; agent disputes are ruled with dissent recorded; open human objections block sign-off. Tested in Task 14.

---

## File Structure

```
pyproject.toml, langgraph.json, .env.example, README.md, .github/workflows/{ci.yml,eval.yml}
config/  csa.yaml, thresholds.yaml, vendors.yaml, sources/{gcp,aws,azure}.yaml
skills/  <skill-name>/SKILL.md (+ references/, templates/)
standards/ build_packs.py, sources.yaml, *.yaml, enterprise/
src/csa/
  config.py  context.py  observability.py  cli.py  prompts.py
  prompts/   *.md (versioned front-matter)
  runtime/   runner.py, budget.py, attempts.py
  hooks/     policy.py, evidence.py, validation.py, audit.py, cache.py, stack.py
  skills/    registry.py
  schemas/   decision.py, brief.py, profile.py, design.py, failure.py, diagram.py, manifest.py
  grounding/ evidence.py, fetch.py, gcp_pricing.py, gcp_models.py, mcp_tools.py, oss.py,
             source_map.py, resilient.py, tools.py, freshness.py, checks.py
  standards/ model.py, library.py, guardrails.py, conformance.py
  requirements/ model.py, registry.py, trace.py, intake.py
  memory/    store.py, documents.py, versions.py, retention.py
  program/   model.py, service.py
  stages/    intake.py, refine.py, framing.py, gates.py, ideation.py, feasibility.py,
             cost_review.py, planning.py, composer.py
  cloud/     specialists.py, gcp_agent.py, collector.py
  review/    stakeholders.py, critics.py, board.py, external.py
  deliverables/ mermaid.py, drawio.py, render.py, export.py, package.py, minutes.py
  graph/     state.py, routing.py, build.py
evals/ build_golden.py, run_eval.py, checks.py, baseline.json
tests/ fakes.py + mirrors src/csa
```

---

### Task 1: Project skeleton, global config and quality gates

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.env.example`, `config/csa.yaml`, `config/thresholds.yaml`, `src/csa/__init__.py`, `src/csa/config.py`, `.github/workflows/ci.yml`
- Test: `tests/test_config.py`

**Interfaces — Produces:**
- `config/csa.yaml` sections:
  - `models {reasoning, fast, overrides: {role: id}, fallbacks: {reasoning: [], fast: []}, embedding_model, embedding_dims}`
  - `review {max_debate_rounds: 3, external_review_default: true, review_gates_default: []}`
  - `grounding`:
    - `official_first: true`
    - `max_evidence_age_days: {price: 7, docs: 30, model: 7, oss: 30, standard: 180}`
    - `retry_attempts: 1`, `backoff_base_s: 0.5`
    - `strip_query_params: [_gl, gclid, gbraid, wbraid, fbclid, msclkid, "utm_*"]`
    - `web_search {provider: null, max_results: 8}`: the provider is configurable (e.g. Tavily, Exa, Google Programmable Search); its API key comes from env.
    - `community {max_age_days: 365, block_hosts: []}`
    - Hosts come from the source maps.
  - `resilience {model_timeout_s: 120, tool_timeout_s: 30, run_model_call_ceiling: 20000, run_spend_limit_usd: null}`
    - Retry rule (2x amplification maximum):
      - **each model request** (each `wrap_model_call` invocation, i.e. each step of an agent's tool loop) gets at most 2 transport attempts, primary plus one fallback, via `AttemptBudgetMiddleware` (Task 3);
      - **each tool call** gets at most 2, via `with_fallback` (Task 7);
      - **each `runner.run`** gets at most one schema/validation revision.

      No other retry layers exist. Agents may take as many tool-loop steps as they need.
    - The spec §6 says there's no per-run cap. So `run_model_call_ceiling` is a **runaway guard only**, set at roughly 10x the expected calls of a complex run (16 board agents + 14 specialists, 4 design passes, 3 external rounds). `run_spend_limit_usd` stays null unless the org sets one.
  - `review.max_clarification_rounds: 2`
  - `review` also gets `max_external_rounds: 3`
  - `cache {tool_ttl_s: {docs: 86400, price: 3600, model: 3600, community: 86400}}`
  - `org_id: default`
  - `roles: [...]` (Task 4)
  - `hooks {tool_policy: {<role>: [tool names]}}`
  - `skills {dir: skills/, enterprise_dir: skills/enterprise/, assignments: {<role>: [skill names]}}`
  - `standards {packs_dir: standards/, enabled: [...], enterprise_packs_dir: standards/enterprise/}`
  - `memory {search_limit: 8}`
  - `documents {allowed_types: [md, txt, pdf, docx, pptx], max_file_mb: 50}`
  - `retention {imported_docs_days: 365}`
  - `refinement {summarize_trigger_tokens: 60000, summarize_keep_messages: 20}`
  - `planning {tco_years: 3}`
  - `cost {tiers: [low, expected, peak]}`
  - `output_dir: out/`
  - `paths {thresholds, vendors, sources_dir: config/sources/}`
- `Settings`: frozen pydantic, nested per section, plus secrets.
- `load_settings(config_path=Path("config/csa.yaml"), env=os.environ) -> Settings`. Raises a `ConfigError` that names every missing secret and every unset required parameter.
- `model_for(settings, role, tier) -> str`
- `config_hash(settings) -> str`: sha256 of the effective non-secret config.

- [ ] **Step 1:** `git init`. Write `pyproject.toml` with pinned deps, ruff and mypy config, and pytest markers `live` and `integration`. Run `uv sync`.
  - Expected: `uv run python -c "import langgraph, deepagents"` exits 0.
- [ ] **Step 2: Write the failing tests.**
```python
def test_missing_secrets_and_models_are_all_named(default_yaml):
    with pytest.raises(ConfigError) as e:
        load_settings(default_yaml, {})
    for n in [
        "GOOGLE_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "models.reasoning",
        "models.fast",
        "models.embedding_model",
    ]:
        assert n in str(e.value)


def test_env_override_beats_yaml(default_yaml, full_env):
    assert (
        load_settings(
            default_yaml, {**full_env, "CSA__REVIEW__MAX_DEBATE_ROUNDS": "5"}
        ).review.max_debate_rounds
        == 5
    )


def test_model_for_role_override_else_tier(s): ...
def test_config_hash_ignores_secrets_and_changes_with_config(s): ...
```
- [ ] **Steps 3–5:** Run the tests and confirm they FAIL. Implement. Run the tests and confirm they PASS.
- [ ] **Step 6:** Write `ci.yml`.
  - Job 1, on push/PR: `uv sync`, `ruff check`, `mypy --strict src`, `pytest -m "not live and not integration" --cov=csa --cov-fail-under=80`.
  - Job 2: run `-m integration` against a `pgvector/pgvector:pg17` service container.
- [ ] **Step 7:** Commit `feat: project skeleton, global config and CI quality gates`.

---

### Task 2: Core schemas

**Files:**
- Create: `src/csa/schemas/{decision,brief,profile,design,failure,diagram,manifest}.py`
- Test: `tests/schemas/*`

**Interfaces — Produces** (pydantic, `frozen=True`, updates via `model_copy`):

*Evidence and decisions*
- `EvidenceKind = Literal["docs","price","quota","sla","launch_stage","region","release_notes","model","oss","standard","document"]`
- `Evidence` fields:
  - `claim`, `source_url: HttpUrl | Literal["UNVERIFIED"]`, `retrieved_at: datetime`, `kind: EvidenceKind`, `sha256: str | None`
  - `surface: str | None = None`: e.g. `"vertex_ai"` or `"gemini_api"` for model evidence.
  - `tier: Literal["official","vendor","community"] = "official"`
  - `verification: Literal["verified","community_unverified","conflicts_official"] = "verified"`
  - `author: str | None = None`, `published_at: date | None = None`: required for the community tier.
  - `corroborated_by: list[str] = []`: URLs of the official sources that confirmed the claim.
- `Alternative(name, why_rejected)`
- `ControlDeviation(control_id, reason, compensating_measure)`
- `ReviewStatus = Literal["pending","passed","revised","arbiter_ruled","human_open"]`
- `DecisionRecord` fields:
  - `id, stage, layer: CoverageArea | None, question, chosen`
  - `provider: Literal["gcp","third_party","oss","none"]`, `vendor: str | None`
  - `catalog_ids: list[str] = []`, `launch_stage: Literal["ga","preview","n/a"] = "n/a"`, `model_surface: Literal["vertex_ai","gemini_api"] | None = None`
  - `why, alternatives: list[Alternative], flips_when, how, who, cost_impact: str | None`
  - `evidence: list[Evidence]`, `requirement_ids: list[str]`
  - `controls_satisfied: list[str] = []`, `controls_deviated: list[ControlDeviation] = []`
  - `review_status: ReviewStatus = "pending"`, `dissent: list[str] = []`, `not_needed: bool = False`

  Validators:
  - ≥2 alternatives unless `not_needed`;
  - `vendor` required for `third_party` / `oss`;
  - `requirement_ids` non-empty;
  - `model_surface` required when `layer == models` and not `not_needed`.

*Briefs and scope*
- `ComplexityClass = Literal["simple","moderate","complex","extreme"]`
- `Assumption(text, critical: bool)`
- `RequirementBrief(goal, functional: list[str], non_functional: dict[str,str], assumptions, missing_critical: list[str], named_clouds: list[Literal["gcp","aws","azure"]], named_products: list[str], usage_volumes: dict[str,str])`
- `Approach(name, summary, kind: Literal["build","buy","dont_build"])`
- `ScopeAssessment(fits_one_design: bool, proposed_projects: list[dict], interfaces: list[dict], rationale: str)`

*Org profile*
- `OrgProfile` fields:
  - `identity_provider, approved_regions, compliance, preferred_services, banned_services, banned_licenses`
  - `sops: list[str]`, `budget_monthly_usd`, `budget_one_time_usd`, `discounts: dict[str,float]`
  - `team_skills: list[str] = []`, `rto_rpo_standards: dict[str,str] = {}`, `tagging_rules: list[str] = []`
  - `external_stakeholder_title: str = "Client stakeholder"`
- `load_profile(path) -> OrgProfile`: YAML/JSON; SOP entries that are files are inlined.

*Coverage* — `CoverageArea` (StrEnum) and `COVERAGE_GROUPS`, 14 groups / 62 areas:

| Group | Areas |
|---|---|
| `non_functional_targets` | scale_capacity, latency, availability_slo, cost |
| `foundation` | resource_hierarchy, org_policies, environments, tagging_cost_governance |
| `identity_access` | authentication, authorization, access_control, secrets |
| `edge` | api_gateway, rate_limiting, waf_ddos, cdn |
| `compute_infra` | compute_model, networking, regions_residency |
| `ai_platform` | models, agent_framework, tool_mcp_layer, skill_registry, prompt_model_versioning, ai_evaluation, guardrails |
| `data` | operational_db, analytical_db, vector_db, caching, etl_elt, storage, data_catalog_lineage, backup_retention |
| `integration` | messaging_eventing, api_integration, workflow_orchestration |
| `security_compliance` | encryption, dlp, audit_logging, compliance_mapping |
| `delivery` | ci_cd, versioning, release_strategy, rollback |
| `operations` | monitoring, observability, alerting, incident_management, runbooks, disaster_recovery |
| `quality` | testing_strategy, evaluation |
| `output` | output_delivery |
| `resilience` | timeouts_retries, circuit_breaking, idempotency_dedup, backpressure_queueing, graceful_degradation, quotas_limits, data_consistency, multizone_failover |

*Failure, threats and data*
- `FailureCategory` (StrEnum), exactly these 28 values, from spec §6b:
  - dependencies and infrastructure: `dependency_outage`, `dependency_slowness`, `regional_zonal_outage`, `quota_exhaustion`
  - messaging and workflows: `retry_storm_cascade`, `duplicate_messages`, `out_of_order_messages`, `poison_messages`, `partial_workflow_failure`
  - data: `data_corruption`, `schema_drift`, `data_loss`
  - capacity and cost: `capacity_spike`, `cold_start`, `cost_runaway`
  - secrets and change: `secret_cert_expiry`, `bad_deploy`, `config_drift`, `failed_rollback`
  - AI: `model_provider_outage`, `model_deprecation`, `hallucination`, `prompt_injection`, `unsafe_output`, `evaluation_drift`
  - security and input: `credential_leak`, `data_exfiltration`, `edge_case_inputs`
- `EdgeCase(id, scenario, input_class: Literal["empty","oversized","malformed","multilingual","adversarial","concurrency","boundary","other"], expected_behaviour, record_ids, test)`
- `ResilienceTest(id, kind: Literal["unit","load","chaos","game_day","failover","restore"], target, hypothesis, method, success_criteria, failure_mode_ids)`
- `FailureMode(id, requirement_ids, target, target_kind: Literal["component","connection"], category, trigger, likelihood: Literal["low","medium","high"], blast_radius, detection, mitigation, recovery, test, evidence)`
- `NotApplicable(category, reason)`
- `Threat(id, target, stride: Literal["S","T","R","I","D","E"], description, mitigation, record_ids)`
- `DataClass(name, classification: Literal["public","internal","confidential","restricted"], stores: list[str], flows: list[str])`

*Diagrams and design*
- `DiagramNode(id, label, record_ids: list[str], expands_to: str | None = None, external: bool = False)`
- `DiagramEdge(src, dst, label, protocol: str | None = None)`
- `DiagramView(id, title, kind: Literal["context","overview","flow","deployment","security","sequence","program"], c4_level: Literal["L1","L2","L3"] | None, nodes, edges)`
- `CostEstimate(list_price_monthly_usd: dict[str,float], discounted_monthly_usd: dict[str,float] | None, by_record: dict[str, dict[str, float]], evidence, within_budget: bool | None)`. The top-level dicts are keyed by tier; `by_record` maps record id → tier → monthly list USD.
- `PillarFinding(pillar: Literal["security","reliability","cost","performance","operations","sustainability"], finding, record_ids, severity: Literal["info","warn","high"])`
- `CloudDesign(cloud: Literal["gcp"], records, views, failure_modes, not_applicable, threats, data_classes, edge_cases, resilience_tests)`, with helpers `record(id)` and `records_by_layer()`.
- `AcceptedRisk(id, text, owner, source: Literal["budget","compliance","standards","human_open","signoff_withheld","fmea","unresolved_must"], record_ids, blocking: bool = False, rule: str | None = None)`. A `blocking` risk prevents `status="final"` until it's resolved or covered by an `ExceptionApproval` with the same `rule`. `rule` is the violated control id or guardrail rule (e.g. `banned_service:<name>`); it is set for `compliance` and `unresolved_must` risks.
- `REVIEW_RISK_SOURCES = {"signoff_withheld","unresolved_must","human_open","standards","fmea"}`: risks rebuilt by every board settlement.
- `ExceptionApproval(id, rule, approver, reason, at)`
- `SignOff(stakeholder, stage, status: Literal["signed","withheld"], objection_ids: list[str], at)`

*Review and manifest*
- `Objection(id, raised_by, record_id: str | None, target: str | None, text, evidence, is_human: bool = False, severity: Literal["must","should"] = "should")`
- `Ruling(objection_id, outcome: Literal["upheld","revise","overruled"], reasoning, rebuttal: str | None, dissent: list[str])`
- `RunManifest(models: dict[str,str], prompts: dict[str,str], skills: dict[str,str], standards: dict[str,str], source_maps: dict[str,str], config_hash: str, packages: dict[str,str])`

- [ ] **Step 1: Write the failing tests.**
  - the two-alternative rule, and the `not_needed` exemption;
  - vendor required for third party;
  - `requirement_ids` required;
  - model record without `model_surface` rejected;
  - `len(COVERAGE_GROUPS) == 14` and the area total is 62;
  - `len(FailureCategory) == 28`;
  - profile SOP inlining;
  - frozen models reject mutation.
- [ ] **Steps 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat: core schemas`.

---

### Task 3: Agent runtime seam (runner, budget, model resilience)

**Files:**
- Create: `src/csa/runtime/{runner,budget,attempts}.py`, `src/csa/context.py`, `tests/fakes.py`
- Test: `tests/runtime/test_runner.py`, `test_budget.py`, `test_attempts.py`

**Interfaces — Produces:**
- `class AgentRunner(Protocol): async def run(self, role: str, *, system: str, user: str, schema: type[T], tools: Sequence[BaseTool] = (), messages: list[AnyMessage] | None = None, tier: Literal["reasoning","fast"] = "reasoning") -> T`
- `RunContext` (frozen dataclass in `src/csa/context.py`; defined here so Task 4 can use it). Fields:
  - `settings`, `runner: AgentRunner`, `budget: CallBudget`
  - `tools`, `design_agent_factory`, `library_for`, `skills`, `prompts`, `source_maps`, `critics: list[Callable]`
  - `shared_decisions_for: Callable` (default returns `[]`; Task 19 replaces it)
  - `programs: Any | None = None` (Task 19)

  Fields that later tasks fill are typed as Protocols / `Any`. **RunContext holds no store:** nodes and services get the store at call time via `langgraph.config.get_store()`, so the platform store is used under `langgraph dev` / server. Every service method takes `store` as its first argument.
- `AttemptBudgetMiddleware(settings)`: one custom `wrap_model_call` middleware that **replaces** `ModelRetryMiddleware` and `ModelFallbackMiddleware`.
  - It counts attempts **per model request**, i.e. per `wrap_model_call` invocation: attempt 1 is the primary model; attempt 2, on a transient error (timeout, 429, 5xx), is the first configured fallback, or the primary again if there is none. When both fail, it raises `AllModelsFailed(role, detail)`.
  - An agent's tool loop may make any number of model requests; each one gets this 2-attempt budget.
  - The model timeout comes from `resilience.model_timeout_s`.
- Errors: `AllModelsFailed` and `MalformedModelOutput` (both in `runtime/runner.py`).
- **Run context for middleware:** every caller passes `config={"configurable": {"thread_id", "org_id", "project_id", "run_seq", "role"}}` when invoking `runner.run` or the Deep Agent. Middleware reads these via `get_config()`, never from graph state.
- `LangChainAgentRunner(settings, middleware_factory: Callable[[str], list[AgentMiddleware]])`:
  - Builds `create_agent(model=init_chat_model(model_for(...), timeout=...), tools=tools, response_format=schema, middleware=[AttemptBudgetMiddleware(settings), *middleware_factory(role)])`.
  - **Per `run`:** at most one schema/validation revision. When it still fails, it raises `MalformedModelOutput(role, detail)`.
  - `middleware_factory` is late-bound: it's resolved on each `run` call, so it can close over the `RunContext` built after the runner (see `build_context` in Task 6).
- `CallBudget`: keyed by `thread_id` and `run_seq` (both from the runnable config).
  - Each charge is written to an append-only record `("budget", org_id, thread_id, run_seq)` with a unique key, plus a running total kept in a per-process `asyncio.Lock`-guarded cache.
  - `summary` sums the records with a paginated `search(limit=500)` loop until exhausted. Totals therefore survive resume, and parallel charges never lose updates.
  - `charge(store, org_id, thread_id, run_seq, role, usd: float, calls: int = 1)` raises `BudgetExceeded` past `run_model_call_ceiling` or `run_spend_limit_usd` (both null/high by default; see Task 1). Model usage and paid tool calls (web search, pricing) are both charged.
  - `summary(store, org_id, thread_id, run_seq) -> dict`
  - A new `run_seq` gives a fresh budget, so no reset call is needed.
- `tests/fakes.py`:
  - `FakeAgentRunner(script: dict[str, list[BaseModel | Exception]])`, keyed by role. It records `calls: list[(role, system, user, schema, tool_names)]`.
  - `FakeDesignAgent(files: dict[str,str])` with `ainvoke`.

- [ ] **Step 1:** Run `uv run python -c "from langchain.agents import create_agent; from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware"`.
  - Expected: exit 0. Note the exact `wrap_model_call` signature in the commit.
- [ ] **Step 2: Write the failing tests.**
  - a validation error is revised once per `run`, then `MalformedModelOutput` is raised;
  - the fallback model is used on attempt 2 when the primary times out (fake chat models);
  - **transport-call count:** for a single model request, primary timeout then fallback timeout → exactly 2 transport calls and `AllModelsFailed`;
  - **multi-step agent:** an agent that makes 5 tool steps (6 model requests) succeeds, and each request's failure budget is independent;
  - middleware reads `project_id` / `run_seq` from the runnable config;
  - `CallBudget` raises at the limit, is isolated per thread, survives a new instance on the same store, loses no charges with 20 concurrent `charge` calls, and sums correctly over more than 500 records;
  - the fake runner returns scripted outputs and records tool names.
- [ ] **Steps 3–5:** FAIL → implement → PASS.
- [ ] **Step 6:** Commit `feat: agent runner seam with fallback, retry and run budget`.

---

### Task 4: Hook layer (spec §15b)

**Files:**
- Create: `src/csa/hooks/{policy,evidence,validation,audit,cache,stack}.py`, `config/tool_policy.yaml`
- Test: `tests/hooks/*`

**Interfaces — Consumes:** `Settings.hooks`, `CallBudget`, `Evidence`, `RunContext` (Task 3).

**Roles and default tool policy:**
- `config/csa.yaml` declares `roles:`, the full list of agent roles: framing, ideation, feasibility, gcp_lead, one per coverage group, finops, solution_architect, the 16 stakeholders, devil's advocate, arbiter, refine, document_extractor, requirements_analyst, project_manager.
- `config/tool_policy.yaml` ships a role → allowed-tools table, merged under `hooks.tool_policy`:
  - Every Deep Agent role gets the deepagents built-ins `write_todos`, `ls`, `read_file`, `write_file`, `edit_file`, `glob`, `grep`, and the lead also gets `task`.
  - Every skilled role gets `load_skill`.
  - Grounding tools are granted per role as in Tasks 7, 11, 12 and 14.
  - Critics and stakeholders get read-only tools.
- A test asserts that every role in `roles:` has an entry, and that tools are deny-by-default so each agent sees only its own tools.

**Produces:** LangChain `AgentMiddleware` subclasses using the `wrap_tool_call`, `wrap_model_call`, `before_*` and `after_*` hooks.
- `ToolPolicyMiddleware(role, allowed: set[str], official_hosts: frozenset[str])`: a pre-tool hook.
  - Denies tools that aren't in the role's policy.
  - Denies `fetch_official_page` URLs whose host is off the official/vendor list. This keeps the official/community tiers honest; it isn't a security control.
  - Returns a tool error message; the tool is never executed.
- `EvidenceStampMiddleware`: a post-tool hook.
  - Attaches the canonical source URL, `retrieved_at` and `sha256` to tool results.
  - Appends a ledger entry `("evidence", org_id, project_id)` → `{url, sha256, retrieved_at, tier}` for every fetched or cached result. Cache hits are recorded too.
  - The ledger is per project and persists across runs, so seeded and retained records stay citable.
  - `cited_ok(evidence, store, org_id, project_id) -> bool`: true when the URL is in the ledger or the evidence is `UNVERIFIED`. The citation check runs in `grounding.checks` (Task 7) over records, not in model middleware.
- `OutputValidationMiddleware(validators: list[Callable[[BaseModel], list[str]]])`: a post-model hook for structured outputs (non-Deep-Agent roles). It does not revise by itself: it raises `OutputInvalid(violations)`, which `LangChainAgentRunner.run` treats exactly like a schema error. Schema and validator failures share the runner's **single** revision per `run`; a second failure of either kind raises `MalformedModelOutput`.
- `AuditMiddleware()`: (like every hook, it reaches the store via `get_store()` at call time, since `RunContext` holds none) an append-only JSON audit at `("audit", org_id, thread_id)`, recorded before/after the agent and around each tool call.
- `BudgetMiddleware`: charges `CallBudget` from usage metadata.
- `ToolCacheMiddleware()`: wraps read-only grounding tools (docs search, fetch, price, model catalog, web search, community fetch).
  - Pre-tool: looks up `("cache", tool, sha256(args))`; on a hit within `cache.tool_ttl_s[kind]`, it returns the cached result with its original `retrieved_at`.
  - Post-tool: stores the result.
  - Never wraps write tools.
- `middleware_for(role, ctx) -> list[AgentMiddleware]`, in this order: audit, budget, policy, cache, evidence, validation.

- [ ] **Step 1: Write the failing tests.**
```python
async def test_critic_cannot_call_write_tool(): ...  # tool error, not executed, audit entry
async def test_official_fetch_to_blog_host_is_denied(): ...
async def test_cache_hit_is_recorded_in_evidence_ledger(): ...
def test_every_declared_role_has_a_tool_policy_including_deepagents_builtins(): ...
async def test_cited_ok_false_for_unfetched_url_true_for_ledgered_or_unverified(): ...
async def test_paid_tool_call_is_charged_to_budget(): ...
def test_stack_order(): ...
async def test_cache_hit_skips_tool_and_keeps_original_retrieved_at(): ...
async def test_cache_expires_by_kind_ttl(): ...
```
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: shared hook middleware layer`.

---

### Task 5: Skills library and prompt registry

**Files:**
- Create: `skills/<name>/SKILL.md` (list below), `src/csa/skills/registry.py`, `src/csa/prompts.py`, `src/csa/prompts/*.md`
- Test: `tests/skills/test_registry.py`, `tests/test_prompts.py`

**Interfaces — Produces:**
- Skills, in Agent Skills format (`SKILL.md` with `name` and `description` front-matter; optional `references/` and `templates/`):
  - `requirement-elicitation`
  - `official-source-research`: uses the source map. Steps: (1) docs MCP search with the map's query templates; (2) confirm on the specific official pages; (3) for models, read both the Gemini API/AI Studio page and the Vertex AI page; (4) check release notes for deprecation/retirement; (5) search community blogs and forums for real-world gotchas, patterns and benchmarks; (6) run `verify_claim` for any decision-critical fact taken from a community source. It also lists the evidence kinds per decision type and the quality signals for community posts: author, date, cites official docs, agrees with official docs.
  - `decision-record-writing`
  - `right-sizing`
  - `oss-evaluation`
  - `c4-diagramming`
  - `arc42-document`
  - `togaf-adm`
  - `stride-threat-modelling`
  - `fmea`
  - `slo-error-budgets`
  - `gcp-cost-estimation`
  - `tco-model`
  - `pmbok-planning`
  - `meeting-minutes`
  - `evidence-based-objection`
  - `arbitration`
- `SkillRegistry(settings)`:
  - `skills_for(role) -> list[Path]`: from `skills.assignments`, with the enterprise dir appended; an enterprise skill with the same name wins.
  - `hash(skill) -> str`.
  - Raises `ConfigError` when an assignment names a missing skill.
- `PromptRegistry(dir)`:
  - `get(name) -> Prompt(text, version, sha256)`; every prompt file has `version:` front-matter.
  - `versions() -> dict[str,str]`.
- For roles that aren't Deep Agents:
  - `skills_prompt_section(paths) -> str` gives names and descriptions;
  - a `load_skill(name)` tool provides progressive disclosure.

- [ ] **Step 1:** Confirm how deepagents 0.7.44 `create_deep_agent` takes `skills`, and how subagent dicts declare skills (custom subagents don't inherit them). Record the findings in the commit.
- [ ] **Step 2: Write the failing tests.**
  - every assigned skill exists and parses;
  - an enterprise override wins;
  - a missing skill raises `ConfigError`;
  - every prompt has a version;
  - `load_skill` returns the body only on request.
- [ ] **Steps 3–5:** FAIL → write the skills and implement → PASS.
- [ ] **Step 6:** Commit `feat: skills library and versioned prompts`.

---

### Task 6: Persistence, state, routing and run context

**Files:**
- Create: `src/csa/memory/store.py`, `src/csa/graph/{state,routing}.py`
- Modify: `src/csa/context.py` (adds `build_context`)
- Test: `tests/graph/test_routing.py`, `tests/memory/test_store.py` (integration)

**Interfaces — Produces:**
- `make_store(settings) -> BaseStore` and `make_checkpointer(settings)`, **for the CLI and tests only**:
  - `PostgresStore` with `index={"dims": embedding_dims, "embed": init_embeddings(embedding_model)}` and `setup()`, else `InMemoryStore`;
  - `PostgresSaver` with `setup()`, else `InMemorySaver`.
- Under `langgraph dev` / server, the platform's checkpointer and store are used. `langgraph.json` (Task 17) declares `"store": {"index": {"embed": "<provider:model>", "dims": N}}`, generated from config by `csa config emit-langgraph`. Code always reaches the store through `get_store()`.
- `NS` namespace builders. Every namespace starts with `org_id`; only `cache` is global, because its contents are public grounding results:
  - `profile(org)`, `org_docs(org)`, `project_docs(org, project)`, `versions(org, project)`, `design_summaries(org)`
  - `requirements(org)`, `programs(org)`, `audit(org, thread)`, `budget(org, thread, run_seq)`, `evidence(org, project)`
  - `version_idem(org, project)`, `req_idem(org)`, `standards_changes(org)`, `cache()`

  Other tasks use these builders and never write literal tuples.
- `DesignState(TypedDict, total=False)` keys:
  - Conversation and ids: `messages` (add_messages), `org_id`, `user_id`, `project_id`, `program_id`, `run_seq: int` (incremented by intake and refine; keys every idempotent write of a run), `clarification_round: int`, `requirement`, `profile`, `requirements`
  - Framing and gates: `brief`, `scope`, `approved_decomposition`, `compliance_block`
  - Ideation and feasibility: `approaches`, `approach_record`, `stop_after_ideation`, `complexity`, `feasibility_records`
  - Design and cost: `design`, `rerun_areas`, `start_stage`, `cost`, `pillar_review`, `budget_conflict`, `budget_decision: dict | None`
  - Review: `objections`, `rulings`, `assessments`, `debate_round`, `board_settled`, `human_objections`, `external_round: int`, `pending_rebuttals: list[Ruling]`, `external_review`, `review_gates`, `signoffs: list[SignOff]`
  - Decisions the run must remember: `accepted_risks: list[AcceptedRisk]`, `exceptions: list[ExceptionApproval]`, `profile_overrides: dict`, `intake_result`, `insights: list[DocumentInsight]`, `open_questions: list[str]`
  - Output: `plan`, `minutes`, `version`, `status: Literal["draft","final","incomplete"]`, `error: str | None`, `pending_inputs: list[str]` (file paths), `impacted_by`, `stage_notes`, `package_path`, `manifest`
- Reducers:
  - **append_or_reset** (`append_or_reset(old, new)`): appends a list. A `Reset(items)` value replaces the whole list. Used for `stage_notes`, `accepted_risks`, `exceptions`, `insights` and `open_questions`.
  - **overwrite:** everything else, including `objections`, `rulings`, `signoffs` and `assessments`. Each review round replaces them; a node that adds one sign-off writes `state["signoffs"] + [new]`.
- `refine_reset(state) -> dict`, used by refine:
  - clears `objections`, `rulings`, `assessments`, `signoffs`, `human_objections`, `pending_rebuttals`, `board_settled`, `debate_round`, `external_round`, `budget_conflict`, `budget_decision`, `error`, `stop_after_ideation` and `clarification_round`;
  - `stage_notes` → `Reset([])` and `open_questions` → `Reset([])`;
  - `accepted_risks` → `Reset(kept)`, where `kept` = the `source="compliance"` risks whose `rule` matches an `ExceptionApproval.rule` still in `exceptions`. All others are rebuilt by the new run: budget risks by `cost_review`/`budget_gate` against the new cost, and review-derived ones by the review;
  - every record's `review_status` → `"pending"` and `dissent` → `[]`, so the board re-reviews the whole design.
- `effective_profile(state) -> OrgProfile`: `profile` with `profile_overrides` applied. Every node reads the profile through this.
- `STAGES = ("framing","ideation","feasibility","gcp_design","cost_review","review_board","external_review","planning","composer")`
- `RefinementKind = Literal["question","component_challenge","component_override","constraint_change","requirement_change","continue_after_buy","start_next_project","fork"]`
- `ConstraintDelta(kind: Literal["budget","regions_residency","compliance","banned_services","preferred_services","banned_licenses","sla_rto_rpo","team_skills","other"], changes: dict)`
- `start_stage_for(kind, delta: ConstraintDelta | None = None) -> str | None`:

  | kind / delta | start stage |
  |---|---|
  | `question`, `component_challenge` (answered from records first, per spec §13) | `None` |
  | `component_override` (the architect insists after the answer) | `"gcp_design"` |
  | `constraint_change` with delta `regions_residency` or `compliance` (so `compliance_gate` can fire) | `"framing"` |
  | `constraint_change` with delta `budget`, `banned_*`, `preferred_services`, `sla_rto_rpo`, `team_skills`, `other` | `"gcp_design"` |
  | `continue_after_buy` (the architect wants a build design anyway, spec §10) | `"feasibility"` |
  | `requirement_change`, `start_next_project` | `"framing"` |
  | `fork` | handled by the CLI (Task 17), not routed |

- `next_stage(current, state) -> str`: the canonical successor; `"ideation"` goes to `"composer"` when `stop_after_ideation`.
- `cloud_note(named_clouds) -> str | None`
- `RunContext` (defined in Task 3) holds no store and no per-org or per-run data. `library_for: Callable[[BaseStore, OrgProfile, str], list[StandardsPack]]`. Nodes call `ctx.library_for(get_store(), effective_profile(state), state["org_id"])`; the result is cached per (org, profile hash).
  - `critics` is the full, static list; a critic that doesn't apply to a run (e.g. the program critic with no `program_id`) returns `[]`.
- `build_context(settings, *, runner=None, design_agent_factory=None, ...) -> RunContext`: builds a runner whose late-bound middleware factory closes over the finished ctx. Overrides are for tests.

- [ ] **Step 1: Write the failing tests.**
  - the `start_stage_for` table;
  - `refine_reset` clears every review key (including an old `external_human` sign-off), drops review-derived and budget risks, keeps only compliance risks whose `rule` still has an `ExceptionApproval`, and resets record `review_status` to pending;
  - the `append_or_reset` reducer appends, and replaces on `Reset`;
  - a residency delta starts at framing and a budget delta at gcp_design;
  - `effective_profile` applies overrides;
  - the append reducers accumulate across nodes;
  - `next_stage` follows canonical order, with `planning` before `composer`, and the buy/don't-build skip;
  - `cloud_note` cases;
  - integration: store semantic search finds a put item, and the checkpointer survives a new connection.
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: persistence, design state and stage routing`.

---

### Task 7: Official-source grounding — source maps, clients, tools, freshness

**Files:**
- Create: `src/csa/grounding/{evidence,fetch,gcp_pricing,gcp_models,mcp_tools,oss,source_map,resilient,tools,freshness,checks}.py`, `config/sources/{gcp,aws,azure}.yaml`, `config/vendors.yaml`
- Test: `tests/grounding/*` (plus `live`)

**Interfaces — Produces:**
- **Source map schema:** `config/sources/<cloud>.yaml` has:
  - `roots`: official domains. GCP: `cloud.google.com`, `docs.cloud.google.com`, `developers.google.com`, `ai.google.dev`, `aistudio.google.com`, `deepmind.google`, `cloudbilling.googleapis.com`, `aiplatform.googleapis.com`. AWS and Azure roots per spec §9.
  - `entry_points`: named root URLs per spec §9 table.
  - `areas`: per `CoverageArea`, a list of `SourceEntry(name, url_pattern, holds, tool: Literal["docs_mcp","fetch","pricing_api","model_catalog","oss"], when: list[str], queries: list[str], evidence_kind, max_age_days, surface: str | None)`.
- **GCP `models` area entries:**
  - Vertex model page `https://cloud.google.com/vertex-ai/generative-ai/docs/models/{model_slug}` (surface `vertex_ai`; holds regions, quotas, pricing link, lifecycle);
  - Vertex model versions/lifecycle page;
  - Gemini API models `https://ai.google.dev/gemini-api/docs/models` (surface `gemini_api`; holds capabilities, context, newest releases);
  - AI Studio docs `https://aistudio.google.com/docs/{topic}` (surface `gemini_api`);
  - DeepMind model cards `https://deepmind.google/models/...`;
  - Vertex `publishers.models.list`.
- **Other GCP areas** each map to the relevant pages:
  - product docs `/<product>/docs`, quotas `/<product>/quotas`, pricing `/<product>/pricing`, SLA `/terms/sla`;
  - release notes `/<product>/docs/release-notes` and `/release-notes`;
  - launch stages, locations `/about/locations`;
  - Architecture Center `/architecture` and Framework `/architecture/framework`;
  - security bulletins `/support/bulletins`, compliance `/security/compliance`.
- `SourceMap.load(path)`:
  - `entries_for(area, product=None) -> list[SourceEntry]`
  - `official_hosts() -> frozenset[str]`
  - `required_kinds(record, profile) -> set[EvidenceKind]`:
    - `docs` and `launch_stage` always;
    - `price` if `catalog_ids`;
    - `quota` if `record.layer` is in the `non_functional_targets` or `resilience` groups;
    - `sla` if `record.layer` is in `{availability_slo, multizone_failover, disaster_recovery}`;
    - `region` if `profile.approved_regions` is non-empty;
    - `model` for the `models` area, with both surfaces for a Google model available on both.
  - `version() -> str`
- **Evidence helpers:**
  - `canonical_url(url, strip_params) -> str`: lowercases the host, drops the fragment, and drops listed params including `utm_*`.
  - `is_official(url, source_map) -> bool`
  - `vendor_hosts(vendor, registry) -> frozenset[str]` (an unknown vendor gives an empty set)
  - `make_evidence(claim, url, kind, content, surface=None) -> Evidence`; always canonicalises.
  - `unverified(claim, kind)`
- `fetch_official_page(url, *, client, allowed: frozenset[str]) -> FetchedPage(url, text, sha256, retrieved_at)`. Uses httpx with redirects allowed only to hosts in `allowed`. Raises `DisallowedSourceError`.
- `GcpPricingClient(api_key, client)`:
  - `list_services()`
  - `find_service(display_name) -> dict | None`
  - `list_skus(service_id, region=None)`: v1, paginated, region-filtered; each item has a `source_url`.
- `GcpModelCatalog(client, token_provider)`: `list_publisher_models(publisher)`, with lifecycle where returned.
- `async load_gcp_docs_tools(api_key) -> list[BaseTool]`: the Developer Knowledge MCP.
- `OssClient(client)`:
  - `pypi(name)`: latest version, release date, licence;
  - `github(owner_repo)`: last commit, stars, open issues, licence.
- `with_fallback(primary, fallback, claim, kind) -> GroundedResult`: **exactly 2 transport attempts in total** (2x rule):
  1. the primary, once;
  2. on 408/429/5xx/timeout, the fallback, once (or the primary again when no fallback exists).

  A 404 goes straight to the fallback. It never raises; `UNVERIFIED` when both attempts fail. No other tool-retry layer exists.
- `GroundingTools` and `as_langchain_tools(role) -> list[BaseTool]`. The tools are:
  - `search_gcp_docs`
  - `fetch_official_page`
  - `gcp_price_lookup`
  - `gcp_model_catalog`
  - `oss_project_info`
  - `source_map_lookup(area, product)`: tells the agent exactly which official pages to read for what.
  - `web_search(query)`: via the configured provider. Each result is labelled with its tier (official / vendor / community).
  - `fetch_community_page(url) -> FetchedPage`: any https URL; extracts author and publish date where present.
  - `verify_claim(claim, kind, community_url) -> Evidence`: searches the official sources for the same fact. It returns:
    - official evidence with `corroborated_by` set, when the fact is confirmed;
    - `conflicts_official` evidence, when an official source says otherwise;
    - `community_unverified` evidence, when nothing official is found.
  - `search_documents`: a stub returning `[]` until Task 18 replaces its implementation.
  - `search_standards`: a stub returning `[]` until Task 8 replaces its implementation.
- `classify_tier(url, source_map, vendors) -> Literal["official","vendor","community"]`
- `grounding/checks.py`: the deterministic evidence checks, shared by stages (Tasks 11 and 12) and critics (Task 14):
  - `evidence_defects(record, source_map, profile, settings, *, store, org_id, project_id) -> list[str]`. Flags:
    - missing `required_kinds`;
    - community-only decision-critical facts;
    - community evidence missing author/date or older than `community.max_age_days`;
    - zero evidence;
    - a third-party pick without the GCP alternative;
    - **a citation not in the evidence ledger** (`cited_ok`, Task 4).
  - `model_surface_defects(record, source_map) -> list[str]`
- `is_stale(evidence, settings) -> bool`
- `async revalidate(design, tools, settings) -> tuple[CloudDesign, list[str]]`: re-fetches stale evidence and flags retired/deprecated models and services.
- CLI `csa sources check [--cloud]` (wired in Task 17) link-checks every root, entry point and resolved pattern.

- [ ] **Step 1: Write the failing tests** (respx).
```python
def test_canonical_url_strips_tracking_params():
    u = "https://aistudio.google.com/docs/omni?_gl=1*o3*_up*MQ..&gclid=Cj0K&gbraid=0AAA&utm_source=x"
    assert canonical_url(u, STRIP) == "https://aistudio.google.com/docs/omni"


def test_ai_studio_and_gemini_api_are_official_gcp_sources(gcp_map):
    assert is_official("https://aistudio.google.com/docs/omni", gcp_map)
    assert is_official("https://ai.google.dev/gemini-api/docs/models", gcp_map)
    assert not is_official("https://medium.com/some-post", gcp_map)
    assert classify_tier("https://medium.com/some-post", gcp_map, VENDORS) == "community"


async def test_verify_claim_confirmed_conflicting_and_unconfirmed(): ...  # three outcomes
def test_model_record_requires_both_surfaces_when_available(gcp_map): ...
def test_entries_for_models_include_vertex_and_gemini_api_pages(gcp_map): ...
def test_aws_and_azure_maps_have_roots_and_entry_points(): ...
```
  Also test:
  - pricing pagination and the region filter;
  - the catalog parses lifecycle;
  - the OSS client;
  - fallback → `UNVERIFIED`; at most 2 transport calls on every path (counted with respx);
  - `evidence_defects` flags an uncited URL and passes a ledgered one;
  - stale detection per kind;
  - `revalidate` flags a retired model.
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5 (live):** `CSA_LIVE=1 uv run pytest tests/grounding -m live`. Checks:
  - the MCP exposes `search_documents`;
  - a real Cloud Run SKU list comes back;
  - the Vertex publisher list is non-empty;
  - every source-map root and entry point resolves for all three clouds.
- [ ] **Step 6:** Commit `feat: official-source maps, grounding tools and evidence freshness`.

---

### Task 8: Standards library (guardrails and conformance building blocks)

**Files:**
- Create: `standards/build_packs.py`, `standards/sources.yaml`, `standards/*.yaml` (generated), `standards/enterprise/.gitkeep`, `src/csa/standards/{model,library,guardrails,conformance}.py`
- Test: `tests/standards/*`

**Interfaces — Produces:**
- Models:
  - `SourceDoc(url, retrieved_at, sha256, path, media_type)`
  - `Control(id, title, summary, applies_to, source_url, severity: Literal["must","should"] = "should", check: dict | None)`
  - `StandardsPack(id, name, version, pack_build, scope: Literal["global","enterprise"], owner_role, stages, controls, sources, overrides: list[str] = [])`
- `load_library(settings, profile, store, org_id) -> list[StandardsPack]`:
  - enabled global packs;
  - compliance packs only if listed in `profile.compliance`;
  - enterprise packs from the dir and the store;
  - overrides applied, conflicts logged.
- `guardrails_for(library, *, stage, areas) -> str`: enterprise packs first, `must` before `should`.
- `check_hard_guardrails(record, library, profile, exceptions: list[ExceptionApproval] = []) -> list[str]`:
  - check types: `banned_service`, `banned_license`, `region_in`, `required_area`, `launch_stage_ga`;
  - a `must` deviation is a violation unless an enterprise pack allows it;
  - a violation whose rule matches an `ExceptionApproval.rule` is suppressed, so an approved exception never re-triggers the gate.
- `ControlAssessment(pack_id, control_id, status: Literal["met","partial","gap","not_applicable"], linked_ids, mitigation, accepted_risk_owner, reason)` and `validate_assessment(a) -> list[str]`
- `standards_search_tool(library, store, fetch) -> BaseTool`:
  - semantic search over packs and imported SOPs;
  - deep lookup fetches the official standards page, cached per run.
- `build_packs.py build|refresh [--pack]`:
  - downloads the official PDF/DOCX/HTML from `sources.yaml`;
  - converts with `markitdown`;
  - agent-extracts controls with citations;
  - writes pack YAML;
  - `refresh` compares sha256 and prints changed control ids. It also writes those ids to `NS.standards_changes(org)` under key `pack_id`; `impacted_by_standards(store, org_id) -> list[tuple[project_id, control_ids]]` lists past designs whose conformance cites them. Refine and `csa versions` surface the list as "impacted by standards change" (spec §6c).

- [ ] **Step 1:** Write `standards/sources.yaml` with official URLs per pack (spec §6c). Run `CSA_LIVE=1 uv run python standards/build_packs.py build`.
  - Expected: packs generated, and every `source_url` is on a standards host.
  - The build report lists summary-only (paywalled) packs.
- [ ] **Step 2: Write the failing tests.**
  - compliance packs come only from the profile;
  - enterprise override, with the conflict logged;
  - guardrail ordering;
  - each hard-check type;
  - a `must` deviation is flagged;
  - assessment validation;
  - refresh detects a changed hash and flags the past design that cites the changed control;
  - deep lookup rejects a non-standards host.
- [ ] **Steps 3–5:** FAIL → implement → PASS.
- [ ] **Step 6:** Commit `feat: standards library with design-time guardrails`.

---

### Task 9: Requirement registry and traceability index

**Files:**
- Create: `src/csa/requirements/{model,registry,trace}.py`
- Test: `tests/requirements/test_registry.py`, `test_trace.py`

**Interfaces — Produces:**
- `RequirementRevision(version, text, reason, source, at)`
- `Requirement(id, text, kind: Literal["functional","non_functional"], status: Literal["active","changed","withdrawn"], project_id, program_id, history)`
- `RequirementRegistry(org_id)` (holds no store; every method takes `store` first, per Task 3):
  - `register(store, text, kind, project_id, source, *, idem_key: str) -> Requirement`: ids `REQ-001`… per org.
    - Ids are allocated under a lock: a Postgres advisory lock on `hash(org_id)` with the Postgres store, or an `asyncio.Lock` per org in memory.
    - **Idempotent on `idem_key`** (stored at `NS.req_idem(org)` under key `idem_key`): a repeat with the same key returns the same requirement, whatever the wording.
    - Separately, an active requirement with identical normalised text in the same project is reused;
  - `revise(store, ...)`, `withdraw(store, ...)`, `get(store, id)`;
  - `list(store, project_id=None, program_id=None, status=None)`;
  - `search(store, text, limit)`.
- `TraceIndex.build(design, requirements)`:
  - `why(id) -> list[str]`
  - `touches(req_id) -> dict[str, list[str]]`: `records`, `nodes`, `views`, `failure_modes`, `tests`
  - `orphans() -> list[str]`
  - `impact(changed_req_ids) -> tuple[list[CoverageArea], list[str]]`

- [ ] **Step 1: Write the failing tests.**
  - ids stay sequential under concurrent registers;
  - registering with the same `idem_key` (even reworded) returns the same id;
  - history is append-only;
  - an orphan appears after a withdrawal;
  - the exact impact areas and views for a changed requirement;
  - `why` for a node resolves through its records.
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: requirement registry and traceability index`.

---

### Task 10: Intake, framing and the first pause nodes

**Files:**
- Create: `src/csa/stages/{intake,framing,gates}.py`, prompt `framing.md`
- Test: `tests/stages/test_intake.py`, `test_framing.py`, `test_gates.py`

**Interfaces — Consumes:** `RunContext`, `RequirementRegistry`, `NS.design_summaries`.

**Produces:**
- `intake_node`:
  - derives `requirement` from the latest human message;
  - sets `org_id` / `user_id` per Global Constraints → Identity (POC);
  - owns `project_id`: it keeps the state's existing `project_id`, otherwise creates a new uuid;
  - increments `run_seq`;
  - loads `profile` from `NS.profile(org_id)`;
  - sets the `external_review` / `review_gates` defaults;
  - routes to `refine` when the project already has a package, else to `framing`.
- `framing_node`:
  - runner role `framing`, skill `requirement-elicitation`, guardrails for `framing`;
  - retrieved similar design summaries go in as context ("learn, don't copy");
  - outputs `brief` (including `named_products`, e.g. a named model, so specialists look it up on its official page) and `scope`;
  - does **not** register requirements;
  - appends `cloud_note`;
  - sets `compliance_block` (with `origin="framing"`).
- `register_requirements_node`: a non-LLM node that runs only after all framing gates have passed, right before `ideation`. It registers the brief's requirements with `idem_key = f"{thread_id}:{run_seq}:{index}"`, so replay or re-framing never duplicates them.
- Every pause node validates its resume payload with a pydantic model. An invalid payload re-interrupts with the validation error included; it never raises.
- Routing after framing, in order:
  1. `missing_critical` and `clarification_round < review.max_clarification_rounds` → `ask_missing_facts`. At the cap, the remaining gaps become critical `Assumption`s, shown in the package, and the run continues.
  2. `not scope.fits_one_design` → `decomposition_gate`
  3. `compliance_block` → `compliance_gate`
  4. otherwise → `register_requirements` → `ideation`
- `ask_missing_facts`: `interrupt({"type":"missing_facts","questions":[...]})`. The answer is appended to `requirement`, `clarification_round` is incremented, then the run goes back to `framing`.
- `decomposition_gate`: `interrupt({"type":"decomposition_proposal", ...})`. Resume with `{"decision":"approve"|"edit"|"reject","projects":[...]}` → `approved_decomposition`. On `reject`, the run continues as one design.
- `compliance_gate`: `interrupt({"type":"compliance_conflict", "origin": compliance_block["origin"], ...})`. `compliance_block` carries `origin: Literal["framing","design"]`. Every resume clears `compliance_block`. Resume options:
  - `change_requirement` → back to framing;
  - `approved_exception` → appends `ExceptionApproval(rule, approver, reason)` to `exceptions` (honoured by `check_hard_guardrails` and `profile_critic`), plus `AcceptedRisk(source="compliance", rule=<same rule>)`. It then continues where the block came from: origin `framing` → `register_requirements`; origin `design` → `cost_review`;
  - `stop` → `composer` with `error="stopped at compliance gate"` (`status="incomplete"`).
- `review_gate(stage)` factory: `interrupt({"type":"review_gate","stage":stage})` when the stage is listed in `review_gates`.

- [ ] **Step 1: Write the failing tests** (FakeAgentRunner, `InMemorySaver`).
```python
async def test_missing_facts_pause_does_not_rerun_framing_until_answered(): ...
async def test_aws_named_note_emitted_at_framing(): ...
async def test_named_product_captured_in_brief(): ...  # "using omni-flash-1.2" -> named_products
async def test_oversized_requirement_routes_to_decomposition_gate(): ...
async def test_compliance_block_pauses_and_exception_is_recorded(): ...
async def test_requirements_registered_once_after_gates_even_when_framing_reruns(): ...
async def test_project_id_created_once_and_reused_on_later_turns(): ...
async def test_clarification_capped_then_gaps_become_assumptions(): ...
async def test_invalid_resume_payload_reinterrupts_with_error(): ...
async def test_past_design_summaries_in_framing_prompt(): ...
```
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: intake, framing and pause nodes`.

---

### Task 11: Ideation and feasibility (grounded)

**Files:**
- Create: `src/csa/stages/{ideation,feasibility}.py`, prompts
- Test: `tests/stages/test_ideation.py`, `test_feasibility.py`

**Interfaces — Produces:**
- `ideation_node`:
  - runner role `ideation`;
  - tools: `search_gcp_docs`, `source_map_lookup`, `fetch_official_page`, `oss_project_info`, `search_documents`, `search_standards`;
  - outputs `approaches` and `approach_record`;
  - on `buy` / `dont_build`, sets `stop_after_ideation=True` and adds a note. Otherwise it explicitly sets `stop_after_ideation=False`, and `refine_reset` clears it too.
- `feasibility_node`:
  - runner role `feasibility`, skills `oss-evaluation` and `right-sizing`;
  - outputs `complexity` (criteria in `why`) and `feasibility_records`;
  - OSS alternatives cite `oss` evidence.
- Both run their records through `check_hard_guardrails` and `grounding.checks.evidence_defects` (Task 7) before returning. One revision is allowed, within the 2-attempt rule.

- [ ] **Step 1: Write the failing tests.**
  - the tools match the role's policy;
  - an OSS alternative without `oss` evidence is revised;
  - the buy path sets the stop flag;
  - a banned licence is revised.
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: grounded ideation and feasibility`.

---

### Task 12: GCP design Deep Agent

**Files:**
- Create: `src/csa/cloud/{specialists,gcp_agent,collector}.py`, prompts `gcp_lead.md`, `specialist.md`
- Test: `tests/cloud/*` (plus `live`)

**Interfaces — Consumes:** `RunContext`, `COVERAGE_GROUPS`, `guardrails_for`, `check_hard_guardrails`, `SourceMap`, `middleware_for`, `SkillRegistry`.

**Produces:**
- `specialist_specs(ctx, areas) -> list[dict]`: one subagent per group that touches `areas` (all groups when `None`). Each dict has:
  - `name`, `description`;
  - `system_prompt`: the specialist prompt, plus the group's source-map entries rendered as "read these official pages for these facts", plus guardrails, the effective profile, and program shared decisions. These come from a `shared_decisions_for(state, ctx)` hook that returns `[]` until Task 19 implements it;
  - `tools` and `model` (`model_for(..., group, "fast")`);
  - `skills` (always including `official-source-research`) and `middleware`.
- `default_design_agent_factory(ctx, areas) -> Runnable`:
  - `create_deep_agent(model=model_for(...,"gcp_lead","reasoning"), tools, system_prompt, subagents, skills, middleware)`, compiled with `checkpointer=False`. Each invocation (first pass and re-ask) is a self-contained call that doesn't share the parent thread's checkpoint namespace; the parent node is the unit of durability.
  - The lead model and every subagent model are built with `timeout=resilience.model_timeout_s`.
  - `AttemptBudgetMiddleware` is first in the lead's middleware and in every subagent's middleware.
  - Lead contract: write `/decisions/<record_id>.json`. After specialists finish, and after every re-run over the full merged record set, also write `/diagrams/<view_id>.json`, `/fmea.json`, `/threats.json`, `/data_classes.json`, `/edge_cases.json` and `/resilience_tests.json`.
- `seed_files(design) -> dict[str, str]`: the existing records, views and artifacts as virtual files. They're passed in the Deep Agent's input `files` on a re-run, so the lead regenerates artifacts over the full merged set, not just the re-run areas.
- `collect(files) -> CollectResult(records, views, failure_modes, not_applicable, threats, data_classes, edge_cases, resilience_tests, defects)`
- `precheck(records, ctx, profile) -> list[str]`:
  - hard guardrails;
  - `grounding.checks.evidence_defects` and `model_surface_defects` (Task 7);
  - every decision-critical fact has official/vendor evidence. A fact backed only by `community_unverified` evidence goes back to the agent once, to run `verify_claim`. `conflicts_official` evidence is replaced by the official fact;
  - a preview pick needs a defence;
  - `requirement_ids` known;
  - a model record has `model_surface` and the model evidence.
- `async gcp_design_node(state, *, ctx)`:
  - runs the agent over `rerun_areas`;
  - merges by record id (records of re-run areas that aren't re-emitted are dropped);
  - replaces views, FMEA, threats and data classes from the regenerated files;
  - re-asks once with the defects, within the 2-attempt rule;
  - residual **hard-guardrail violations** never reach the board (spec §6c). They set `compliance_block` with the violations and `origin="design"`, and the node routes to `compliance_gate`, where the human changes the requirement, approves an exception or stops;
  - other residual defects go to `stage_notes` and to the critics;
  - returns `rerun_areas=None` and `start_stage=None` once it has consumed them.

- [ ] **Step 1:** Print `inspect.signature(create_deep_agent)`. Confirm the subagent dict keys (`model`, `skills`, `middleware`) and the `files` shape. Record them in the commit.
- [ ] **Step 2: Write the failing tests** (`FakeDesignAgent`).
```python
def test_one_specialist_per_group_with_fast_model_skills_sources_and_guardrails(): ...
def test_models_specialist_prompt_lists_vertex_and_gemini_api_pages(): ...
def test_rerun_limits_specialists_to_affected_groups(): ...
async def test_merge_by_record_id_keeps_two_databases_in_one_area(): ...
async def test_views_fmea_threats_replaced_after_partial_rerun(): ...
async def test_partial_rerun_seeds_existing_records_into_agent_files(): ...
async def test_residual_hard_violation_routes_to_compliance_gate_not_board(): ...
def test_collector_reads_edge_cases_and_resilience_tests(): ...
async def test_precheck_sends_community_only_limit_back_for_verification(): ...
async def test_community_pattern_in_fmea_is_accepted_without_official_backing(): ...
async def test_precheck_flags_missing_price_and_undefended_preview(): ...
async def test_precheck_flags_model_record_without_model_page_evidence(): ...
def test_collector_reports_malformed_and_single_alternative_records(): ...
```
- [ ] **Steps 3–5:** FAIL → implement → PASS.
- [ ] **Step 6 (live), two requirements:**
  - FAQ chatbot for 200 employees: every group has records, all evidence is official or `UNVERIFIED`, and there is one overview.
  - The spec's video-generation example naming a specific model: the models record cites that model's AI Studio/Gemini API page and its Vertex AI page, and states the surface.
- [ ] **Step 7:** Commit `feat: GCP design deep agent with skilled, source-guided specialists`.

---

### Task 13: Cost review, pillar review and budget gate

**Files:**
- Create: `src/csa/stages/cost_review.py`, `budget_gate` in `gates.py`, prompt
- Test: `tests/stages/test_cost_review.py`

**Interfaces — Produces:**
- `apply_discounts(list_prices, discounts) -> dict`: a service key beats `"*"`.
- `cost_review_node`:
  - role `finops` with `gcp_price_lookup`;
  - computes tiers from `brief.usage_volumes`, at list and discounted prices, plus `by_record` (per record id, per tier);
  - `pillar_review` (role `solution_architect`) covers six pillars;
  - when expected > budget, it first asks for the cheapest viable variant, then sets `budget_conflict={"gap_usd","cheapest_option"}`;
  - doesn't set `budget_conflict` when `budget_decision` already accepts an overrun at or above the current gap, so the board-to-design loops don't pause again.
- `budget_gate`: `interrupt({"type":"budget_infeasible", ...})`. Every resume stores `budget_decision`. Resume options:

  | Resume payload | Effect |
  |---|---|
  | `{"action":"accept_overrun"}` | appends an `AcceptedRisk(source="budget")`; `budget_decision = {"action":"accept_overrun","accepted_gap_usd": budget_conflict["gap_usd"]}`, which `cost_review` compares against the next gap |
  | `{"action":"new_budget","monthly_usd":x}` | `profile_overrides.budget_monthly_usd = x`; `rerun_areas = cost_driving_areas(cost, design)`; `start_stage="gcp_design"` |

  `cost_driving_areas(cost, design) -> list[CoverageArea]`: the layers of the records whose expected-tier monthly cost, sorted from highest down, adds up to ≥80% of the total. `CostEstimate` prices are keyed by record id.
  | `{"action":"reduce_scope","text":...}` | routed to requirement intake (Task 20; before that, framing with the amended text) |

- [ ] **Step 1: Write the failing tests.**
  - discount precedence;
  - a missing price → `UNVERIFIED` and the run continues;
  - six pillars covered;
  - resuming the budget gate doesn't re-run cost;
  - each resume action routes as specified;
  - after an accepted overrun, a second pass through `cost_review` (board loop) doesn't pause again.
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: cost and pillar review with budget gate`.

---

### Task 14: Review board, critics, conformance and the human external stakeholder

**Files:**
- Create: `src/csa/review/{stakeholders,critics,board,external}.py`, prompts `stakeholder.md`, `arbiter.md`
- Test: `tests/review/*`

**Interfaces — Produces:**
- **Stakeholders:**
  - `Stakeholder(key, title, responsibilities, signs_off, relevant_groups, owned_packs, is_human=False)`
  - `AGENT_STAKEHOLDERS`: 16, per spec §10c
  - `human_stakeholder(profile)`: built at run time
  - `RACI`
  - `active_stakeholders(design, brief) -> (list, notes)`
- **Deterministic critics**, each `(state, ctx) -> list[Objection]`:

  | Critic | What it checks |
  |---|---|
  | `coverage_critic` | every coverage area has a decision or a `not_needed` record |
  | `grounding_critic` | wraps `grounding.checks.evidence_defects` (Task 7) |
  | `catalog_critic` | every `catalog_ids` entry exists; the model is not retired or deprecated |
  | `research_completeness_critic` | wraps `required_kinds` and `model_surface_defects` (Task 7) |
  | `profile_critic` | profile rules; objections raised with `severity="must"` |
  | `diagram_critic` | the diagram rules in Global Constraints |
  | `failure_mode_critic` | the FMEA rules in Global Constraints |
  | `traceability_critic` | uses `TraceIndex` |
  | `standards_critic` | control assessments |
  | `right_sizing_critic` | against `config/thresholds.yaml` per complexity class |

  Plus the rest of `ctx.critics`, each returning `[]` when it doesn't apply.
- **LLM roles:**
  - `stakeholder_review(s, state, ctx) -> (objections, assessments)`
  - devil's advocate
  - `arbiter_rule(objections, state, ctx) -> list[Ruling]`
  - `arbiter_rebut(human_objections, state, ctx) -> list[Ruling]`: rebuttals only, never `overruled`.
- **Sign-offs (spec §10c RACI):** `signoffs_for(state, rulings) -> list[SignOff]`.
  - Every accountable stakeholder for each stage per `RACI` gets a sign-off. Examples:
    - the business sponsor for the brief and approach;
    - the enterprise architect for ideation and feasibility;
    - SRE for the FMEA;
    - security for the threat model.
  - The sign-off is `signed` when none of that stakeholder's objections remain unresolved. Otherwise it is `withheld`, and an `AcceptedRisk(source="signoff_withheld")` quoting the objection is appended.
- `review_board_node`, one round, always returning `Command`:
  1. Critics and active stakeholders raise objections. Still-open `human_objections` (from chat or imported documents) are included in every round; the arbiter can only rebut them. The arbiter rules.
  2. `must` and human objections are never `overruled`.
  3. On any `revise` with `debate_round < max_debate_rounds` → `Command(goto="gcp_design", update={"rerun_areas": ..., "debate_round": debate_round + 1, "board_settled": False})`.
  4. Otherwise (none to revise, or the limit is reached): unresolved agent disputes → `arbiter_ruled` plus dissent verbatim.
     - Every unresolved `must` objection (from the profile, enterprise rules or standards critics) also becomes `AcceptedRisk(source="unresolved_must", blocking=True)` quoting the objection. A banned or non-compliant pick can therefore never ship silently, and `final` is blocked until it's fixed or covered by an `ExceptionApproval`.
     - Then `Command(goto="external_rebut" if open human objections else "external_review", update={"board_settled": True, "signoffs": signoffs_for(...), "accepted_risks": Reset([r for r in state["accepted_risks"] if r.source not in REVIEW_RISK_SOURCES] + new_review_risks)})`. Review-derived risks are rebuilt on each settlement, never appended, so repeated board passes (after external re-runs) don't duplicate them.
- `external_review_node`, a pause node that only reads state:
  - `goto planning` when `external_review` is False.
  - `interrupt({"type":"external_stakeholder_review","title","summary","open","rebuttals": pending_rebuttals})`.
  - Resume options:
    - `{"decision":"approve"}`
    - `{"decision":"object","items":[{record_id|target, text}]}`
    - `{"decision":"accept_rebuttal","ids":[...]}`
    - `{"decision":"reject_rebuttal","ids":[...]}`
    - `{"decision":"dismiss","ids":[...]}`: the human withdraws objections, e.g. imported concerns they don't share (spec §13a).
  - It routes without calling a model:

    | Resume | Next step |
    |---|---|
    | approve | closes **all** open human objections (accepting their rebuttals), then writes `signoffs = state["signoffs"] + [SignOff("external_human","final","signed")]` → `planning` |
    | dismiss | removes those objections → back to `external_review`, or `planning` if nothing remains |
    | object | store `human_objections` → `external_rebut` |
    | accept_rebuttal | close those objections → back to `external_review` (or `planning` if nothing remains) |
    | reject_rebuttal with `external_round < max_external_rounds` | `Command(goto="gcp_design", update={"rerun_areas": objection_areas(...), "external_round": external_round + 1, "pending_rebuttals": [], "debate_round": 0, "board_settled": False})`. `objection_areas` takes the record's `layer` for record-targeted objections; for target-only objections (a diagram node or edge, the FMEA, cost) it takes the layers of the records that the target maps to via `TraceIndex`, or all areas when nothing maps |
    | reject_rebuttal at the limit | mark `human_open` → `planning` |

    After a human-driven design re-run, the board reviews again with its fresh `debate_round=0`, then the flow returns here. The total number of loops is bounded by `max_external_rounds × (max_debate_rounds + 1)`.
- `external_rebut_node`: calls `arbiter_rebut` for every **open** human objection, writes `pending_rebuttals`, then goes to `external_review`. The human sees every rebuttal before deciding.
  - It covers both new objections and ones still open after a design re-run. For the latter, each rebuttal states what was revised in response.
- Routing after the board settles: open human objections → `external_rebut`; otherwise → `external_review`.

- [ ] **Step 1: Write the failing tests.**
  - roster of 16 plus the runtime human seat;
  - each critic with one positive and one negative case, including:
    - a quota claim backed only by a Medium post (objected);
    - the same claim corroborated officially (passes);
    - a model record missing the Gemini API or Vertex page;
  - a banned service can't be overruled;
  - a human objection can't be overruled;
  - `accept_rebuttal` closes the objection;
  - the human sees the rebuttal before any re-run: object → `external_rebut` → `external_review` interrupt contains the rebuttal;
  - `reject_rebuttal` re-runs design, then the board, then returns to the human; the loop ends at `max_external_rounds` with `human_open`;
  - `debate_round` increments on each board revise loop, and the board ends at the limit;
  - two board settlements (around a `reject_rebuttal` re-run) leave exactly one copy of each review-derived risk, and keep budget/compliance risks;
  - a withheld agent sign-off becomes an accepted risk that quotes the objection;
  - an unresolved banned-service objection at the round limit becomes a blocking risk, and `final` is refused;
  - `approve` keeps the agent sign-offs (appends, doesn't overwrite);
  - `reject_rebuttal` resets `debate_round` and `board_settled`;
  - after a human-driven re-run, open objections are re-rebutted, showing what was revised; `approve` closes all of them; `dismiss` removes them;
  - an imported concern reaches the board and the human, and survives a refine until dismissed;
  - an approved exception isn't re-flagged on the next design pass; after an exception the run continues to `cost_review` (design origin) or `register_requirements` (framing origin); `stop` gives `incomplete`;
  - the business sponsor signs the brief and the SRE signs the FMEA, per RACI;
  - resuming external review doesn't re-run the board, and the external review node never calls a model;
  - dissent is kept at the round limit;
  - an open human objection blocks sign-off;
  - the AI lead is inactive without AI scope;
  - every critic in `ctx.critics` is invoked; non-applicable ones return `[]`.
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: review board with critics, conformance and external stakeholder`.

---

### Task 15: Planning and meeting minutes

**Files:**
- Create: `src/csa/stages/planning.py`, `src/csa/deliverables/minutes.py`, prompts
- Test: `tests/stages/test_planning.py`, `tests/deliverables/test_minutes.py`

**Interfaces — Produces:**
- `ProjectPlan(effort_person_weeks, team, milestones, schedule_weeks, tco, risks, rollout_phases, assumptions, requirement_ids)`
- `planning_node`:
  - roles `project_manager` and `finops`, skills `pmbok-planning` and `tco-model`;
  - `tco["total_list"] = build + tco_years × 12 × expected monthly list`, also computed at discounted prices;
  - risks merge high-likelihood FMEA items, accepted risks, `human_open` items and gaps.
- `write_minutes(state) -> str`: attendees, agenda, discussion, decisions, dissent, and actions with owners.

- [ ] **Step 1: Write the failing tests.**
  - the TCO formula;
  - risks include `human_open` items and an accepted overrun;
  - the minutes contain every ruling and dissent, and an owner per action.
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: project plan, TCO and review minutes`.

---

### Task 16: Composer, deliverables, versions and exports

**Files:**
- Create: `src/csa/stages/composer.py`, `src/csa/deliverables/{mermaid,drawio,render,export,package}.py`, `src/csa/memory/versions.py`
- Test: `tests/deliverables/*`, `tests/memory/test_versions.py`

**Interfaces — Produces:**
- Diagram output:
  - `to_mermaid(view) -> str`
  - `to_drawio(views) -> str`: one page per view, overview first, page links.
  - `render_views(views, out_dir) -> list[Path]`: PNG and SVG via `diagrams` with GCP icons. When graphviz is missing, it adds a note and doesn't fail.
- `write_package(state, out_dir) -> Path`. The arc42 `design.md` contains:
  - brief and requirements; constraints and standards;
  - context (C4 L1); solution strategy, including **approaches considered, the ideation and feasibility study, complexity class and the managed-vs-OSS comparison**;
  - the layered stack table over every `CoverageArea`, plus the component index;
  - runtime/deployment views;
  - security and threat model, data classes, resilience, FMEA, the edge-case catalog, and the resilience test plan (chaos experiments, game days, failover and restore tests);
  - ADRs;
  - pillar review and conformance; risks; plan and TCO;
  - **sources consulted** (official page list per record);
  - glossary; notes, including `UNVERIFIED` items.

  Alongside `design.md`, the package holds:
  - `diagrams/*` (`.mmd`, `.drawio`, `.png`, `.svg`)
  - `decisions.json`, `traceability.md`, `conformance.md`
  - `project_plan.md`, `minutes.md`, `requirement_changes.md`
  - `manifest.json`
- `export_package(path, settings) -> list[Path]`: DOCX and HTML via `pypandoc_binary`; PDF only if an engine is configured.
- Versions:
  - `DesignVersion(version, created_at, trigger, change_summary, changed_record_ids, package_path, status, manifest)`
  - `record_diff(old, new)`
  - `save_version(store, org_id, project_id, v, run_key) -> DesignVersion`: idempotent on `run_key = f"{thread_id}:{run_seq}"` (stored at `NS.version_idem(org_id, project_id)` under key `run_key`). If composer is replayed after a crash, it returns the version already saved instead of creating v(n+1).
  - `list_versions`
- `composer_node`:
  - first looks up `run_key`; only when it's new does it allocate `n`. It then writes to `<output_dir>/<project_id>/v<n>/`, overwriting files in place on replay;
  - writes the `RunManifest`, including source-map versions;
  - `status`:
    - `"incomplete"` when `error` is set (a partial package carrying the error);
    - `"final"` only with a signed `external_human` sign-off, no `human_open`, and no `blocking` accepted risk unless that risk's rule is covered by an `ExceptionApproval`;
    - otherwise `"draft"`;
  - stores the design summary (an upsert keyed by project + version);
  - posts the chat summary, which includes the run spend and call count from `CallBudget.summary` and the next planned program project, if there is one.
- Composer handles `error` set by the error edge (wired in Task 17) by writing a partial package.

- [ ] **Step 1: Write the failing tests.**
  - drawio pages per view;
  - the component index;
  - every area and every FMEA row present;
  - sources consulted listed per record;
  - conformance pack builds;
  - the manifest is complete;
  - `final` only after sign-off;
  - `incomplete` when `error` is set;
  - replaying composer with the same run key creates no new version;
  - the chat summary shows spend;
  - a refine produces a new draft;
  - the diff lists changed ids;
  - DOCX produced;
  - missing graphviz gives a note.
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: composer, versioned packages and exports`.

---

### Task 17: Graph assembly, refinement agent, progress streaming, CLI

**Files:**
- Create: `src/csa/graph/build.py`, `src/csa/stages/refine.py`, `src/csa/cli.py`, `langgraph.json`
- Test: `tests/graph/test_end_to_end_fake.py`, `test_refine.py`, `test_progress.py`, `test_resume_postgres.py` (integration)

**Interfaces — Produces:**
- `build_graph(ctx, *, checkpointer, store) -> CompiledStateGraph`:
  - Nodes: `intake`, `refine`, `framing`, `ask_missing_facts`, `decomposition_gate`, `compliance_gate`, `register_requirements`, `ideation`, `feasibility`, `gcp_design`, `cost_review`, `budget_gate`, `review_board`, `external_rebut`, `external_review`, `planning`, `composer`.
  - `requirement_placement` is added in Task 20; between `intake`/`refine` and `framing`.
  - `review_gate_<stage>` nodes sit on the edge leaving `framing` (after its gates), `ideation`, `feasibility`, `cost_review` and `planning`. Each passes straight through unless its stage is in `review_gates`.
  - Each node emits `get_stream_writer()({"stage","status","detail"})`.
  - End conditions: `composer` → END, and `refine` with `question` / `component_challenge` → END.
  - Loops are bounded:
    - board ↔ design by `max_debate_rounds`;
    - human ↔ design by `max_external_rounds`;
    - `ask_missing_facts` ↔ framing by `max_clarification_rounds`.
- `refine_node`:
  - runner role `refine` with `SummarizationMiddleware(trigger=("tokens", N), keep=("messages", M))`;
  - classifies the message into a `RefinementKind`;
  - `question` / `component_challenge` → answered from records, `TraceIndex.why`, versions and the evidence URLs, then ends. When the architect insists in a later message, it's classified as `component_override`;
  - **every other kind** (`component_override`, `constraint_change`, `requirement_change`, `continue_after_buy`, `start_next_project`) first takes the common path:
    1. `revalidate`;
    2. `refine_reset(state)`;
    3. increment `run_seq` (fresh budget, fresh idempotency keys, so composer saves a new version);
    4. `status="draft"`;
    5. re-queue still-open imported human objections (see Task 18).

    Then it applies its kind-specific update:
    - `constraint_change` → extracts a typed `ConstraintDelta` (structured output) and merges `delta.changes` into `profile_overrides`, so specialists see the new value via `effective_profile`. The start stage comes from `start_stage_for(kind, delta)`. For a `budget` delta, `rerun_areas = cost_driving_areas(state["cost"], state["design"])`;
    - `component_override` → `rerun_areas` = the challenged record's layer;
    - `requirement_change` → `rerun_areas` from `TraceIndex.impact`;
    - `continue_after_buy` → `stop_after_ideation=False`, `approach_record=None`, `approaches=[a for a in approaches if a.kind=="build"]`, start at `feasibility`. Ideation's build approach is used; if there is none, it starts at `ideation` with "build only" in the prompt;
    - `start_next_project` (Task 19) → the next planned program project gets a new `project_id` and runs framing with that project's scope.

    Finally it sets `start_stage` and routes.
- **Error edge:** `build_graph` wraps every node in `guarded(node)`:
  - it catches `BudgetExceeded`, `AllModelsFailed` and `MalformedModelOutput` (after its one revision), sets `error`, and returns `Command(goto="composer")`;
  - it **re-raises `GraphBubbleUp`** (which includes `GraphInterrupt`) and every other LangGraph control-flow exception unchanged, so pauses keep working;
  - `composer` itself is wrapped differently: on those errors it writes a minimal package with `status="incomplete"` and goes to END, never back to `composer`, so an error inside composer can't loop. Composer makes no budget-charged calls after `error` is set.
- `make_graph()`. `langgraph.json`: `{"graphs":{"csa":"./src/csa/graph/build.py:make_graph"},"store":{"index":{"embed":"<from config>","dims":<from config>}}}`, generated by `csa config emit-langgraph`.
- CLI `csa`:
  - `sources check`, `versions --project`, `profile set --org FILE`;
  - `fork --thread T --checkpoint C [--set key=value]`: creates a "what if" variant from a checkpoint via `graph.update_state` on a new thread, and leaves the original untouched (spec §10, §13a).

- [ ] **Step 1: Write the failing tests.**
```python
async def test_end_to_end_with_fakes_produces_versioned_package(tmp_path): ...
async def test_buy_decision_skips_cloud_design(): ...
async def test_budget_refinement_runs_from_design_in_canonical_order():
    # executed = streamed node names filtered to STAGES plus intake/refine (pass-through review_gate_* nodes excluded)
    assert executed == [
        "intake",
        "refine",
        "gcp_design",
        "cost_review",
        "review_board",
        "external_review",
        "planning",
        "composer",
    ]


async def test_why_question_answered_with_sources_without_rerun(): ...
async def test_component_challenge_answered_first_then_override_reruns(): ...
async def test_refine_clears_old_signoff_so_reopened_design_is_draft_until_reviewed(): ...
async def test_budget_exceeded_ends_with_incomplete_package(): ...
async def test_guarded_node_reraises_interrupts(): ...
async def test_error_inside_composer_ends_incomplete_without_looping(): ...
async def test_constraint_change_halves_budget_and_specialists_see_new_value(): ...
async def test_residency_change_restarts_at_framing_and_can_hit_compliance_gate(): ...
async def test_continue_after_buy_runs_feasibility_and_design_and_saves_new_version(): ...
async def test_every_rerun_kind_takes_common_reset_path_and_increments_run_seq(): ...
async def test_budget_constraint_reruns_only_cost_driving_areas(): ...
async def test_reopened_design_drops_old_review_risks_and_rereviews_all_records(): ...
async def test_realistic_complex_fake_run_stays_under_call_ceiling(): ...
async def test_fork_creates_variant_thread_and_keeps_original(): ...
async def test_stale_prices_revalidated_on_reopen(): ...
async def test_progress_events_streamed_per_stage(): ...
async def test_review_gate_pauses_after_framing_when_enabled(): ...
async def test_resume_after_process_restart_from_postgres(): ...  # integration
```
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5 (manual):** Run `uv run langgraph dev` plus Agent Chat UI with the spec's video-generation example. Check that:
  - progress streams;
  - the model record cites the model's official pages;
  - external review appears, and an objection loops back;
  - the package and DOCX are written;
  - "why not Cloud SQL?" is answered with its sources.
- [ ] **Step 6:** Commit `feat: graph assembly, refinement agent and progress streaming`.

---

### Task 18: Document import, retention and purge

**Files:**
- Create: `src/csa/memory/{documents,retention}.py`, prompt `extract_document.md`
- Modify: `refine.py`, `review/board.py`, `grounding/tools.py`, `cli.py`
- Test: `tests/memory/test_documents.py`, `test_retention.py`

**Interfaces — Produces:**
- `convert_to_text(path, settings) -> str`. Raises `DocumentRejected` on a disallowed type or size.
- `DocumentInsight(kind: Literal["constraint","requirement_change","stakeholder_decision","stakeholder_concern","open_question"], text, quote, source, location, raised_by)`
- `import_document(store, *, org_id, project_id, path, scope, ctx) -> list[DocumentInsight]`:
  - convert, chunk (~1,500 tokens, 200 overlap), index with `retain_until`;
  - extract with runner role `document_extractor`;
  - an insight whose `quote` isn't a verbatim substring of the converted text is dropped and logged.
- Refine routing of insights:

  | Insight | Becomes |
  |---|---|
  | constraint | `constraint_change` |
  | requirement_change | requirement intake (Task 20; before that, `requirement_change`) |
  | stakeholder_concern | `Objection(is_human=True, raised_by=raised_by or "imported:"+source)`, added to `human_objections` **after** `refine_reset`. The board includes it each round, and `external_rebut` shows the human the rebuttal. It stays open until the human accepts, approves or dismisses it. Open imported objections are kept across refines (re-queued in step 5 of refine's common path). |
  | stakeholder_decision | a constraint |
  | open_question | appended to `open_questions` and asked in chat |

  All insights are appended to state `insights`. Insights are de-duplicated by (source, quote), so re-importing a document adds nothing new.

- `purge_expired(store, now)`, `purge_document(store, doc_id)`
- CLI: `csa import --org --project [--scope] FILES`, `csa purge [--expired | --doc ID]`

- [ ] **Step 1:** Verify whether Agent Chat UI sends file attachments as content blocks; record the result in the commit. If it doesn't, `csa import` is the path.
- [ ] **Step 2: Write the failing tests.**
  - rejected type and size;
  - a fabricated quote is dropped;
  - a concern becomes an un-overrulable objection;
  - an SOP constraint triggers a design re-run;
  - purge removes chunks and index entries.
- [ ] **Steps 3–5:** FAIL → implement → PASS.
- [ ] **Step 6:** Commit `feat: document import with provenance, retention and purge`.

---

### Task 19: Programs — larger plans, shared decisions, impact

**Files:**
- Create: `src/csa/program/{model,service}.py`; critic added in `review/critics.py`
- Modify: `gates.py`, `cloud/specialists.py`, `stages/composer.py`, `cli.py`
- Test: `tests/program/*`

**Interfaces — Produces:**
- Models:
  - `SharedDecision(id, record, owner_project_id)`
  - `Interface(id, provider_project_id, consumer_project_id, description, contract)`
  - `ProgramProject(project_id, title, scope, status: Literal["planned","designing","draft","final","impacted"], depends_on, latest_version)`
  - `Program(id, org_id, goal, projects, shared_decisions, interfaces)`
- `ProgramService(org_id)` (holds no store; every method takes `store` first): `create`, `add_project`, `remove_project`, `promote_shared_decision`, `set_interface`, `mark_impacted(store, program_id, changed_ids) -> list[tuple[str,str]]`, `get`
- An approved decomposition creates a program with its projects in dependency order; the run continues with the first project.
- `program_consistency_critic`: always in `ctx.critics`, and returns `[]` when `program_id` is None. Also replaces the Task 12 `shared_decisions_for` stub with the real lookup. It objects to:
  - a contradicted shared decision without a deviation record;
  - an interface without a diagram edge.

  Deviations need `enterprise_architect` sign-off.
- Composer:
  - promotes shared decisions;
  - calls `mark_impacted`, with reasons in chat;
  - writes `program.md` and a `program` view.
- CLI: `csa program create|show|add-project|remove-project`

- [ ] **Step 1: Write the failing tests.**
  - ordered projects;
  - a contradiction is objected to;
  - a missing interface edge is objected to;
  - an identity change flags dependents;
  - removing a project flags its consumers;
  - a standalone project has no program overhead;
  - `start_next_project` in refine frames the next planned program project with a new `project_id`.
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: programs with shared decisions and impact tracking`.

---

### Task 20: Requirement intake classification and placement

**Files:**
- Create: `src/csa/requirements/intake.py`, `requirement_placement` in `gates.py`, prompt `intake.md`
- Modify: `src/csa/stages/intake.py`, `src/csa/stages/refine.py`, `src/csa/memory/documents.py`, `src/csa/review/critics.py`, `src/csa/stages/gates.py` (`budget_gate` `reduce_scope` now goes to intake)
- Intake result is stored in state `intake_result`. Requirement changes from refine, from documents and from `reduce_scope` all go through `classify_intake`; none re-register directly.
- Test: `tests/requirements/test_intake.py`

**Interfaces — Produces:**
- `Relationship = Literal["independent","extends","depends_on","depended_on_by","overlaps","duplicates","conflicts"]`
- `IntakeResult(requirement_text, related, placement: Literal["new_project","existing_project","program_member"], target_project_id, target_program_id, rationale)`
- `classify_intake(text, registry, ctx) -> IntakeResult`: role `requirements_analyst`.
- `requirement_placement` pause node: `interrupt({"type":"requirement_placement", ...})`. Conflicts always appear with both texts.
- `apply_intake(result, decision, registry, programs) -> list[str]`. A change then flows:
  1. registry
  2. `TraceIndex.impact`
  3. `rerun_areas`
  4. canonical rerun
  5. `mark_impacted`

- [ ] **Step 1: Write the failing tests.**
  - independent → a new project;
  - dependent → a program member with an interface;
  - a conflict always pauses, showing both texts;
  - a change reruns only its traced areas;
  - a withdrawal leaves orphans that are flagged.
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: requirement intake classification and placement`.

---

### Task 21: (Deferred: post-POC) Access control

Not built in the POC; see "Deferred: post-POC" at the end. The task number is kept so later task numbers don't shift.

---

### Task 22: Observability

**Files:**
- Create: `src/csa/observability.py`
- Test: `tests/test_observability.py`

**Interfaces — Produces:**
- `tracing_callbacks(settings) -> list`:
  - Langfuse only when all `LANGFUSE_*` are set;
  - LangSmith only with `LANGSMITH_TRACING=true`.
- JSON logs to stdout: `event`, `thread_id`, `stage`, `role`, `latency_ms`, `error`.
- `run_summary(state) -> dict`: spend, calls by role, stage durations, `UNVERIFIED` count, and the evidence count per tier with the community-verification outcomes.

- [ ] **Steps 1–4:** Write tests (no tracing by default; Langfuse when configured; summary fields) → FAIL → implement → PASS.
- [ ] **Step 5:** Commit `feat: observability and run summary`.

---

### Task 23: Agent-built golden set, evaluation harness, eval CI

**Files:**
- Create: `evals/{build_golden,run_eval,checks}.py`, `.github/workflows/eval.yml`
- Test: `tests/evals/test_checks.py`

**Interfaces — Produces:**
- `build_golden.py --count 15`:
  - built from the Google Cloud Architecture Center via the docs MCP;
  - each case is `{requirement, complexity, reference_url, reference_services, reference_failure_modes}`;
  - includes ≥1 simple-cheap case and ≥1 complex case.
- `checks.py`:
  - `check_coverage`, `check_alternatives`
  - `check_sources`: every decision-critical fact is official or vendor, or explicitly flagged unverified
  - `check_models_exist`, `check_model_surfaces`
  - `check_right_sizing`, `check_fmea`, `check_diagrams`, `check_traceability`, `check_conformance`
  - `fmea_recall(...) -> float`
  - `check_answer_consistency(graph, thread, questions) -> float`: asks the same "why not X?" twice across turns (with an unrelated turn between); the answers must name the same reasons and records (spec §15).
  - `check_profile_violations_flagged(design, profile) -> bool`: an eval case with a deliberately conflicting profile must produce `must` objections, never a silent pass.
- `run_eval.py`:
  - runs with external review off;
  - writes `evals/report.md` and JSON;
  - exits non-zero when a score falls more than the tolerance below `evals/baseline.json`.
- `eval.yml`: manual and nightly runs.

- [ ] **Steps 1–4:** Tests per check (one pass and one fail case) → FAIL → implement → PASS.
- [ ] **Step 5 (live):** Build the set, run it, and commit `evals/baseline.json`.
- [ ] **Step 6:** Commit `feat: golden set, evaluation harness and eval regression CI`.

---

### Task 24: Fault-injection suite (system resilience, spec §15a)

**Files:**
- Create: `tests/resilience/test_fault_injection.py`

- [ ] **Step 1: Write the tests.**
  - a primary model timeout → fallback;
  - all models down → the run ends cleanly with a partial package marked incomplete;
  - malformed output → one retry, then flagged;
  - the docs MCP down → fetch → `UNVERIFIED`;
  - pricing 503 → retry → `UNVERIFIED`;
  - the run budget stops a runaway debate;
  - a `BudgetExceeded` raised inside a subagent `task` propagates to the node and ends the run as `incomplete` (it is not swallowed as a tool error);
  - a blog that contradicts the official docs → the official fact wins and the conflict is noted;
  - kill between `cost_review` and `review_board` → the run resumes at `review_board` (integration);
  - Postgres restarted mid-run → the current node fails, the run resumes from the last checkpoint once the DB is back, with no duplicate requirement or version (integration);
  - with fakes (deterministic model outputs), every node re-executed with the same input state yields the same update and no duplicate store writes.
- [ ] **Step 2:** Run `uv run pytest tests/resilience -v`. Fix any failure in the owning module, not in the test.
- [ ] **Step 3:** Commit `test: fault-injection suite for system resilience`.

---

### Task 25: README and runbook

**Files:**
- Create: `README.md`

- [ ] **Step 1:** Document:
  - Setup: `uv sync`, `.env.example`, Postgres+pgvector, graphviz, `langgraph dev` plus Agent Chat UI (local, single-user POC).
  - Configuration: the `config/csa.yaml` reference and the org profile format.
  - Extending: skills (adding enterprise skills); standards packs (build/refresh); the **source maps** (how to add official pages per cloud and area; `csa sources check`).
  - Review: the external-stakeholder review, and the pause types with their resume options.
  - Lifecycle: refinement, imports, retention/purge, versions and sign-off; requirements and programs CLIs; forking from checkpoints.
  - Quality: tests, CI and evals.
  - Stage-1 limits.
- [ ] **Step 2:** From a clean clone: `uv sync && uv run pytest -m "not live and not integration"`.
  - Expected: PASS.
- [ ] **Step 3:** Commit `docs: setup, configuration and runbook`.

---

## Deferred: post-POC

Security is out of scope for this POC (user decision, 2026-12-04). These are the items it leaves for a later plan:

- **Auth:** OIDC/token authentication via `langgraph.json` `auth` (`@auth.authenticate`, `@auth.on`); thread ownership checks; store reads filtered by the caller's identity (formerly Task 21).
- **Multi-org isolation:** derive `org_id` from the authenticated identity, never from config or `configurable`.
- **SSRF guard for fetch tools:** resolve DNS before connecting; block private, CGNAT, ULA, link-local and metadata addresses; re-check every redirect hop.
- **PII masking:** a reversible MaskMap applied before model calls, kept out of verbatim-quote checks.
- **Prompt-injection defence:** scan fetched pages and imported documents, and wrap untrusted content in nonce-delimited blocks.
- **Security tests:** one per item above, plus negative tests for the auth handlers.
