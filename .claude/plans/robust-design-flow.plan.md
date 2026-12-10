# Plan: Robust, reliable design flow

**Branch**: `feat/diagram-docx-quality` (worktree `diagram-quality`)
**Complexity**: Large, in 4 phases. Each phase is shippable on its own and ends green (tests, mypy, ruff).

## Summary
The graph's control flow is sound: every loop is bounded and a failure still produces a package.
The weak spots are in the design stage and in re-entry:
- `cloud_design` loses its work at its deadline.
- Architecture problems surface only after the full design.
- Specialists design without a shared outline.
- Re-entry paths leave stale state behind.
- Agent-driven research makes runs costly and unrepeatable.

This plan fixes them in order of robustness gained per unit of effort. It finishes with the
10–15-call smart pipeline.

## Targets (checked by the eval live run at the end of each phase)
| Metric | Today (smart) | Target |
|---|---|---|
| Eval cases ending without a design | 1 of 3 | 0 |
| Model calls per case | ~430 | ≤ 15 (phase 3) |
| Eval wall time | 70 min, then quota out | 30–45 min |
| Eval score | baseline from `evals/report.json` | ≥ baseline |
| Re-entry paths with a state-reset test | 0 | all back-edges |

## Patterns to mirror
| Category | Source | Pattern |
|---|---|---|
| Stage guard / deadline | `src/csa/graph/build.py` `guarded`, `_within_deadline` | Run-ending error goes to the composer with `error` and `failed_stage` |
| Soft deadline, keep work | `src/csa/cloud/design_agent.py` `_Deadline`, `_revision_kept`, `_routed` | Past a soft cap, keep what exists and route through the compliance gate |
| Persisted partial work | `src/csa/runtime/stage_cache.py` `IntermediateFilesMiddleware` | Every `/decisions/*` write already reaches the store and disk |
| Routing | `src/csa/graph/routing.py` `next_stage`, `start_stage_for`; `build.py` `DESTINATIONS`, `ROUTES` | Declared destinations per node |
| Mode overlays | `config/modes/smart.yaml` over `config/csa.yaml`; settings in `src/csa/config.py` | Smart-only switches default off, so deep mode is unchanged |
| Tests | `tests/cloud/test_node.py` (scripted agents), `tests/test_config.py` (smart vs deep) | Fakes for agents, real graph wiring |

## Phase 1: Never lose a design (reliability, small)

### Task 1.1: Keep finished specialist records at the deadline
- **Action**: Give `cloud_design` a soft deadline below its hard stage cap. Use a new
  `resilience.design_salvage_s` setting, with smart at 1000 s against the 1200 s cap.
  - Past the soft deadline, cancel the agent.
  - Build the design from the records `IntermediateFilesMiddleware` already persisted.
  - Mark each missing area as a gap.
  - Route the result through `_routed`, which applies the compliance gate and then cost review.
  - Only when no record exists does it still go to the composer.
- **Mirror**: `_revision_kept` and `_Deadline` in `design_agent.py`.
- **Validate**: A test with two fast specialists and one that never finishes. The design has
  2 groups of records and 1 gap, and routing reaches `cost_review`, not `composer`.

### Task 1.2: One rule for re-entry state
- **Action**: In `routing.py`, declare the state keys each stage produces (`STAGE_OUTPUTS`).
  Add `reset_from(stage, state)`, which clears the outputs of that stage and every later stage.
  Use it at every back-edge:
  - `refine` (`start_stage`)
  - `requirement_placement`
  - `compliance_gate` (`change_requirement`)
  - `budget_gate` (`new_budget`, `reduce_scope`)
  - `review_board` and `external_review` (back to `cloud_design`)

  This fixes build→buy keeping the old build state.
- **Validate**: A parametrised test over every back-edge in `DESTINATIONS`. After re-entry, no
  output of a later stage survives. Add a build→buy regression test.

### Task 1.3: Open items from the earlier review
- **Action**:
  - The UI shows the previous chat's package after a switch (`app.js`).
  - Escaped pipes split table cells in the UI.
  - Composer replay manifest.
  - A missing DOCX template is silently ignored: warn and fall back explicitly.
  - Planning horizon shown under the USD heading.
- **Validate**: One test per fix (JS fixes are checked through the rendered-markdown tests).

## Phase 2: Outline first, then specialists (design quality)

### Task 2.1: Architecture outline as one structured call
- **Action**: Before delegating, the lead produces an `ArchitectureSkeleton` with one
  schema-validated output. It is a new schema in `src/csa/schemas/` and holds:
  - components, each with its service and coverage areas
  - data stores
  - regions and zones
  - network and edge layout
  - integration style (sync or async)
  - the main flows
- **Mirror**: The existing structured-output stages (framing, ideation) and `max_schema_revisions`.

### Task 2.2: Check the outline in code before fan-out
- **Action**: Run the existing deterministic checks on the outline:
  - `check_hard_guardrails`
  - banned services
  - approved regions
  - a rough monthly cost from the price tools

  A violation gets one repair turn. If the outline is still over budget, it goes to the
  `budget_gate`, which already exists with an `origin` field, before any specialist runs.
- **Validate**: An outline using a banned service is repaired before any specialist call. An
  over-budget outline reaches the `budget_gate` with zero specialist calls.

### Task 2.3: Specialists fill in the outline
- **Action**:
  - The outline goes into every specialist prompt as fixed constraints.
  - A record that departs from it must carry a `skeleton_change` note.
  - The lead's merge runs a deterministic check that records match the outline: services,
    regions and stores.
  - A mismatch without a note is a defect, so it is caught before review, not by it.
- **Validate**: A record choosing a different data store without a note is flagged at the
  merge. The same record with a note passes and is listed for the lead.

## Phase 2b: AI governance, Responsible AI, Explainable AI (both modes)

Today:
- **AI engineering is covered.** The `ai_platform` group designs models, agent framework, tools
  and MCP, prompt and model versioning, AI evaluation and guardrails, and `ai_ml_lead` reviews it.
- **AI governance is not.** There is no AI standards pack: the packs are the three
  Well-Architected frameworks, GDPR, HIPAA, NIST CSF 2 and the OWASP web Top 10. There are no
  coverage areas for AI risk, oversight, explainability or fairness, no Responsible-AI reviewer,
  and no governance work in the plan.

All of the following is deterministic or folds into existing calls, so it adds no model calls
to the phase 3 budget.

### Task 2b.1: AI standards packs
- **Action**: Build packs with `config/standards/build_packs.py`, each control's `applies_to`
  pointing at the AI areas, and each control a `must` or `should`:
  - EU AI Act: risk tiers, prohibited practices, high-risk obligations under Articles 9–15,
    transparency under Article 50
  - NIST AI RMF 1.0 and its generative-AI profile (NIST AI 600-1)
  - ISO/IEC 42001
  - OWASP Top 10 for LLM Applications
  - MITRE ATLAS
- **Validate**: The guardrails section for an AI design lists the AI controls, and
  `validate_assessment` fails when a `must` control is unassessed.

### Task 2b.2: AI risk tier at framing
- **Action**: Framing records the use case's AI risk tier (prohibited, high, limited or minimal)
  as a requirement fact, with its reason. A prohibited use is a hard guardrail and stops at the
  existing `compliance_gate`. A high tier makes the high-risk controls `must`.
- **Validate**: A prohibited-practice requirement reaches `compliance_gate` before any design call.

### Task 2b.3: Governance coverage areas
- **Action**: Add these areas to the `ai_platform` group:
  - `ai_risk_management`
  - `model_inventory` (registry and model cards)
  - `explainability`
  - `fairness_bias`
  - `human_oversight`
  - `ai_monitoring` (quality and drift)
  - `ai_incident_response`

  Records for them are `not_needed` when the design uses no AI, so non-AI designs pay nothing.
  Each needed record cites its control and official source like any other area.

### Task 2b.4: Responsible-AI reviewer
- **Action**: Add a `responsible_ai` stakeholder that covers risk tier, oversight, fairness,
  transparency and the AI controls. It joins the single smart review call as one more persona.

### Task 2b.5: Governance in the plan and the package
- **Action**: Planning adds an AI governance workstream with owners and milestones:
  - impact assessment
  - model cards
  - red-teaming
  - conformity assessment (for the high-risk tier)
  - post-deployment monitoring

  The package gains a Responsible-AI section built from the records above, and a model card
  per model built from the `models` records.

### Task 2b.6: Explain the system's own decisions
- **Action**: The package gains a decision trace appendix. For each record it shows:
  - requirement → decision → alternatives rejected and why
  - evidence (URL and verification status)
  - controls satisfied or excepted
  - who signed it off

  The appendix is built from the existing `TraceIndex`, decision records, exceptions and minutes.
  A record with unverified evidence is flagged in the appendix, not hidden.
- **Validate**: Every record in a test design appears in the trace with at least 2 alternatives
  and at least 1 evidence link.

## Phase 3: The 10–15-call smart pipeline (efficiency, predictability; smart only)

### Task 3.1: Fetch in code, store, reuse
- **Action**: One research-plan call lists the pages and queries each area needs, starting from
  the source map. Code then runs the fetches concurrently through the existing tools, tool cache
  and evidence ledger, and keeps them in the store as the evidence pack. No model call happens
  per fetch.
- **Mirror**: `GroundingTools`, `ToolCacheMiddleware`, `PageQueryMiddleware` (query-focused
  extraction).

### Task 3.2: One synthesis call per area batch
- **Action**: In smart mode, specialists become single structured calls: 3–4 batches of related
  groups. Each gets the outline plus only its own evidence. One optional targeted fetch round
  covers facts the call marks as missing. Deep mode keeps the agent loop.

### Task 3.3: Single-call review and planning in smart mode
- **Action**: All board personas answer in one structured call: objections per persona, then the
  arbiter's verdict. External review is folded into the same call, and planning stays one call.

### Task 3.4: Call budget as a test, not a hope
- **Action**: Smart runs carry a per-case call ceiling of 20, which leaves headroom over the
  ≤ 15 target. Hitting it is reported, not retried. An eval check fails a case that exceeds it.
- **Validate**: A scripted end-to-end smart run of the graph makes ≤ 15 model calls.

Expected smart budget per case:
- framing: 1
- ideation and feasibility: 1
- outline: 1
- research plan: 1
- synthesis: 3–4
- lead merge: 1
- review: 1, plus 1 revision when needed
- planning: 1

That is about 11–13 calls, and diagrams and documents are already deterministic.

## Phase 4: Learn and measure

### Task 4.1: Lessons store
- **Action**: After each run, save short, evidence-backed lessons, such as an area's facts page,
  or a tool that worked or failed, under `("lessons", cloud, area)`. They are loaded into the
  next research plan.
- **Validate**: The second run of the same case fetches fewer pages.

### Task 4.2: Measure run-to-run spread
- **Action**: An eval option runs each case twice and reports the score spread. Optimising
  prompts offline, Harness²-style, waits until the spread is small.

## Validation (each phase)
```bash
PYTHONPATH=src:. .venv/bin/python -m pytest -q
.venv/bin/mypy src && .venv/bin/ruff check src tests
# then the smart eval live run (opencode provider, key passed inline), results in out/live/ and evals/
```

## Risks
| Risk | Likelihood | Mitigation |
|---|---|---|
| Single-call synthesis misses facts an agent loop would chase | Medium | Targeted fetch round; the fact checker still verifies; deep mode keeps loops |
| Larger single prompts hit output-size limits | Medium | Batch by related groups; schema per batch; repair turn |
| Outline constrains good specialist ideas | Low | `skeleton_change` notes reviewed by the lead |
| Re-entry reset clears something a later stage needs | Medium | The parametrised back-edge test pins every reset |
| Phase 3 changes eval scores | Medium | Ship phases 1–2 first; compare against baseline before adopting |

## Process
- P0–P3 review with fixes after each phase, then one commit per phase, then the live run.
- Deep mode stays unchanged unless a fix is a correctness fix (Tasks 1.2 and 1.3 apply to both
  modes).

## Acceptance
- [ ] No eval case ends without a design
- [ ] Every back-edge has a state-reset test
- [ ] Smart ≤ 15 calls per case and eval in 30–45 min
- [ ] Eval score ≥ baseline
- [ ] An AI design cites EU AI Act, NIST AI RMF and OWASP LLM controls, has a risk tier,
      governance records, model cards, a governance workstream and a decision trace
