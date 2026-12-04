# Cloud Solution Architect — Multi-Agent System: Design

**Date:** 2026-12-04 · **Status:** Draft for approval

## 1. Intent

Principal cloud architects at enterprises spend the pre-development phase of every project turning a business problem into a defensible solution architecture: framing requirements, brainstorming approaches, checking feasibility, comparing managed services against open source, costing, and drawing the design. This system automates that whole phase with a multi-agent chatbot.

**Input:** a business problem in plain English (plus an optional organization profile).
**Output:** a final, defensible solution design ready for engineering to start — for one cloud or, when no cloud is named, for GCP, AWS and Azure in parallel.

The architect is an expert. The system is their strongest first draft and sparring partner, not an oracle: every claim must be checkable and every choice must survive challenge.

## 2. Users

Principal cloud architects at any enterprise. The system is **universal**: it is not tied to one organization. Each organization brings its own profile (SOPs, budgets, compliance, preferences). Tenancy model (internal tool vs multi-enterprise product) is deliberately **deferred**; nothing in this build should preclude either.

## 2a. Prior art (researched 2026-12-04)

- **Gemini Cloud Assist + Application Design Center (GCP):** a prompt produces an architecture diagram, an explanation of each component, and Terraform. GCP only; it doesn't defend choices against alternatives or right-size cost.
- **Azure Copilot Deployment Agent (preview):** generates an infrastructure plan grounded in the Well-Architected pillars and runs it through pillar evaluators, regenerating until it passes. Azure only. This validates our critic panel loop.
- **Third-party generators** (e.g. Canvas Cloud AI, "Cloud Architect Agent"): diagram-and-docs from a prompt; early and unvalidated.
- **Research:** "Assistants, Not Architects" (arXiv 2604.25506) found a 43% failure rate in LLM-generated system specifications versus experts; CAKE (arXiv 2604.05755) benchmarks LLMs' cloud-architecture reasoning. Unchecked LLM designs are not trustworthy, which is why grounding, the critic panel and an expert-validated eval set are core rather than optional.

**Our differentiation:** cloud-neutral across all three; every decision defended with why-not and flip conditions; right-sizing as a first-class criterion; the full pre-development phase (ideation, feasibility, OSS comparison), not just diagram-to-Terraform.

## 3. Goals

1. **End-to-end pre-development coverage**: business problem → requirements → ideation → feasibility → cloud design → cost → deliverables.
2. **Every decision defended.** For each choice: *what* was chosen, *why* for this requirement, *why not* each alternative, *when* the choice would flip, *how* it fits the rest of the stack, *who* operates it.
3. **Right-sized.** Cost and complexity of the solution must match the problem. Over-engineering a simple problem and under-engineering a complex one are both failures.
4. **Fresh and grounded.** Every service, model and price comes from the provider's live catalog / official docs / pricing API at run time, with a source link. Nothing from model memory.
5. **State-of-the-art, provider-aligned.** Designs follow each provider's own architecture framework (AWS Well-Architected, Azure Well-Architected, Google Cloud Architecture Framework).
6. **Conversational refinement.** Multi-turn chat; the architect can push back ("why not Kafka?", "budget is half that") and only the affected work is redone.

## 4. Non-goals (this build)

- No application code, no infrastructure-as-code, no deployment. The system stops where development begins. (IaC generation from the final design is a natural later phase.)
- No tenancy / billing / per-customer isolation decisions.
- Clean slate only: every design starts from scratch. Fitting an existing estate (on-prem, current cloud footprint, migrations, hybrid) is out of scope.
- No custom front end. LangChain's open-source Agent Chat UI (or LangGraph Studio) is enough for v1.
- No shared hosted service in v1. It runs as a LangGraph app the architect runs locally or deploys into their own cloud project, so confidential problem statements and SOPs stay in their environment. Grounding/API credentials come from that environment's secret store.

## 5. Anti-goals (failure even if it "works")

- Recommending a service, model or version that does not exist today, or quoting a stale price.
- A recommendation with no rejected alternatives, or with generic pros/cons instead of reasons tied to this requirement.
- A gold-plated architecture for a simple problem, or a toy stack for a hard one.
- Answers to "why not X?" that contradict earlier turns.
- Silently guessing a critical missing requirement instead of asking the architect.
- Violating the organization profile (banned service, wrong region, over budget) without flagging it.

## 6. Constraints

- **Grounding at run time** through official sources only (see §9).
- **Routing rule:** requirement names a cloud → only that cloud's agent runs. Names none → all three run in parallel, followed by a cross-cloud comparison.
- **Organization profile is a hard constraint** when provided (see §8). Budget is a ceiling: if no compliant design fits, say so and show the cheapest viable design and the gap.
- **Citations required** for every service, model, limit and price claim.
- **No run-time or per-run cost cap.** Quality of the design wins over speed and model spend. Long runs stream progress in the chat; three-cloud runs may run as a background job that reports back. Model and API spend is shown at the end of each run, for information only.

## 6a. Coverage checklist (mandatory, even when the requirement is silent)

Every design must address every area below. Each area gets either a decision record, or an explicit **"not needed for this requirement"** record that says why and when it would become needed. This keeps coverage complete without breaking right-sizing: a simple problem may legitimately skip things, but never silently.

| Group | Areas |
|---|---|
| Non-functional targets | scale and capacity, latency, availability/SLOs, cost |
| Identity & access | authentication, authorization, access control (RBAC/ABAC), secrets management |
| Edge | API gateway, rate limiting, WAF/DDoS, CDN |
| Foundation | landing zone / resource hierarchy, organization policies, environments (dev/stage/prod), tagging and cost governance |
| Compute & infra | compute model (serverless/containers/VMs), networking, regions/residency |
| AI platform | models (from the live catalog), agent framework, tool/MCP layer, skill registry, prompt and model versioning, AI evaluation, guardrails/safety |
| Data | databases (operational, analytical, vector), caching, ETL/ELT pipelines, storage, data catalog and lineage, backup/retention |
| Integration | messaging and eventing, API integration, workflow orchestration |
| Security & compliance | encryption, DLP, audit logging, compliance mapping |
| Delivery | CI/CD, artifact and API versioning, release strategy (canary/blue-green), rollback |
| Operations | monitoring, observability (logs, metrics, traces), alerting, incident management, runbooks, disaster recovery |
| Quality | testing strategy (unit, integration, end-to-end, load), evaluation |
| Output | final response / output delivery to the end user |
| Resilience | timeouts and retry budgets, circuit breaking, idempotency and deduplication, backpressure and queueing, graceful degradation and fallbacks, quotas and service limits, data consistency, multi-zone / multi-region failover |

The coverage critic checks coverage: a design with a missing area is incomplete and is sent back.

## 6b. Failure-mode analysis: robust on the first attempt

**Goal:** a design that anticipates production failures and edge cases up front, so they're caught at design time instead of in production. Every design ships with a failure-mode and effects analysis (FMEA):

- **Every component and every connection between components** in the diagram gets at least one failure-mode entry.
- Each entry states: the failure, its trigger, likelihood, blast radius, how it's **detected** (which alert or metric), how it's **mitigated** (which pattern or service), how the system **recovers**, and the **test that proves it** (unit, load, chaos or game-day).
- Entries are checked against a **failure taxonomy**, and every category must be either addressed somewhere or marked "not applicable, because…":
  - dependency outage or slowness; regional or zonal outage
  - quota, rate-limit or service-limit exhaustion
  - retry storms and cascading failure
  - duplicate or out-of-order messages, poison messages
  - partial failure in multi-step workflows
  - data corruption, schema drift, data loss
  - capacity spikes and cold starts
  - cost runaway
  - expiry of secrets, credentials or certificates
  - bad deploys, config drift, failed rollback
  - AI-specific: model provider outage, model deprecation, hallucination, prompt injection, unsafe output, evaluation drift
  - security incidents: credential leak, data exfiltration
  - edge-case inputs: empty, oversized, malformed, multilingual, adversarial
- A dedicated **failure-mode critic** on the review board checks completeness and challenges weak mitigations. The SRE/operations stakeholder signs off the FMEA.

**Honest limit:** no design can be shown to catch "99%" of production failures, because there's no complete list of real-world failures to measure against. What the system guarantees and measures instead is: complete taxonomy coverage, an FMEA entry for every component and every connection, and a test named for each mitigation. Evaluation tracks how many of the failure modes in published reference architectures our designs catch (§15).

## 6c. Standards: global frameworks plus enterprise standards

"Highest standards" means every design is measured against recognised global frameworks, with each enterprise's own standards layered on top.

**Standards library.** Standards are configurable **packs**. Each pack holds its name and version, its source, the stages and coverage areas it applies to, the stakeholder who owns it, and its principles or controls as checkable items. Global packs ship enabled by domain:

| Domain | Packs (owner) |
|---|---|
| Enterprise & solution architecture | TOGAF (ADM phases, principles), ISO/IEC/IEEE 42010 (architecture description), C4 model, arc42, ADRs (enterprise architect) |
| Cloud principles | AWS / Azure / Google Cloud **Well-Architected** and **Cloud Adoption Frameworks**, Twelve-Factor App (solution architect) |
| Project & programme planning | PMBOK, PRINCE2 (project manager) |
| Service management & operations | ITIL 4, Google SRE practices (SLOs, error budgets), DORA metrics (SRE lead) |
| Software engineering & quality | ISO/IEC 25010 quality model, testing pyramid (QA lead, dev lead) |
| Security | ISO/IEC 27001 / 27002, NIST Cybersecurity Framework 2.0, NIST SP 800-53, OWASP Top 10 & ASVS, CIS Benchmarks, zero trust (NIST SP 800-207) (CISO) |
| AI | NIST AI RMF, ISO/IEC 42001, OWASP Top 10 for LLM Applications, EU AI Act risk classes (AI/ML lead, compliance) |
| Data | DAMA-DMBOK (data architect) |
| Cost | FinOps Framework (FinOps) |
| Privacy & regulation | GDPR, HIPAA, PCI-DSS, SOC 2: enabled by the org profile's compliance list (compliance / DPO) |

**Enterprise standards overlay.** An organization adds its own packs (internal architecture principles, security baselines, naming and tagging rules, approved patterns), either written directly or extracted from imported SOPs. Where an enterprise pack and a global pack conflict, the enterprise pack wins, and the conflict is recorded.

**Standards are guardrails during design, not just a review afterwards.**
- **Before designing,** every agent (framing, ideation, feasibility, each specialist, cost, planning) receives the controls and principles that apply to its stage and coverage areas, enterprise ones first. These are its rules to design within.
- **While designing,** each decision record lists the controls it satisfies (`controls_satisfied`) and any it deliberately departs from (`controls_deviated`, with the reason and the compensating measure). A departure is a decision in its own right and must be defended like any other.
- **Hard guardrails** (enterprise "must" rules, regulatory controls, banned services or licenses) are checked mechanically against each draft decision before it leaves the specialist. A violation is sent straight back for revision, never reaching the board.
- **Agents can look up a standard mid-design** ("what does our SOP say about secrets rotation?") through a standards search tool.

**Conformance.** Each stakeholder agent reviews against the packs it owns. Every applicable control or principle is marked:
- **met:** linked to the decision records, components or tests that satisfy it
- **partially met** or **gap:** with a mitigation, or an accepted risk with an owner
- **not applicable:** with the reason

A **standards critic** checks that every enabled pack has been assessed. The output is a **standards conformance matrix**.

**Deliverables follow the standards' own formats:**
- the design document follows the arc42 structure
- diagram views follow C4 levels (context → containers → components), plus the flow, deployment and sequence views of §12
- decision records follow the ADR format
- the plan follows PMBOK/PRINCE2 conventions (scope, schedule, cost baseline, risks, governance)

**Project planning outputs**, owned by the project manager and FinOps stakeholders:
- delivery effort and team shape (roles, skills)
- schedule with milestones and dependencies
- total cost of ownership: one-time build cost plus 3-year run cost, with assumptions stated
- **review meeting minutes** written from the board's debate: attendees (stakeholder agents and the human), discussion, decisions, dissent, actions with owners

**How standards content is sourced: hybrid, by rate of change.**
- **Global standards change every few years**, so they become **curated packs built ahead of time**. A pack-builder agent downloads each standard's official public sources (PDF guides, DOCX, HTML pages from the standards body or provider). It stores each raw file with `source_url`, `retrieved_at` and a content hash, and extracts the controls with citations. Packs are versioned, and each conformance matrix records the pack versions used, so every design is judged against a fixed, auditable yardstick.
- **A refresh command** re-downloads the sources. When a hash changes, it reports which controls changed and flags past designs that relied on them as impacted.
- **Live lookup during design** is used only for depth beyond a pack's summary. Agents fetch the official page, restricted to standards-body and provider domains, then cite and cache it per session.
- **Cloud services, prices and models stay live at design time (§9)**, because they change weekly.
- **Enterprise SOPs and licensed standards texts** are imported by the organization (§13a).

**Source limits.** Some standards (e.g. ISO texts) are paywalled. Packs use publicly available control titles and summaries, cited to the standards body's public pages. Full texts are used only when the organization imports its own licensed copies.

## 7. Approaches considered

| Approach | Strengths | Trade-offs | Verdict |
|---|---|---|---|
| **LangGraph (Python), with LangChain for model/tool integrations** | Cloud-neutral, which matters for a system that advises impartially on three clouds. The explicit graph fits this system's loops: the critic panel cycle is a conditional edge, and selective re-run on refinement is graph routing. Checkpointers persist sessions (Postgres) and allow time-travel to earlier design versions. The `Send` API gives parallel fan-out to the three clouds, subgraphs give per-cloud agents, `interrupt` handles clarifying questions. `langchain-mcp-adapters` connects the official docs/pricing MCP servers. Any model provider. | No polished built-in chat UI (use LangChain's open-source Agent Chat UI or LangGraph Studio for v1). Tracing and eval are best in LangSmith, a third-party SaaS: that conflicts with "confidential data stays in the architect's environment" unless self-hosted or replaced by a self-hosted option (e.g. Langfuse). More code than ADK for wiring stages. | **Chosen** (user's preference; Claude agrees) |
| Google ADK (Python) | Agent hierarchy, `ParallelAgent`, sessions, eval framework and dev chat UI built in | Hosting/ops lean GCP, which undercuts the system's neutrality across clouds; less explicit control over cyclic flows like the critic panel loop and selective re-runs | Rejected: weaker fit for cycles and cloud neutrality |
| Claude Agent SDK | Strong reasoning; subagents built in | Sessions, routing and chat front end mostly custom; locks to one model provider | Rejected: single-provider lock-in |

**When it would flip:** if the team standardizes on GCP-only hosting and values ADK's built-in UI and eval over explicit graph control, ADK becomes competitive.

LangChain is used only where it saves code (model clients, MCP/tool adapters, structured output). Orchestration, state and control flow live in LangGraph.

## 8. Organization profile (guardrails)

Optional, set once per organization, overridable per conversation. Structured fields:

- Identity provider / SSO standard
- Approved regions, data-residency rules
- Compliance regimes (HIPAA, GDPR, PCI-DSS, SOC 2, …)
- Preferred and banned services / vendors / licenses (e.g. "no AGPL")
- Internal SOPs and architecture standards (free text or documents)
- Project budget (monthly run-rate ceiling and/or one-time ceiling)
- Team skills (what the delivery and operations teams know), which feeds the "who operates it" answer
- RTO/RPO standards and tagging rules

- Negotiated pricing: discount percentages and committed-use / savings-plan / reservation commitments, per cloud (optional)

Absent a profile, the system designs from provider best practice and states its assumptions.

**Format and storage (v1):** the profile is a structured file (YAML/JSON) plus optional SOP documents, loaded at session start. All SOPs and imported documents are indexed for semantic search (§13a), so collections of any size work. Profiles and documents are stored per organization in the long-term store.

**Pricing basis:** costs start from public list prices and apply the profile's discounts/commitments when given, always showing both. Usage volumes for each scale tier come from Framing; the system asks for them when they're critical, and states them as assumptions otherwise.

## 9. Grounding layer (shared by all agents)

Verified to exist on 2026-12-04 (web research):

| Need | GCP | AWS | Azure |
|---|---|---|---|
| Official docs | **Developer Knowledge MCP server** (remote, `developerknowledge.googleapis.com/mcp`; *public preview* since Feb 2026; API key or OAuth) | **AWS Knowledge MCP server** (managed, remote) or AWS Documentation MCP server | **Microsoft Learn MCP server** (remote, free, no auth) |
| Live pricing | **Cloud Billing Catalog API** (public SKUs, API key). Contract prices only via the billing-account-scoped Pricing API, which needs the customer's own credentials | **AWS Pricing MCP server** (awslabs) | **Azure Retail Prices API** (public, no auth); Azure MCP Server pricing tools |
| Current AI models | Vertex `publishers.models.list` (exists, but returns thin model-card metadata, so enrich from docs) | Bedrock `ListFoundationModels` (filters by modality/provider; ACTIVE vs LEGACY lifecycle) | **No documented REST list for the Foundry catalog.** Fall back to the Learn MCP's Foundry model pages |
| Architecture framework | Google Cloud Architecture Framework (via docs MCP) | AWS Well-Architected (via knowledge MCP) | Azure Well-Architected, also exposed as an MCP tool by Microsoft's open-source Azure Enterprise Infrastructure Planner |
| Diagrams | — | **AWS Diagram MCP server** (Python `diagrams` DSL, which also has GCP and Azure icon sets) | Open-source Azure Architecture Diagram Builder |

MCP tools are loaded through LangChain's MCP integration (the standalone `langchain-mcp-adapters` package is being folded into `langchain.mcp`; use the current one).

**Source map and research playbook.** Agents don't improvise their research. A per-cloud **source map** (config, seeded by hand, link-checked automatically) lists, for every coverage area, the official sources to use. For each source it records what information it holds, which tool reads it, query templates, when to consult it, and how long its facts stay fresh. GCP sources include:
- product docs, quotas & limits pages, pricing pages, the SLA index
- product and global release notes (deprecations, breaking changes)
- launch stages (GA vs Preview)
- product location / region availability
- Architecture Center reference architectures and the Architecture Framework pillars
- security bulletins and the compliance offerings page
- Vertex AI model pages and model version / lifecycle pages

**Official source roots (first priority, all three clouds).** Every cloud has a registry of official root domains and entry points in config (`config/sources/<cloud>.yaml`). Official sources are always consulted first. Evidence comes in three tiers:
1. **official** (the cloud's own docs, APIs, model pages, release notes);
2. **vendor** (a third-party or OSS project's own docs, for third-party picks);
3. **community**: high-quality blogs and forums with no domain restriction (e.g. Medium, dev.to, MarkTechPost, Stack Overflow, engineering blogs).

Community sources are welcome for:
- real-world patterns, gotchas, benchmarks and production war stories (they feed ideation and the FMEA);
- news of releases not yet in the docs.

Community evidence is accepted **with verification**. A decision-critical fact (a capability, limit, price, SLA, region, launch stage or lifecycle) that rests only on community evidence is marked `community_unverified`. The agent must then try to confirm the fact on an official source. If confirmed, the official evidence is attached. If not, the record says so plainly and the critics treat the fact as unverified.

Each community source records its author and publish date. It is weighed by recency, by whether it cites official sources, and by whether it agrees with official sources. Where a community source conflicts with an official one, the official source wins and the conflict is noted.

Stage 1 seeds and link-checks GCP. AWS and Azure roots are recorded now and seeded fully in Stage 2.

| Cloud | Docs and architecture | Pricing | Models (capabilities, limits, lifecycle) | Status and changes |
|---|---|---|---|---|
| GCP | `cloud.google.com/<product>/docs`, `docs.cloud.google.com`, `cloud.google.com/architecture` (Architecture Center and Framework), `cloud.google.com/terms/sla` | `cloud.google.com/<product>/pricing`, Cloud Billing Catalog API | Vertex AI model pages `cloud.google.com/vertex-ai/generative-ai/docs/models/...`, Vertex model catalog API, **Gemini API / Google AI Studio docs** `ai.google.dev/gemini-api/docs/models`, `aistudio.google.com/docs/...`, model cards `deepmind.google/models` | `cloud.google.com/release-notes`, per-product release notes, `cloud.google.com/support/bulletins`, launch stages page |
| AWS | `docs.aws.amazon.com`, `aws.amazon.com/architecture`, Well-Architected `docs.aws.amazon.com/wellarchitected` | `aws.amazon.com/<service>/pricing`, AWS Price List API | Bedrock model pages `docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html`, `ListFoundationModels` | `aws.amazon.com/new`, `docs.aws.amazon.com/.../doc-history`, `aws.amazon.com/security/security-bulletins` |
| Azure | `learn.microsoft.com/azure`, Architecture Center `learn.microsoft.com/azure/architecture`, Well-Architected `learn.microsoft.com/azure/well-architected` | `azure.microsoft.com/pricing`, Azure Retail Prices API `prices.azure.com` | Foundry model docs `learn.microsoft.com/azure/ai-foundry/...` | `azure.microsoft.com/updates`, `learn.microsoft.com/.../whats-new` |

For models, a capability claim (modalities, context window, output limits, regions, lifecycle and retirement date) needs the provider's own model page as evidence. For a Google model that ships on both the Gemini API (AI Studio) and Vertex AI, the agent checks both:
- the AI Studio / Gemini API docs, for capabilities and the newest releases;
- the Vertex AI model page, for enterprise availability, regions, quotas, SLA and pricing.

The record also says which surface the design uses and why (for enterprise production that is normally Vertex AI). URLs are canonicalised before they are stored as evidence: tracking parameters (`_gl`, `gclid`, `gbraid`, `utm_*`) are stripped.

Every specialist follows a **research procedure** (a skill): search the docs MCP with the map's templates, then confirm decision-critical facts on the specific official pages, then check release notes for deprecations. A **research-completeness rule** requires each GCP decision to carry the evidence kinds its decision type needs:
- a docs page always
- pricing if billable
- quotas/limits if scale-sensitive
- SLA if an availability claim is made
- launch stage always
- region availability if residency applies

Preview-stage services are not recommended for enterprise production without a decision record defending it.

**Vendor registry.** Third-party and OSS evidence is accepted only from domains in a curated vendor registry (config). Specialists can't declare new domains themselves.

**Evidence freshness.** Each evidence kind has a maximum age in config (e.g. prices 7 days, docs 30 days). When a design is reopened or refined after that age, stale evidence is re-validated, and deprecated or retired models and services are flagged.

**Open-source facts** (release recency, licence, maintenance activity) come from the projects' official registries and repositories (e.g. PyPI JSON API, GitHub API), never from model memory. Ideation and feasibility use them too.

**Risks:** the GCP docs MCP is in preview; the Azure model catalog has no API. Each grounding call needs a fallback (docs search → official page fetch) and a clear "could not verify" marker rather than a guess.

**Third-party services** (e.g. Datadog, Okta, Snowflake, Confluent, MongoDB Atlas) are allowed **only where the cloud's native service falls short** for this requirement. The cloud-native option is always the default and always appears in the decision record. A third-party pick must state the specific shortfall it fixes and its extra cost and operational burden (a separate vendor contract, data leaving the cloud). Third-party facts and prices are grounded in the vendor's official docs and published pricing; where pricing isn't public, the record says so.

Open-source framework comparisons are grounded in the projects' official docs/repos (release recency, license, maintenance activity).

Every fetched fact carries `{source_url, retrieved_at}` and flows into the decision record that uses it.

## 10. Agent architecture

```
Coordinator (root) ── chat with architect, owns session state, routes
 ├─ 1. Framing agent        → Requirement Brief (+ clarifying questions)
 ├─ 2. Ideation agent       → candidate approaches incl. buy-vs-build
 ├─ 3. Feasibility agent    → complexity/scale class, feasibility, managed vs OSS
 ├─ 4. Cloud design (one subgraph, or Send fan-out to three)
 │     ├─ GCP agent ─┐
 │     ├─ AWS agent ─┼─ each with specialists:
 │     └─ Azure agent┘   one specialist per coverage group in §6a, built as Deep Agents subagents (foundation, identity & access,
 │                       edge, compute & infra, AI platform, data, security &
 │                       compliance, delivery, operations, quality, output)
 ├─ 5. Cost & review agent  → live-priced estimate per scale tier, framework pillar review
 ├─ 6. Critic panel + arbiter → debate every decision; failed defenses go back to step 4
 ├─ 7. Comparator agent     → cross-cloud comparison (only in three-cloud mode)
 └─ 8. Composer agent       → deliverables
```

### Run shape

The pipeline runs **straight through** to a complete design, pausing only for the human-review cases in §10b. The architect then refines the finished design in the chat (§13). After Ideation, the **system picks the approach itself**, recorded as a decision record with why-not for the others; the architect can override it in the chat. If "buy SaaS" or "don't build" wins, the run ends with that recommendation and its comparison instead of a cloud design, unless the architect asks to continue.

### Stage responsibilities

1. **Framing** — restate the business goal; extract functional and non-functional requirements (scale, latency, availability, data residency, compliance, budget). If something critical is missing, ask the architect before continuing; non-critical gaps become stated assumptions.
2. **Ideation** — brainstorm 2–4 fundamentally different approaches (including buy/SaaS and "don't build") with why/why-not.
3. **Feasibility & right-sizing** — assign a complexity/scale class (e.g. *simple / moderate / complex / extreme*, with the criteria shown) that every later choice is measured against; technical feasibility; managed vs open-source comparison.
4. **Cloud design** — layered stack from authentication to final output delivery. Specialists produce decision records for their layer; the cloud agent integrates them into one coherent design and diagram.
5. **Cost & review** — cost estimate from live prices at 2–3 scale tiers; review against the provider's framework pillars; check against the organization budget.
6. **Critic panel + arbiter** — the stakeholder agents of §10c sitting as an architecture review board. **Agents do all the heavy lifting: the architect is never the reviewer.** Each stakeholder reviews the design from its own role and raises objections. Alongside them sit the following process critics with no stakeholder equivalent:
   - **Devil's advocate:** argues the strongest rejected alternative for every decision.
   - **Coverage critic:** checks every §6a area is addressed.
   - **Grounding critic:** checks every claim has a resolvable source and that the services and models exist in the live catalog.
   - **Diagram critic:** checks every component appears in the diagram views and every view is linked from the overview (§12).
   - **Program-consistency critic** (when the project belongs to a program): checks shared decisions and interfaces (§13b).
   - **Standards critic:** checks every enabled global and enterprise standards pack has been assessed, with gaps carrying a mitigation or an accepted risk (§6c).
   - **Catalog critic:** checks at run time that every recommended GCP service and model exists in the live catalogs and isn't deprecated or retired.
   - **Research-completeness critic:** checks each decision carries the evidence kinds the source map requires.
   - **Right-sizing critic:** checks cost and service count against thresholds for the complexity class; the arbiter may accept a defended exception.
   - **Traceability critic:** checks every decision, component and failure mode links to an active requirement, and flags orphans.
   - **Failure-mode critic:** checks the FMEA is complete (§6b) and challenges weak detection, mitigation or recovery.

   The owning specialist must answer each objection with evidence or revise. The **arbiter** (the Architecture Review Board chair) rules on each dispute and records the ruling, the dissent and the reasoning in the decision record. Close calls are decided by the arbiter, not escalated. The debate is bounded in rounds; the arbiter's ruling is final for the run. Final package requires sign-off from every stakeholder that is accountable for the run (§10c); a withheld sign-off is either resolved by revision or recorded as an open risk with the objection verbatim.
7. **Comparator** — side-by-side: cost, managed-service fit, gaps, lock-in, team-skill fit; a recommendation with why/why not for the other two clouds.
8. **Composer** — assembles deliverables (§12).

### Framework feature mapping (LangGraph / LangChain v1 / Deep Agents, verified 2026-12-04)

| Need in this system | Feature |
|---|---|
| Fixed stage pipeline, critic panel cycle, selective re-run | LangGraph `StateGraph` with conditional edges (outer orchestration stays an explicit graph, not a free-roaming agent) |
| Three clouds in parallel | `Send` fan-out to per-cloud subgraphs |
| Cloud agent coordinating ~10 specialists and a large volume of fetched docs | **Deep Agents** (`create_deep_agent`): `write_todos` planning, a virtual filesystem so fetched docs and draft decision records live in files rather than the context window, specialists as subagents |
| Individual specialists | Deep Agents subagents (own model, tools, skills, middleware); other stage agents use LangChain v1 `create_agent` with structured output |
| Human review, approvals, clarifying questions | LangGraph `interrupt` + `HumanInTheLoopMiddleware` (`interrupt_on`, decisions: approve / edit / reject / respond); requires a durable checkpointer |
| Sessions, resume after a crash, multi-turn | Durable checkpointer (Postgres) per conversation thread |
| "What if?" variants (half budget, different region) | Time travel: fork from an earlier checkpoint via `update_state`, compare branches |
| Org profile, SOPs, past designs across conversations | LangGraph `Store` (long-term, cross-thread memory), also the Deep Agents persistent filesystem backend |

## 10c. Stakeholder agents

Every stakeholder in a real enterprise project is an agent with a designated role, responsibilities, the concerns it argues for, and the artifacts it signs off. Stakeholders are distinct from specialists: **specialists design** (one per §6a coverage group, per cloud); **stakeholders represent interests, challenge and sign off.** Each stakeholder's system prompt defines its role, its decision rights and the evidence it accepts; it reads the org profile and SOPs relevant to its role.

| Stakeholder agent | Responsibilities | Signs off |
|---|---|---|
| **Business sponsor / product owner** | Business goal, value, success metrics, scope; argues against features with no business value | Requirement Brief, approach |
| **Enterprise architect** | Fit with enterprise standards and SOPs, reuse, long-term strategy, lock-in | Approach, final design |
| **Solution architect** (lead) | Owns the end-to-end design; integrates specialists' work; answers objections | Final design (owner) |
| **Architecture Review Board chair** (arbiter) | Runs the debate, rules on disputes, records dissent | Every disputed decision |
| **CISO / security architect** | Threat model, identity, data protection, DLP, zero trust | Security & identity layers |
| **Compliance / legal / DPO** | Regulatory regimes, data residency, privacy, licenses (e.g. AGPL) | Compliance mapping |
| **FinOps / finance controller** | Cost model, budget fit, pricing commitments, right-sizing on cost | Cost estimate |
| **SRE / operations lead** | Availability, SLOs, observability, incident management, DR, rollback | Operations & reliability |
| **Platform / DevOps lead** | CI/CD, environments, versioning, release strategy | Delivery layer |
| **Data architect / data governance** | Data model, pipelines, quality, lineage, retention | Data layer |
| **AI/ML lead** | Model choice, evaluation, guardrails, AI cost and latency (when AI is in scope) | AI platform layer |
| **Engineering / dev lead** | Buildability, team skills, delivery effort, open-source vs managed realism | Feasibility |
| **QA / test lead** | Testability, test strategy, acceptance criteria | Quality layer |
| **Procurement / vendor management** | Third-party vendors, contracts, licensing, vendor risk | Any third-party pick |
| **End-user / UX advocate** | User experience, latency as felt by users, accessibility of the output | Output delivery |
| **Project / delivery manager** | Phasing, dependencies, risks, rollout plan | Rollout outline, risk register |
| **External stakeholder (real human)** | Represents the client/business as a real person; reviews the settled design, raises objections the arbiter cannot overrule (§10b) | Final design |

**Participation per stage** (R = does the work, A = accountable / signs off, C = consulted / raises objections):

| Stage | R | A | C |
|---|---|---|---|
| 1 Framing | Solution architect | Business sponsor | Compliance, FinOps, end-user advocate |
| 2 Ideation | Solution architect | Enterprise architect | Business sponsor, dev lead, procurement |
| 3 Feasibility | Dev lead, solution architect | Enterprise architect | FinOps, AI/ML lead, data architect |
| 4 Cloud design | Specialists | Solution architect | Layer owners (CISO, SRE, data, AI/ML, platform, QA) |
| 5 Cost & review | FinOps | FinOps | SRE, solution architect |
| 6 Review board | All stakeholders + process critics | ARB chair | — |
| 7 Comparator | Enterprise architect | ARB chair | FinOps, procurement |
| 8 Composer | Project manager | Solution architect | All |

Right-sizing: stakeholders whose concern is out of scope for this requirement (e.g. AI/ML lead when no AI is involved) record "not applicable, because…" and do not take part in the debate, which keeps cost proportional. Granularity is adjustable by the builder: roles may be merged into fewer agents if evaluation shows no quality loss.

## 10b. Human review (human-in-the-loop)

The pipeline runs straight through by default, but it **pauses for the architect** whenever human judgement is genuinely needed. Two kinds of pause:

Agents resolve everything they can among themselves (§10, critic panel + arbiter). Agents never pause for close calls, profile conflicts (the profile wins and the record notes the trade-off) or grounding failures (the claim is marked unverified and the arbiter decides whether the design still stands).

**The human is an external stakeholder on the review board (on by default).** The external stakeholder is the same person who is chatting; the review appears in their conversation. Once the agents' debate settles, the real human (titled per the org profile, e.g. "Client CTO") reviews the design as an external stakeholder: approve, or raise objections against specific decisions. Human objections enter the same debate: the arbiter must answer them with evidence (a rebuttal) but **cannot overrule them**; the human accepts the rebuttal or the decision is revised. An objection still open at the debate round limit is recorded as `human_open` and blocks the human's sign-off, which the package shows. The architect can switch this review off per conversation (e.g. for batch evaluation runs).

**Agent-initiated (always on), only for what a human alone can answer:**
- a critical missing business fact the requirement doesn't contain and no assumption can safely cover (Framing)
- a hard conflict between the architect's own constraints: no design fits the budget, or a compliance rule rules out the requirement itself. For budget, the human can accept the overrun, set a new budget (the design re-runs for cost-driving areas), or reduce scope (treated as a requirement change). For compliance, the human can change the requirement, record an approved exception, or stop.

Every human pause is its own step that reads results already saved, so resuming never regenerates work the human has already seen.

Each pause presents the options with their decision records. The architect can **approve**, **edit** (change the choice or the constraint), **reject** (send it back with a reason), or **respond** (answer a question).

**Architect-configured review gates (optional).** The architect can turn on review stops after the Requirement Brief, after the approach pick, after each cloud design, and before the final package. Off by default; the review mode can be switched per conversation.

All pauses are durable (checkpointed), so an architect can come back hours later and resume.

## 11. The decision record (core contract)

Every decision at every stage — approach, cloud, service, model, database, OSS framework, pricing tier — is a decision record. A recommendation without it is invalid and is sent back.

```
DecisionRecord
  id, stage, layer
  question            # what was being decided
  chosen              # name + exact SKU/version/tier where applicable
  why                 # tied to this requirement's class, constraints, profile
  alternatives[]      # each: name, why_rejected (specific to this requirement)
  flips_when          # condition under which an alternative wins
  how                 # how it integrates with adjacent components
  who                 # who operates it: managed service vs team burden
  cost_impact         # from live pricing where applicable
  evidence[]          # {claim, source_url, retrieved_at}
  review_status       # passed | revised | arbiter_ruled (with dissent)
```

Answers to "why not X?" in the chat are served from these records, so they stay consistent across turns.

## 12. Deliverables

Delivered in the chat and as a downloadable design package:

1. **Requirement Brief** with stated assumptions.
2. **Approaches & feasibility study** (ideation, complexity class, managed vs OSS).
3. **Layered tech stack table**: authentication/identity → edge/API → compute/orchestration → AI/models → data/storage/vector → integration → security → observability → output delivery, plus delivery (CI/CD, versioning, rollback) and operations (monitoring, incident management) as cross-cutting layers. Every area in the §6a checklist appears. Each row links to its decision record.
4. **Architecture diagrams: a linked set of views, end to end, with nothing missing.** A complex system isn't forced into one picture.
   - **One overview** shows the whole system end to end, from the user and authentication through to output delivery. Where detail won't fit, it uses group nodes that link to detail views.
   - **Detail views** as many as the design needs, e.g. request path, data/ETL pipeline, AI inference path, identity and security boundaries, CI/CD and release, observability and incident response, network and deployment topology, DR/failover, and sequence diagrams for key flows.
   - **Completeness is checked mechanically:** every chosen service or component appears in at least one view; every diagram node maps to a decision record; every group links to an existing detail view; every detail view is reachable from the overview; no orphan nodes. A **diagram critic** on the review board sends incomplete diagrams back.
   - **A component index** maps every component to the views it appears in.
   - Formats: one multi-page editable draw.io file (one page per view) plus Mermaid source per view.
5. **Decision records (ADRs)** for every major choice.
6. **Cost estimate** per scale tier with live-price sources and budget check.
7. **Framework pillar review** (security, reliability, cost, performance, operations, sustainability).
8. **Risk register** and **phased rollout outline**.
8b. **Threat model** (STRIDE per component and data flow) and a **data classification inventory**, owned by the CISO.
8c. **Exports** for circulation: the full package as Word (DOCX) and self-contained HTML (PDF when a PDF engine is configured); diagrams also rendered as PNG/SVG with official GCP icons.
8d. **Run manifest** (reproducibility): the models, prompt versions, skill versions, standards-pack versions and config used to produce this version.
8a. **Failure-mode analysis (FMEA)**, an **edge-case catalog**, and a **resilience test plan** (chaos experiments and game days mapped to the mitigations they prove), per §6b.
9. **Cross-cloud comparison** (three-cloud mode only).

## 13. Multi-turn refinement

- Session state holds every artifact (brief, class, decision records, design, costs).
- Each architect message is classified: a question (answer from records), a constraint change (budget, region, compliance), a component challenge ("why not X?"), or a requirement change.
- Only the affected work re-runs. A change computes the earliest affected stage, and the run proceeds from there in the normal stage order, with the design stage limited to the affected areas (from traceability). For example, a budget cut re-runs design for the cost-driving areas, then cost, review, planning and composer; a "why not X?" re-runs only the relevant specialist and the review if the architect insists. After any partial re-run, the diagrams, FMEA and threat model are regenerated so they never go stale.
- Every revision shows what changed and why.
- **No limit on refinement.** The architect refines for as many turns and sessions as they like, until they're satisfied. Long conversations are summarised automatically for the model's context, while every artifact stays stored in full and structured, so nothing is lost.

## 13a. Document import, versions and persistent memory

**Import at any time.** During refinement the architect can import SOPs, standards, stakeholder documents, meeting notes, emails, RFP/requirement documents and prior designs (Markdown, text, PDF, Word, PowerPoint).

Each import is:
1. converted to text;
2. indexed for semantic search;
3. read by an extraction agent that pulls out, each with a verbatim quote and location for provenance:
   - new or changed constraints (SOPs, budgets, compliance)
   - requirement changes
   - decisions already made by real stakeholders
   - objections or concerns raised by named people or roles
   - open questions

The extracted items then flow through the normal refinement routing, and only the affected stages re-run. Concerns raised by real stakeholders in imported documents are treated like the human external stakeholder's objections: the arbiter must answer them with evidence and cannot overrule them. The architect can accept the rebuttal or dismiss the item. Specialists and stakeholder agents search the imported documents when relevant.

**Design versions.** Every completed run or refinement produces a new version (v1, v2, …) with:
- the trigger (message or document)
- a summary of what changed
- the changed decision records (a diff)
- its own deliverable package

Earlier versions stay readable, and any version can be branched ("what if") via checkpoint history.

**Final, but reopenable.** The design becomes *final* when the architect, as external stakeholder, signs off. Any later refinement reopens it as a new draft version.

**Persistent state and memory**, all in Postgres:
- **Conversation state:** checkpointer per thread. Survives restarts; resume any time.
- **Long-term memory:** the LangGraph Store, with semantic search via pgvector. It holds organization profiles, SOPs, imported documents (per organization and per project), the version history, and summaries of past designs. New projects can learn from earlier ones: earlier decisions are retrieved as context, never copied blindly.

## 13b. Programs: a requirement can be part of a larger plan

A requirement may be one piece of a bigger program (e.g. one workstream of a digital-transformation roadmap, or phase 2 of a platform). The system handles this dynamically:

- **Program context.** A requirement can be attached to a **program** (stored per organization). The program holds its goal, its member projects, **shared decisions** (e.g. one identity provider, one landing zone, one data platform, one observability stack for the whole program), and the **interfaces and dependencies** between projects. When designing a member project, shared decisions act as constraints, like the org profile. Deviating from one requires a decision record arguing why, and the enterprise-architect stakeholder must sign it off.
- **Decomposition.** If Framing judges a requirement too large or multi-part for one coherent design, the agents propose splitting it into a program of sub-projects (workstreams or phases) with dependencies and a suggested order. Splitting changes scope, so it is put to the human as the external stakeholder to approve or edit. Each sub-project is then designed as its own project in the program, and earlier projects' decisions become shared decisions for later ones where they apply.
- **Dynamism.** Projects can be added, removed or re-scoped at any time. When a shared decision or an interface changes (by refinement or an imported document), every other project in the program that depends on it is **flagged as impacted**, with the reason. Re-running an impacted project is the architect's choice, and the run reads the latest program state.
- **Program view.** Besides each project's own package, the system keeps a program-level view: the projects, their status and versions, shared decisions, and a dependency/interface diagram showing where this project sits.
- **Consistency critic.** A program-consistency critic on the review board checks a project's design against the program's shared decisions and the interfaces it owes or consumes.

## 13c. Evolving requirements: many, related or not, always changing

Requirements arrive over time, grow, change and get withdrawn, and they may or may not depend on each other. The system treats requirements as living, tracked items rather than a one-off prompt.

- **Requirement registry.** Every requirement gets a stable ID (e.g. `REQ-014`), a version history (every change kept, with the reason and its source: chat turn or imported document), a status (`active`, `changed`, `withdrawn`), and links to the project and program it belongs to. Framing breaks a business problem into individual functional and non-functional requirements, each registered.
- **Intake classification (agent-driven).** When a new or changed requirement arrives, an intake agent compares it with every existing requirement (semantic search plus reasoning) and classifies the relationship, with reasons and evidence:
  - **independent:** becomes its own new project; no coupling is forced.
  - **extends:** adds to an existing project's scope.
  - **depends on / is depended on by:** placed in the same program, with interfaces and dependency order.
  - **overlaps / duplicates:** merged or reuses the existing design.
  - **conflicts:** contradicts an existing requirement or shared decision.

  The placement is proposed by the agents and, because it changes scope, confirmed by the human as external stakeholder. Conflicts always go to the human with both sides laid out.
- **Traceability, end to end.** Every decision record, diagram component, failure-mode entry and test links back to the requirement IDs it serves. That lets the system answer: "why does this component exist?" (its requirements); "what does REQ-014 touch?" (records, components, views, FMEA, tests, projects); and "what's orphaned?" (components serving no active requirement, which are flagged for removal, keeping designs right-sized as requirements are withdrawn).
- **Precise change impact.** When a requirement changes or is withdrawn, the affected set is computed from the traceability links, not guessed. Only those decisions, views and projects re-run, across projects and programs, and each impacted item says which requirement change caused it.
- **Deliverable:** a **requirements traceability matrix**, plus a requirement change log per version.

## 14. Build stages

1. **Stage 1:** GCP end to end — all stages, decision records, critic panel, deliverables, multi-turn refinement, org profile.
2. **Stage 2:** AWS and Azure cloud agents with their grounding tools.
3. **Stage 3:** three-cloud parallel mode + comparator.

## 15. Quality bar / evaluation

**The golden set is built by agents, not people:** an eval-builder agent takes published reference architectures from the AWS Architecture Center, Azure Architecture Center and Google Cloud Architecture Center, reverse-derives the business requirement each one solves, and keeps the published design as the reference answer. The set is tagged by complexity class. Human spot-checks of a sample are optional.

An automated evaluation harness, with traces in a self-hosted tool (e.g. Langfuse) or LangSmith if the data policy allows, run against a golden set of requirements spanning *simple*, *moderate* and *complex* problems (including at least one where a cheap stack is correct and one where it is not). Checks:

- Right-sizing: complexity class and cost are appropriate to the problem.
- Every decision record has ≥2 alternatives with requirement-specific rejection reasons.
- Every service/model/price exists in the live catalog and has a resolvable source link.
- Profile violations are flagged, never silent.
- Consistency of "why not X?" answers across turns.
- FMEA completeness: every component and connection covered, every taxonomy category addressed or justified, a test named for every mitigation; recall of the failure modes documented in each reference architecture.

## 15a. Resilience of the system itself

The system must meet the bar it sets for others:
- **Timeouts** on every model, tool and API call, set in the config.
- **Model fallback chain** per tier, set in the config. If a provider goes down, the next model takes over (LangChain `ModelFallbackMiddleware`).
- **Bounded retries** with backoff: scoped to transient failures only (`ModelRetryMiddleware`; `ToolRetryMiddleware` only on network tools).
- **Call caps** per run to stop runaway loops and cost (`ModelCallLimitMiddleware`).
- **Crash-safe runs:** every stage is checkpointed in Postgres, so a crashed or restarted process resumes where it stopped. Nodes are safe to re-execute.
- **Never invent:** grounding failures degrade to "UNVERIFIED", malformed model output is validated and retried or flagged, and nothing is guessed.
- **Fault-injection tests** for each failure the system itself can meet: model timeout, provider outage, MCP server down, pricing API errors, malformed model output, database restart mid-run, a debate that never converges.

## 15b. Hooks: one control layer around every agent

Every agent and every tool call passes through one shared hook layer (LangChain v1 middleware: before/after agent, before/after model, wrapped model and tool calls), configured per role:

| Hook | Does |
|---|---|
| Pre-tool | least-privilege tool policy per role (deny by default; e.g. critics read but never write); host allowlist; input validation; run-scoped call and spend budget; cache lookup; audit log |
| Post-tool | evidence stamping (source, retrieved_at, content hash); output validation; **untrusted-content handling:** fetched pages, MCP results and imported documents are wrapped as delimited data, scanned for prompt injection, and never treated as instructions; personal-data masking; cache store; telemetry |
| Pre-model | inject the applicable standards guardrails and skills; mask personal data; token and cost accounting |
| Post-model | structured-output validation (retry once, then flag); hard-guardrail checks on draft decisions; citation check (every cited URL must match fetched evidence) |
| Agent start/end | load/save state and memory; run-level audit trail |

## 15c. Skills: how each agent knows how to do its job

Agents get their expertise from **skills** in the open Agent Skills format (a folder with `SKILL.md` instructions plus optional references, templates and scripts). Deep Agents loads them with progressive disclosure: each agent sees skill names and descriptions, and loads a skill's full content only when needed. A skills library ships with the system (requirement elicitation, research procedure per cloud, decision-record writing, right-sizing, C4 diagramming, arc42, TOGAF ADM, STRIDE threat modelling, FMEA, SLO design, GCP cost estimation and TCO, PMBOK planning, meeting minutes, evidence-based objections, arbitration). The config maps each role to its skills. Organizations add their own skills the same way. Skills say *how* to do the work; standards packs (§6c) say *what* must be true.

## 15d. Security, data handling and reproducibility of the system itself

> **POC note (2026-12-04):** the first build is a local, single-user POC. Access control, multi-org isolation, SSRF guards, PII masking and prompt-injection defences below are deferred to a post-POC plan. Reproducibility items still apply.

- **Access control:** the server requires authentication (LangGraph custom auth: OIDC, or a static token for local use), and users can only access their own threads and their organization's data.
- **Untrusted content:** see §15b. Prompt-injection attempts are tested in the fault-injection suite.
- **Data handling:** personal data in imported documents is masked before reaching models (configurable). Imported documents have a retention period in config, and a purge command deletes them and their index entries.
- **Reproducibility:** prompts and skills are versioned files. Every design version stores a run manifest (§12, 8d).
- **Engineering quality gates:** linting, strict type checking, ≥80% test coverage and a CI pipeline, plus an evaluation regression job on the golden set.
- **Live progress:** each stage streams progress events to the chat.
- **Learning from past designs:** a summary of each final design is stored; framing and ideation retrieve similar past designs as context, never as templates to copy.

## 16. Decided vs left to the builder

**Decided in conversation:** chatbot with multi-turn refinement; routing rule; live grounding with citations; universal (not internal-only) with per-org profile including SOPs and budgets; why/why-not/when/how/who defense for every decision; right-sizing as a first-class criterion; full pre-development scope; no code/IaC/deployment.

**Decided by the user:** LangGraph + LangChain as the build framework.

**Claude's calls (correctable):** critic panel + arbiter; agent-built golden set; decision record schema; complexity classes; deliverable formats (draw.io + Mermaid); Agent Chat UI for v1; self-hosted tracing by default; GCP first.

**Decided by the user (later additions):** the external stakeholder is the same person who is chatting; models are configuration parameters (per tier and per role), to be chosen later; every tunable lives in one global parametrized config (`config/csa.yaml`, env-overridable), secrets in env only.

**Left to the builder:** exact prompts; specialist granularity per cloud; session storage backend; how diagrams are rendered to draw.io; critic panel round limit; eval set contents; caching of fetched docs/prices within a session.
