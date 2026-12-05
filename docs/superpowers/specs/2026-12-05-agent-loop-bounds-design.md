# Bounded agent loops and bounded context — design

**Status:** proposed, under design review · **Branch:** `feat/site-mapper`

## Problem

A live GCP design run on DeepSeek (DeepRelay) ran for 2.5 hours without finishing. Timing every
model and tool call (run 10) showed the cause:

- **No exit condition by construction.** An agent's tool loop ended only when the model chose to
  stop calling tools. In two-step provider mode (`models.structured_output: provider`) the
  gathering step has no output tool to end on, and DeepSeek never stopped: feasibility reached 45
  tool turns and was still going.
- **Unbounded context growth.** Every fetched page (up to `max_page_chars` = 20,000 chars) stays
  in the conversation, and every turn re-sends it. Feasibility's input grew to 186k tokens per
  call; the run spent 6.6M input tokens before finishing one stage.
- **No per-agent budget.** The only limit was `run_model_call_ceiling` (20,000 calls per run), a
  runaway guard. Deep Agents also set LangGraph's `recursion_limit` to 1,000.

Graph-level cycles are already bounded (debate 3, clarification 2, external review 3 rounds, one
grounding revision per stage; other back-edges need a human answer).

## Goals

1. Every agent loop terminates within a fixed number of model calls, whatever the model does.
2. Context per call stays bounded and small: a fetched page costs ~1k tokens, not ~5k.
3. Agents know their budget up front and plan their research.
4. A new agent cannot be built without the bound.

Non-goals: changing graph-level rounds; LLM summarisation of pages; changing models.

## Design

### 1. Turn limit (`ToolTurnLimitMiddleware`, `src/csa/hooks/policy.py`)

In the shared hook stack (`middleware_for`), after `ToolPolicyMiddleware`, so every runner agent,
Deep Agent lead and Deep Agent subagent gets it.

- **Counting lives in agent state, not in the message history.** The middleware declares a state
  field (`tool_turns: int`, `research_turns: int`) and increments it in `after_model` from the
  reply's tool calls. Summarisation, injected notices or caller-supplied history cannot reset it.
  A research turn is a turn with at least one call to a non-workspace tool.
- **Workspace tools** = Deep Agents' file/plan/delegate tools (`write_todos, ls, read_file,
  write_file, edit_file, glob, grep, task`): the tools an agent writes its output with.
- **Research limit** (`research_turns >= max_tool_turns`): the model is shown only workspace tools
  plus a wrap-up notice.
- **Hard limit** (`tool_turns >= 2 * max_tool_turns`): the model is shown no tools. The forced
  structured-output tool (ToolStrategy) is added by LangChain after middleware and stays.
- **Enforced on the reply, not only the request:** calls to hidden tools are removed from the
  model's reply before the tool node, so a model that ignores the tool list still cannot loop.
  A reply left with no tool calls ends the agent.
- Config: `resilience.max_tool_turns: 12` (shipped default).

Bound: at most `2 * max_tool_turns + 1` model calls per agent invocation, plus the runner's one
revision and provider mode's one answer call (each a fresh invocation with its own bound).

### 2. Budget stated up front

The same middleware appends one static line to the system message:
"You have N research turns (tool turns that search or fetch); then you must write your answer."
Static so the provider's prompt-prefix cache still hits. The wrap-up notice is added only once the
research limit is reached.

### 3. Focused page excerpts (`src/csa/grounding/fetch.py`, `tools.py`)

- `fetch_official_page(url, focus)` and `fetch_community_page(url, focus)`: `focus` is required —
  what the agent needs from the page.
- New `page_excerpt(page, focus, max_chars)`: split the page text into lines; score each line by
  how many distinct focus terms it contains (`WORD` regex, `STOPWORDS` removed; moved from
  `tools.py` to `fetch.py`); keep the best lines plus the line before each (headings), in page
  order, up to `grounding.excerpt_chars` (new, default 4,000). No match → the page's opening
  `excerpt_chars`. The JSON keeps `url`, `sha256`, `retrieved_at`, `author`, `published_at` (so
  evidence stamping and citation checks are unchanged) and adds `page_chars` (full length) and
  `excerpted: true`, so the agent can refetch with another focus.
- Full pages are still used internally: `verify_claim`, `refetch`, freshness checks and the
  standards library read `FetchedPage.text` directly, not the tool output.
- **Cache:** `ToolCacheMiddleware` keys on tool args, so `url+focus` would miss across foci.
  `GroundingTools` keeps a run-scoped page cache keyed by URL (TTL from `cache.tool_ttl_s.docs`)
  so a second focus on the same page costs no network fetch.

### 4. Enforcement test

A test builds the real agents — `LangChainAgentRunner` via `build_context`, the design lead and
every subagent spec via `default_design_agent_factory` / `specialist_specs` — and asserts each
middleware stack contains `ToolTurnLimitMiddleware`.

## Verification

- Unit: middleware (limits, hidden-call removal, state counting survives message replacement),
  `page_excerpt` (scoring, order, headings, fallback, budget), cache reuse across foci.
- Live: one full GCP design run (`run_one_probe.py` with call timing) completes; report model
  calls, input tokens, wall time, eval scores; compare with run 10 / run 11.

## Risks

- A capped agent may answer with thinner evidence. Mitigation: grounding checks still flag
  unsupported claims; `max_tool_turns` is config.
- Excerpts may miss the needed passage. Mitigation: `page_chars`/`excerpted` tell the agent to
  refetch with a sharper focus; the opening fallback covers no-match pages.
