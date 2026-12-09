# Live eval latency analysis: run_eval_perf (stopped after 74 min)

Inputs: `out/live/run_eval_perf.log` (805 lines: 748 `model_call`, 46 stage events),
`out/live/audit/eval-68855f10.jsonl` (349 tool and agent events, timestamped), `config/csa.yaml` as committed
at HEAD (the run used `model_timeout_s 120`, `role_timeouts ideation 240 / feasibility 300 / *_lead 240`,
2 attempts per request, `max_tool_turns 12`). Every figure is derived from
`out/live/run_eval_perf.log` and `out/live/audit/eval-68855f10.jsonl`.

Caveats
- The perf log has no timestamps. The timeline below comes from cumulative stage latencies (anchors)
  plus linear interpolation by line number. It is accurate before minute 36.5. After that the only
  anchor is the stop at about 74 min, so cloud_design times are approximate (±3 min).
- `model_call.latency_ms` is measured inside the concurrency semaphore. Time spent waiting for the
  semaphore is not counted.
- Only one audit trail exists (68855f10), so tool-level and cross-case duplicate analysis covers that
  case only. The model_call event has no token counts, so output sizes can only be inferred.

## Headline

| | value |
|---|---|
| Model time, all calls | 17,400 s (4.8 h) over 74 min of wall time |
| Successful calls | 692; p50 7.6 s, p90 32.5 s, p99 110.7 s, max 290 s |
| Timeouts | 52 calls (7.0%), 6,600 s of model time (38% of all model time) |
| Pre-design wall time per case (framing + ideation + feasibility) | 28.5 / 30.4 / 36.5 min |
| Pre-design parallelism | 0.90 to 1.00 (fully sequential) |
| cloud_design | did not finish in either case after 43.6 and 45.5 min |
| Stages after cloud_design | never reached (cost_review, review_board, external review, planning, composer) |

68855f10 failed at minute 36.5. Its feasibility final-answer call timed out twice at 300 s
(`AllModelsFailed`), which threw away 10 min of work plus the 9 min of research before it.

## 1. Per stage, per case

Ratio = sum of model latency / stage wall time. A value of 1.0 means the calls ran one after another.

| case | stage | wall (s) | model calls | sum latency (s) | timeouts | lost to timeouts (s) | ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| 198d8406 | framing ×3 runs | 38 + 92 + 119 = 250 | 11 | 249 | 0 | 0 | 1.00 |
| c6366827 | framing ×3 runs | 71 + 121 + 103 = 295 | 12 | 295 | 0 | 0 | 1.00 |
| 68855f10 | framing ×3 runs | 108 + 92 + 83 = 283 | 11 | 283 | 0 | 0 | 1.00 |
| c6366827 | ideation | 527 | 27 | 491 | 0 (1 schema error) | 0 | 0.93 |
| 198d8406 | ideation | 626 | 28 | 565 | 0 (2 schema errors) | 0 | 0.90 |
| 68855f10 | ideation | 751 | 26 | 709 | 0 | 0 | 0.94 |
| c6366827 | feasibility | 899 | 27 | 852 | 0 (1 schema error, 273 s) | 0 | 0.95 |
| 198d8406 | feasibility | 948 | 26 | 885 | 0 | 0 | 0.93 |
| 68855f10 | feasibility (failed) | 1,156 | 14 | 1,133 | 2 | 600 | 0.98 |
| 198d8406 | cloud_design (unfinished) | ≈2,616 | 260 | 5,121 | 24 | 2,880 | ≈1.96 |
| c6366827 | cloud_design (unfinished) | ≈2,732 | 306 | 6,795 | 26 | 3,120 | ≈2.49 |

The gap between the ratio and 1.0 in the grounded stages is tool execution plus evidence checks:
about 64 s of the 543 s in 68855f10's first ideation run.

## 2. Per role (successful calls; seconds)

| role | n ok | p50 | p90 | p99 | max | timeouts (limit) |
|---|---:|---:|---:|---:|---:|---:|
| framing | 34 | 4.1 | 81.0 | 106.9 | 110.6 | 0 |
| ideation | 78 | 14.1 | 49.6 | 88.0 | 104.8 | 0 (3 schema errors) |
| feasibility | 64 | 16.2 | 54.1 | 258.4 | 290.1 | 2 (300 s) |
| azure_lead | 35 | 10.3 | 51.8 | 81.1 | 83.0 | 0 |
| foundation | 79 | 5.7 | 19.1 | 77.6 | 91.2 | 9 (120 s) |
| identity_access | 107 | 6.0 | 17.4 | 104.1 | 111.4 | 14 |
| non_functional_targets | 103 | 6.3 | 13.0 | 39.8 | 41.7 | 8 |
| edge | 76 | 7.1 | 22.6 | 116.0 | 117.0 | 5 |
| compute_infra | 72 | 6.9 | 20.1 | 72.5 | 118.1 | 6 |
| ai_platform | 31 | 6.5 | 48.9 | 93.7 | 103.9 | 2 |
| data / integration / security_compliance | 4 / 4 / 5 | 10–16 | | | 14.7 / 48.8 / 25.1 | 2 / 2 / 2 |

What latency follows:
- **The final structured answer, not the input context.** Every grounded run has the same shape:
  12 research calls of 3–77 s, then one final-answer call that is the slowest in the run.
  - ideation finals: 61–105 s
  - feasibility finals: 240, 273, 290, 300+ and 300+ s
  - framing finals: 76–111 s, with a prompt of only about 6k characters

  The two longest feasibility finals sit just under the old 300 s limit.
- **Context size correlates weakly.** In 68855f10's first ideation run the context grew from 1k to 257k
  characters (about 64k tokens) across 12 turns, yet per-turn model time was 32, 26, 62, 39, 21, 32,
  49, 45, 64, 24, 14, 10 s. Pearson r between call index and latency in the grounded stages is
  between -0.29 and +0.18.
- **Specialists slow down as their runs go on** (r = 0.24 to 0.49 in c6366827; the first third of
  calls averages 4–6 s, the last third 16–39 s). This is confounded with rising load and with the
  later write_file turns, which have large outputs.
- **Specialist latency is bimodal, not a long tail.** Of 531 specialist attempts, 470 finished in
  60 s or less, only 11 succeeded between 60 and 120 s, and 50 hit the 120 s limit. A smooth tail
  would put many more calls in the 60–120 s band, so these timeouts look like hung requests rather
  than slow ones.

## 3. Why one ideation or feasibility agent takes 9–19 minutes

From the audit (68855f10) and the call sequences (all cases):

| run | research turns | tools | tools per turn | context at the end | model time in turns | final call |
|---|---:|---:|---:|---:|---:|---:|
| framing run 1 / 2 / 3 | 1–2 | 5 each | 1–5 | 5–7k chars | 2–7 s | 99 / 83 / 76 s |
| ideation run 1 | 12 (the cap) | 72 (66 fetch/search) | 6 | 257k chars | 418 s | 105 s |
| ideation revision run | 12 (the cap) | 35 | 2–4 | 131k chars | 105 s | 83 s |
| feasibility run 1 | 12 (the cap) | 47 | 4 | 142k chars | 534 s | 300 s timeout, then 300 s timeout |

How the grounded stage time breaks down, summed over all 6 ideation and feasibility instances
(4,637 s in total):

| component | seconds | share |
|---|---:|---:|
| first-run research turns (12 per run) | 1,895 | 41% |
| first-run final answer, including schema repairs and timeouts | 1,528 | 33% |
| revision run: research turns again | 703 | 15% |
| revision run: final answer | 511 | 11% |

The mechanisms in the code:
1. **The full tool-turn cap is always used.** `ToolTurnLimitMiddleware` (`src/csa/hooks/policy.py`)
   hides research tools only after `max_tool_turns` (12) research turns, and the model never stops
   on its own: every one of the 11 grounded runs (5 ideation, 6 feasibility) used exactly 12.
   - ideation issues 6 parallel tool calls per turn (72 tools, 85 page fetches in one case)
   - feasibility issues 4 per turn
   - research turns take 25–45 s each, so the cap alone costs 4–9 min
2. **A failed check re-runs the whole agent, research included.** In `run_grounded`
   (`src/csa/stages/grounded.py`), when the defect check (guardrails, `evidence_defects`, stage
   checks) finds anything, the revision is a second `ctx.runner.run(...)` with the full toolset and a
   fresh conversation. It researches for another 12 turns before answering. All 5 completed
   ideation and feasibility stages needed this revision, at 189–367 s each.
3. **Schema repairs add extra calls on top.** In `LangChainAgentRunner.run`
   (`src/csa/runtime/runner.py`), a schema failure appends a revision prompt and calls the model
   again, up to `max_schema_revisions: 2` times. In this run:
   - ideation repairs cost 11–21 s (MultipleStructuredOutputsError and StructuredOutputValidationError)
   - one feasibility final ran 273 s and then failed validation, and its repair took 118 s
4. **The feasibility final output is very large.** `FeasibilityOutput` holds every DecisionRecord
   with evidence quotes. Its finals took 240–300 s, which is consistent with output-bound
   generation, and the stage has no limit on record count or quote length.
5. **Framing runs three times per case.** `ask_missing_facts` pauses twice
   (`max_clarification_rounds: 2`). The eval answers "No further detail is available" both times, and
   framing then re-runs from scratch, including the same `load_skill` call and similar searches.
   - framing costs 250–295 s per case
   - 2 of the 3 runs add no information
6. **Grounded stages never compact their context.** `middleware_for` (used by the runner factory in
   `src/csa/context.py`) has no `ContextCompactionMiddleware`. Only specialists get it, in
   `src/csa/cloud/specialists.py`. Ideation therefore re-sends up to 257k characters every turn,
   about 1.7M characters of input per run. This costs money more than time (see section 2).
7. **Tool execution is not the bottleneck.** Tool execution is 64 s of 543 s in ideation run 1
   (12%). Model time is 88% or more.

## 4. Duplicate work

| kind | evidence |
|---|---|
| Identical tool calls (same tool and args), within 68855f10 | 169 calls, 167 unique. Only `load_skill requirement-elicitation` repeats, once per framing run (3×). |
| Same page with a different query | 102 `fetch_official_page` calls hit only **43 unique URLs**. One URL (`azure-sql/database/free-tier`) was fetched 15 times, and `overview-managed-identity` 8 times. The `ToolCacheMiddleware` key is the full args including `query` (`src/csa/hooks/cache.py`), so each new query is a cache miss. |
| Fetches that missed | 45 of 102 fetches (44%) returned `matched: false`: the query found no passage on the page. The model then retries the same URL with a new query. |
| Same URL across roles | 4 URLs were fetched by both ideation and feasibility in the same case. |
| Repeated agent runs | Every case ran framing 3× and ideation and feasibility 2× each (revision). That is 7 agent runs where 3 would do. |
| Repeated specialist work | Specialists made 47–66 model calls each (for example identity_access 66, foundation 63), but one invocation can make at most 24 tool turns plus a final answer. This implies re-delegation. With 2 attempts per request, two timeouts in a row raise `AllModelsFailed`. `SpecialistFailureMiddleware` then tells the lead to "delegate again once, after the others", which restarts that specialist from scratch. There were 13 back-to-back timeout pairs inside specialists. |
| Across cases | Not measurable: only one audit trail. The stage cache keys on `payload_hash(user)`, so different cases never share entries. |

## 5. cloud_design concurrency

Specialists ran in **waves**. Within a wave they overlapped, but the waves themselves ran one after
another:

| case | wave | specialists | start (min) | end (min) |
|---|---|---|---:|---:|
| c6366827 | 1 | foundation, non_functional_targets | 29.0 | 37.8 (foundation) |
| c6366827 | 2 | compute_infra, edge, ai_platform, identity_access | 38.8 | 65–74 |
| c6366827 | 3 | data, integration, security_compliance | 68.7 | still running at stop |
| 198d8406 | 1 | edge, foundation, identity_access, compute_infra, non_functional_targets | 31.8 | compute 36.3; others 58–74 |

- **Concurrency estimate.** The mean number of model calls in flight was 1.97 for 198d8406 and 2.51
  for c6366827, with an estimated peak of 8 and 11.
  - process-wide mean 3.9; the semaphore (12) was at or near full in only about 3% of samples
  - so concurrency is limited by the waves, not by `max_concurrent_model_calls`
- **The cause is the lead prompt.** `src/csa/prompts/azure_lead.md` tells the lead to "Batch 4-5
  independent specialists in parallel per turn". The lead's next turn waits for the slowest `task`
  in the batch, so each wave lasts as long as its straggler: identity_access ran for about 35 min in
  c6366827. Re-delegated specialists queue "after the others", which adds a serial tail.
- **c6366827's lead made only 8 calls in 40 min**, so it spent almost all of that time blocked on
  specialist waves.

## 6. Timeouts

- **Distribution: 52 in total.**
  - 2 in feasibility (68855f10, 300 s each, back to back)
  - 50 in cloud specialists (120 s each)
  - none in the leads
- **They are bursty.** 32 of 52 (62%) fell in 6 bursts of 3–9 timeouts within a few log lines (about
  2 min). The bursts span both threads and up to 6 roles at once, for example 9 timeouts across
  ai_platform, compute_infra, edge, foundation, identity_access and non_functional_targets around
  minute 62.
- **They cluster late.** 42 of 52 started after minute 50, when in-flight calls rose to 6–8. Per
  5-minute bucket, the share of calls that timed out went from 0% (minutes 0–30) to about 20%
  (minutes 60–75).
- **This is not a full provider outage.** During each timeout window other calls still finished
  (median 18, minimum 9). The picture is partial provider degradation: individual connections hang
  under load. The bimodal specialist latency (section 2) supports this.
- **Did failed calls carry long outputs?**
  - feasibility: probably yes. Its timeouts were the final-answer call, which needed 240–290 s
    when it succeeded in the other cases.
  - specialists: probably not. Successful attempts top out at 104–118 s against the 120 s limit, but
    only 11 calls landed between 60 and 120 s.
  - this cannot be confirmed: model_call logs no token counts.
- **Retry outcome.** After a specialist timeout, the next attempt by the same role succeeded 28 times
  and timed out again 13 times. The 13 double timeouts become `AllModelsFailed` and throw away the
  specialist's whole run.

**Effect of the in-flight timeout changes** (current working tree: first attempt 60 s for
specialists and 90 s for framing, ideation and feasibility, ×2 escalation, 240 s ceiling, 3 attempts):
- **Specialists gain.** About 50 hangs would be cut at 60 s instead of 120 s, saving roughly 3,000 s
  of model time. The cost is 11 slow-but-successful calls (60–118 s) that would be cut and retried.
- **Feasibility regresses.** Successful feasibility finals took 240 s and 290 s, and one took 273 s
  before a schema error. Under 90 → 180 → 240 s, the 290 s final would fail all three attempts
  (510 s wasted, then `AllModelsFailed`), and 240 s is at the edge. Either feasibility's ceiling
  stays at 300 s or more, or its output must shrink (mitigation M3) before the new limits ship.
- **Framing and ideation finals.** Finals of 76–111 s exceed the 90 s first attempt in 4 of 13
  cases, which costs 90 s per retry.

## Mitigation plan (ordered by minutes saved on the critical path)

The critical path is the slowest case. The timeout escalation, the 3-attempt cap and the per-stage
deadlines are being implemented separately and are taken as given here.

**M1. Fan out every specialist at once, and stop throwing away failed ones.** Saves about 15–25 min
per case in cloud_design. Medium risk.
- *Cause*
  - the lead's 4–5-per-turn waves, each gated by its slowest specialist
  - restart-from-scratch re-delegation after `AllModelsFailed`
- *Evidence*
  - in-flight per case was 2.0–2.5
  - wave 3 in c6366827 started at minute 68.7
  - specialists made 47–66 calls against a cap of about 25 per invocation
  - 13 double timeouts
- *Fix*
  - `src/csa/prompts/azure_lead.md` (and aws/gcp): "delegate every listed specialist in ONE turn".
    Better, launch the specialists directly with `asyncio.gather` in `cloud_design_node`
    (`src/csa/cloud/design_agent.py`) and keep the lead for assembly only.
  - In `SpecialistFailureMiddleware`, re-delegate immediately and keep the files already written,
    rather than waiting until after the others.
  - Raise `max_concurrent_model_calls` to about 24 only if the provider tolerates it.
- *Risk*
  - a larger burst of concurrent requests, and the late-run hangs were load-correlated
  - the lead loses the ability to pass early results to later groups. Check whether wave ordering
    was deliberate, for example foundation feeding the others.

**M2. Make the grounded revision cheap.** Saves 3–6 min per case (ideation plus feasibility).
Low–medium risk.
- *Cause:* `run_grounded` re-runs the full tool agent, with 12 more research turns, whenever any
  defect is found.
- *Evidence:* 5 of 5 completed stages ran a revision, costing 1,214 s in total (189–367 s each).
- *Fix:* run the revision with `tools=()` (defects list plus previous answer only), or with a small
  budget, for example only `fetch_official_page` and `verify_claim` under a 2–3 turn cap. This needs a
  per-call turn cap such as a new `resilience.revision_tool_turns: 3` passed through
  `middleware_for`. Also log the defect list, so the cause of the 100% revision rate can be fixed at
  the prompt.
- *Risk:* evidence defects (a quote not found on the page) may need one fetch to fix. Keep 2–3
  turns, not zero, for evidence defects.

**M3. Shrink the feasibility final output.** Saves 2–4 min per case, and prevents the failure that
killed 68855f10. Low risk.
- *Cause:* the final structured answer runs 240–300 s or more.
- *Evidence*
  - 68855f10 lost 600 s, and the case, to two 300 s timeouts
  - the other finals took 240, 273 and 290 s
  - under the new 240 s ceiling, the 290 s final would fail
- *Fix*
  - in `FeasibilityOutput` (`src/csa/stages/feasibility.py`), cap records (for example
    `max_length=6`) and evidence quote length, and say so in the prompt
  - before the final call, compact tool results into an evidence list. Add
    `ContextCompactionMiddleware` to `middleware_for` in `src/csa/hooks/stack.py`, which already
    exists for specialists.
  - until this lands, set `role_timeouts.feasibility` to at least 300 or exempt it from the 240 s
    ceiling
- *Risk:* fewer records per stage, though the downstream design re-derives records anyway.

**M4. Lower the research-turn caps per role.** Saves 3–6 min per case. Medium risk.
- *Cause:* every grounded run uses the full 12 research turns, at 25–45 s each.
- *Evidence*
  - 11 of 11 grounded runs used exactly 12 turns
  - ideation fetched 85 pages but only 43 unique URLs, with 44% unmatched queries
- *Fix*
  - add `resilience.role_tool_turns: {framing: 3, ideation: 5, feasibility: 6}` and read it in
    `middleware_for` instead of the global `max_tool_turns`
  - reduce specialists to 8 research turns
- *Risk:* thinner evidence, and so more defects. Pair with M6 so each fetch returns more of the
  page.

**M5. Stop re-running framing after an empty clarification.** Saves about 2.5–3 min per case. Low
risk.
- *Cause:* framing re-runs in full after each of two clarification rounds.
- *Evidence:* 3 runs per case, 250–295 s in total, and the answer was a fixed "no further detail".
- *Fix*
  - in `framing_node` (`src/csa/stages/framing.py`), on a rerun pass the previous brief plus the
    answer with `tools=()`
  - or set `CSA__REVIEW__MAX_CLARIFICATION_ROUNDS=1` for evals
- *Risk:* low. Real users' answers still feed back in.

**M6. Cache pages by URL rather than URL plus query.** Saves about 1 min per case directly, more
when combined with M4. Low risk.
- *Cause:* the same page is re-fetched for every new query, and 44% of queries match nothing.
- *Evidence:* 102 fetches for 43 URLs; one URL fetched 15 times.
- *Fix:* in `ToolCacheMiddleware`, cache the raw page by normalised URL and extract passages per
  query. On a miss, return the page outline or section headings instead of nothing, so the model
  stops re-querying.
- *Risk:* low.

**M7. Make hangs observable and detect them earlier.** No minutes saved by itself; it is what lets
the next run be diagnosed. Low risk.
- *Cause:* nothing distinguishes a hung request from a long generation.
- *Evidence:* bimodal specialist latency, and bursts of 9 timeouts across both threads.
- *Fix:*
  - log input and output tokens and the semaphore wait on `model_call` (usage is already read in
    `BudgetMiddleware._model_usage`)
  - with streaming, use an idle (time-between-tokens) timeout instead of a total timeout
- *Risk:* low.

**M8. Compact the context in grounded stages.** No direct time saving (latency barely tracks
context); it cuts input tokens by more than half. Low risk.
- *Cause:* the grounded stages have no compaction.
- *Evidence:* context reaches 257k characters, about 1.7M characters of input per ideation run.
- *Fix:* add `ContextCompactionMiddleware` to `middleware_for`.
- *Risk:* low.

### Projected critical path

The case after the fixes is an estimate. The stages after cloud_design have never been measured.

| stage | observed (slowest case) | after M1–M6 plus the in-flight timeout work |
|---|---:|---:|
| framing | 4.9 min | 1.7 min |
| ideation | 12.5 min | 4–5 min |
| feasibility | 19.3 min (failed) | 6–7 min |
| cloud_design | >45 min (unfinished) | 15–20 min |
| cost_review, review_board, external review, planning, composer | not reached | unknown; about 12–15 min would remain |
| **total** | >74 min | **about 40–48 min** |

The 45 min target is reachable only if M1–M5 all land, and the post-design stages must fit in about
12 minutes. Measure them in the next run, with M7 logging enabled, before committing to the target.
