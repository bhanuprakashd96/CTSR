---
name: requirement-elicitation
description: Turn a business request into a Requirement Brief with measurable non-functional targets, stated assumptions and only the clarifying questions a human alone can answer.
---
# Requirement elicitation

## Procedure
1. Restate the business goal in one sentence: who benefits, what changes, how success is measured.
2. Extract functional requirements as short, testable statements. Give each a stable id (`FR-1`, ...).
3. Extract non-functional requirements and give each a number and unit where one is knowable:
   scale (users, requests per second, data volume, growth), latency (p50/p95/p99), availability and
   RTO/RPO, data residency, compliance regimes, budget, team skills, timeline. Ids: `NFR-1`, ...
4. Check the list against the coverage checklist. For every area the request is silent on, record an
   explicit assumption, not a gap.
5. Split missing facts into two groups:
   - **Critical**: no safe assumption exists (a regulatory regime, a hard budget ceiling, whether
     personal data is involved). Ask the architect, one question per fact, with the options you see.
   - **Non-critical**: state a conservative assumption with the reason and what would change it.
6. Note any cloud named in the request. Stage 1 designs for GCP only; if AWS, Azure or no cloud is
   named, say so visibly and continue with GCP.

## Rules
- Never invent a number the requester did not give; label derived numbers as assumptions with the
  arithmetic shown.
- Keep questions few. More than three open questions means the framing is too vague: ask the three
  that change the design most.
- Every requirement keeps its source: the request text, an imported document, or an assumption.
- Constraints from the organisation profile are requirements, not suggestions.

## Output
A brief with: goal, in/out of scope, functional requirements, non-functional requirements with
targets, constraints, assumptions (each with its flip condition), and open critical questions.
