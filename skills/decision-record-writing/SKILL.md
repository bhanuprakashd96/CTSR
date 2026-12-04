---
name: decision-record-writing
description: Write a decision record that defends one choice against real alternatives, with evidence, requirement links, control conformance and the condition under which the choice flips.
---
# Decision-record writing

A recommendation without a valid record is sent back.

## Fields and how to fill them
- **question**: the single decision being made, phrased as a question.
- **chosen**: name plus exact SKU, version or tier. "Cloud Run" is not enough; say the generation,
  CPU/memory class, min instances, as relevant.
- **why**: tied to this requirement's numbers and constraints (cite `NFR-` ids), not generic merits.
- **alternatives**: at least two real contenders, each with a `why_rejected` specific to this
  requirement. "More complex" is not a reason; "needs a team that operates GKE nodes, and the brief
  says a team of two" is.
- **flips_when**: the measurable condition under which an alternative wins (a threshold, a price
  change, a compliance change).
- **how**: how it connects to adjacent components (protocols, identity, network path).
- **who**: who operates it: managed service versus team burden.
- **cost_impact**: from live pricing, with the tier and unit.
- **evidence**: the kinds the source map requires for this decision type, each with source URL and
  retrieval time.
- **requirement_ids**: at least one. A record with no requirement is an orphan.
- **launch_stage**: for a preview service, write an explicit defence in `why`.
- **model_surface** and both surface citations for a model decision.
- **controls_satisfied / controls_deviated**: ids of applicable guardrail controls. Each deviation
  states the reason and a compensating measure.

## Not-needed records
If an area genuinely does not apply, write a record with `not_needed` set, the reason, and the
condition that would make it needed.

## Checks before handing back
- Would a reviewer be able to answer "why not X?" from this record alone?
- Is every number traceable to evidence or to a labelled assumption?
- Does any claim rest only on community evidence? Mark it `community_unverified`.
