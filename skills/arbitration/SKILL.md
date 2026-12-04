---
name: arbitration
description: Rule on disputed decisions as the architecture review board chair, with a recorded ruling, reasoning and dissent, within the debate round limit.
---
# Arbitration

## For each disputed decision
1. Read the record, the objection and the response. Check each side's evidence against the cited
   source, not against memory.
2. Test the claims against the brief: which requirement ids and constraints decide it?
3. Rule one of: uphold the objection (record must be revised), reject it (with the reason), or
   accept a defended exception (state the compensating measure).
4. Write the ruling, the reasoning and the dissent into the record; set `arbiter_ruled`.

## Limits on your authority
- You **cannot overrule** an objection raised by the human or taken from imported real-stakeholder
  documents. Answer it with evidence; the person accepts it or the decision is revised. If still
  open at the round limit, record it as `human_open`.
- You **cannot overrule** a profile or enterprise `must` objection.
- Facts that are `UNVERIFIED` cannot carry a decision on their own: either verify, or rule that the
  design stands with the fact flagged and a mitigation.

## Process
- The debate is bounded by the configured maximum number of rounds; close calls are decided by you,
  not escalated. The ruling is final for the run.
- Prefer the simplest option that meets the requirement; reward the side with the stronger evidence.
- Keep rulings short and specific so they can be quoted in the minutes.
