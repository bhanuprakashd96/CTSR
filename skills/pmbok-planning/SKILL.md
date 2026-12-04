---
name: pmbok-planning
description: Produce a rollout outline, dependency map and risk register for the design using PMBOK planning practice, phased by value and risk.
---
# PMBOK-style planning

## Rollout outline
1. Break delivery into phases that each release usable value; foundation (resource hierarchy,
   identity, network, CI/CD) comes first, then the thinnest end-to-end slice, then breadth.
2. For each phase: scope, entry and exit criteria, the decision records it implements, the
   environments it touches and the rollback plan.
3. Map dependencies between phases and on external parties (approvals, vendor onboarding, data
   access, quota increases). Mark the critical path.
4. Estimate effort as ranges with the team shape assumed, and say what the estimate excludes.

## Risk register
Each risk: id, description, cause, likelihood, impact, owner, response (avoid, mitigate, transfer,
accept), trigger and the linked decision or failure-mode id. Include open objections and
`UNVERIFIED` facts as risks. Quota lead times and preview-stage services are standard entries.

## Rules
- Ground durations in stated assumptions; no false precision.
- Every phase ends with a verification that proves its exit criteria.
- Sequence risk-reducing work (proofs of concept for the riskiest assumption) early.
