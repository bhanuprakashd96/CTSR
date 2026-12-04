---
name: tco-model
description: Build a multi-year total cost of ownership model combining cloud run costs, people and operations effort, licences and migration, for comparing managed, open-source and alternative options.
---
# TCO model

## Horizon
Use the configured `planning.tco_years` (default 3). Show year-by-year and total.

## Cost lines
- **Cloud run cost**: from the cost estimate, with the growth rate stated per year.
- **One-off**: build effort, migration, data load, security and compliance work, training.
- **People and operations**: on-call, patching, upgrades, incident handling, expressed as FTE
  fractions with a loaded rate stated as an assumption.
- **Licences and subscriptions**: third-party services, support plans, commercial licences.
- **Risk-adjusted items**: expected cost of outage or exit per the SLO and lock-in analysis, only
  where you can state the basis.

## Procedure
1. Build the base case for the chosen design from the live-price estimate.
2. Build the same model for the rejected alternatives that were close, so the comparison is fair
   (managed versus self-run, include the people cost of self-running).
3. Show sensitivity: growth +/- a stated percentage, and the one assumption that flips the ranking.
4. Report the break-even point if one option has high upfront and low run cost.

## Rules
- Every number is either evidence-backed or a labelled assumption with its owner.
- Do not present a figure more precisely than its inputs allow.
- Keep currency and date of pricing explicit.
