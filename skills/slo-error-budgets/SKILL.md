---
name: slo-error-budgets
description: Define SLIs, SLOs, error budgets and burn-rate alerts from the availability and latency requirements, and check that the architecture can meet them.
---
# SLOs and error budgets

## Procedure
1. For each user-facing journey pick **SLIs**: availability (good requests over total) and latency
   (share of requests under a threshold), plus freshness or correctness where it matters.
2. Set the **SLO** target from the requirement, not from habit. Show the arithmetic:
   error budget = (1 - target) x window. For example 99.9% over 30 days leaves 43.2 minutes.
3. Check feasibility: the SLO cannot exceed the composite availability of its serial dependencies.
   Multiply the documented SLAs of the services in the critical path (cite each SLA page) and flag a
   target above that product; show how redundancy (multi-zone, multi-region) lifts it.
4. Define **burn-rate alerts** on multiple windows, for example a fast burn that pages and a slow
   burn that raises a ticket; state the thresholds as multiples of the allowed burn and justify them.
5. Name the owner, the dashboard, the runbook link and the escalation for each alert; alert on
   symptoms (error rate, latency), not causes.
6. State the **error-budget policy**: what happens when the budget is spent (freeze features, focus
   on reliability).

## Rules
- Latency targets use percentiles from histograms; never average percentiles.
- An availability claim needs `sla` evidence for every service it depends on.
- Link every SLO to its requirement id and to the monitoring and alerting decision records.
