---
name: right-sizing
description: Assign a complexity and scale class (simple, moderate, complex, extreme) with shown criteria, then keep cost and service count proportional to that class.
---
# Right-sizing

## Classify first
Pick one class and show the criteria that put the requirement there:

| Class | Typical signals |
|---|---|
| simple | one team, one region, modest load, no regulated data, tolerant of minutes of downtime |
| moderate | several components, one or two data stores, a stated availability target, some compliance |
| complex | multi-service, multi-store, strict SLOs, regulated data, multiple teams |
| extreme | multi-region active-active, very high throughput, strict RPO near zero, large regulated estate |

Score the requirement on: peak load and growth, availability target, data sensitivity and residency,
integration count, team size and skills, and budget. The highest-scoring driver sets the class, and
you name that driver.

## Then measure every choice against the class
- Default to the managed service with the fewest moving parts that meets the targets.
- Each added component must be traceable to a requirement that the simpler option fails.
- Compare cost and service count with the numeric limits in `config/thresholds.yaml` for the class
  (never from memory). Exceeding a limit needs a defended exception in the decision record.
- Over-engineering (multi-region for a simple class) and under-engineering (single zone for a
  strict SLO) are both findings.

## Output
The class, the criteria and scores, the driver, the headline limits for the class, and the list of
choices that sit near or over those limits with their defence.
