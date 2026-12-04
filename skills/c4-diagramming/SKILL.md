---
name: c4-diagramming
description: Draw the design as a linked set of C4-style views, one overview plus detail views, with every node mapped to a decision record and nothing orphaned.
---
# C4 diagramming

## View set
- **One overview** showing the whole system end to end, from the user and authentication to output
  delivery. Where detail will not fit, use group nodes that expand to a detail view.
- **Detail views** as many as the design needs: request path, data and ETL pipeline, AI inference
  path, identity and security boundaries, CI/CD and release, observability and incident response,
  network and deployment topology, DR and failover, plus sequence diagrams for key flows.

## Levels
Use C4 vocabulary: context (people and external systems), containers (deployable services and data
stores), components (inside one container) as needed. Keep each view to a size a person can read.

## Mechanical completeness rules
1. Every decision record that is not `not_needed` appears in at least one view.
2. Every node maps to a decision record by id. External actors (users, third-party systems) are the
   only exception and are marked external.
3. Every group node's `expands_to` names an existing detail view.
4. Every detail view is reachable from the overview.
5. No orphan nodes: each node has at least one edge.
6. Every edge is labelled with protocol or data and, where relevant, direction of the call.

## Style
Label nodes with the exact service name from the record, not a generic role. Group by trust boundary
or network zone. Show the failure-relevant edges (queues, retries, fallbacks) so the FMEA can name
every connection.
