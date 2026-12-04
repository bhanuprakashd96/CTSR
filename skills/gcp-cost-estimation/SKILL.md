---
name: gcp-cost-estimation
description: Estimate GCP cost from live pricing at low, expected and peak tiers, with every line traceable to a unit price, a usage assumption and a retrieval time.
---
# GCP cost estimation

## Procedure
1. List every billable component from the decision records, including data egress, logging and
   monitoring ingestion, networking, support, and model tokens.
2. For each, get the unit price from the Cloud Billing Catalog API or the official pricing page,
   for the chosen region and SKU. Record source URL and retrieval time. Never use a remembered price.
3. State usage assumptions per tier (`low`, `expected`, `peak`) derived from the NFRs: requests,
   tokens, GB stored, GB transferred, hours running. Show the arithmetic.
4. Compute each line as unit price x usage; sum per tier. Keep sub-totals per layer.
5. Apply committed-use or sustained-use discounts only when the commitment is justified by steady
   usage and shown as an option, not baked into the base figure.
6. Compare the expected tier with the budget in the brief and flag the margin. Name the three
   largest cost drivers and the lever for each.

## Rules
- A price older than the configured maximum age is re-fetched before use.
- Price you cannot obtain is written `UNVERIFIED` with an estimate range labelled as such.
- Include the cost of the guardrails the design needs (logging, DLP scanning, WAF), so the figure is
  not flattered.
- Cost runaway has a control: budget alerts, quotas or caps, named in the FMEA.
