---
name: azure-cost-estimation
description: Estimate Azure cost from live Retail Prices data at low, expected and peak tiers, with every line traceable to a unit price, a usage assumption and a retrieval time.
---
# Azure cost estimation

## Procedure
1. List every billable component from the decision records, including egress bandwidth, Log
   Analytics ingestion and retention, NAT gateways and private endpoints, support plans, and
   Azure OpenAI or Foundry model tokens.
2. For each, call `azure_price_lookup` with the Retail Prices `serviceName`, the `armRegionName`
   and a narrow query (SKU, meter name, tier). Use the returned unit price, unit of measure and
   effective date; record the source URL and retrieval time. Never use a remembered price.
3. State usage assumptions per tier (`low`, `expected`, `peak`) derived from the NFRs: requests,
   tokens, GB stored, GB transferred, hours running. Show the arithmetic.
4. Compute each line as unit price x usage; sum per tier. Keep sub-totals per layer.
5. Apply Reservations, Savings Plans or Spot only when steady usage justifies the commitment, and
   show them as an option, not in the base figure. Retail prices are list prices: say so, and
   note that enterprise agreements change them.
6. Compare the expected tier with the budget in the brief and flag the margin. Name the three
   largest cost drivers and the lever for each.

## Rules
- A price older than the configured maximum age is re-fetched before use.
- A price you cannot obtain (including when `azure_price_lookup` returns `UNVERIFIED` or
  `INCOMPLETE`) is written `UNVERIFIED` with an estimate range labelled as such.
- Include the cost of the guardrails the design needs (logging, WAF, Key Vault, Defender for
  Cloud), so the figure is not flattered.
- Cost runaway has a control: Azure Cost Management budgets and alerts, quotas or caps, named in
  the FMEA.
