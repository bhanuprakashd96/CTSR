---
name: aws-cost-estimation
description: Estimate AWS cost from live Price List data at low, expected and peak tiers, with every line traceable to a unit price, a usage assumption and a retrieval time.
---
# AWS cost estimation

## Procedure
1. List every billable component from the decision records, including data transfer out, CloudWatch
   logs and metrics, NAT gateways and VPC endpoints, support, and Bedrock model tokens.
2. For each, call `aws_price_lookup` with the service code, region and a narrow query (usage type,
   instance type, storage class). Use the returned unit price, unit and effective date; record the
   source URL and retrieval time. Never use a remembered price.
3. State usage assumptions per tier (`low`, `expected`, `peak`) derived from the NFRs: requests,
   tokens, GB stored, GB transferred, hours running. Show the arithmetic.
4. Compute each line as unit price x usage; sum per tier. Keep sub-totals per layer.
5. Apply Savings Plans, Reserved Instances or Spot only when steady usage justifies the commitment,
   and show them as an option, not in the base figure.
6. Compare the expected tier with the budget in the brief and flag the margin. Name the three
   largest cost drivers and the lever for each.

## Rules
- A price older than the configured maximum age is re-fetched before use.
- A price you cannot obtain (including when `aws_price_lookup` returns `UNVERIFIED`) is written
  `UNVERIFIED` with an estimate range labelled as such.
- Include the cost of the guardrails the design needs (logging, WAF, KMS, GuardDuty), so the figure
  is not flattered.
- Cost runaway has a control: AWS Budgets alerts, quotas or caps, named in the FMEA.
