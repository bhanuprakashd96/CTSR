---
name: fmea
description: Failure-mode and effects analysis so the design is robust on the first attempt; every component and connection gets entries, and all 28 failure categories are covered or justified.
---
# FMEA

## Coverage rules
- At least one entry for **every component and every connection** in the diagram views.
- Every one of the 28 categories is either addressed by at least one entry or listed as not
  applicable with a reason.
- Each entry names all of: failure and trigger, likelihood (low, medium, high), blast radius,
  **detection** (the specific alert or metric), **mitigation** (the pattern or service), **recovery**
  (how it returns to service) and **test** (unit, load, chaos or game-day) that proves it.

## The 28 categories
dependency_outage, dependency_slowness, regional_zonal_outage, quota_exhaustion,
retry_storm_cascade, duplicate_messages, out_of_order_messages, poison_messages,
partial_workflow_failure, data_corruption, schema_drift, data_loss, capacity_spike, cold_start,
cost_runaway, secret_cert_expiry, bad_deploy, config_drift, failed_rollback,
model_provider_outage, model_deprecation, hallucination, prompt_injection, unsafe_output,
evaluation_drift, credential_leak, data_exfiltration, edge_case_inputs.

## Procedure
1. Walk each component, then each connection; for each, pick the categories that can occur there.
2. Ground mitigations in the decision records (timeouts, retries with backoff, circuit breakers,
   idempotency keys, dead-letter queues, quotas, multi-zone) and say which record provides it.
3. Prefer real-world failure patterns found in official reference architectures and vetted
   community post-mortems; mark community-only claims `community_unverified`.
4. Add edge-case inputs (empty, oversized, malformed, multilingual, adversarial, concurrency,
   boundary) with the expected behaviour and a test.
5. Propose resilience tests (unit, load, chaos, game-day, failover, restore) with a hypothesis and
   success criteria.

## Rules
- A weak detection ("monitor it") or a mitigation with no mechanism is a defect; name the metric.
- Regenerate after any design re-run.
