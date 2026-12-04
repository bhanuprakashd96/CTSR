---
name: stride-threat-modelling
description: Produce a STRIDE threat model per component and per data flow, plus a data classification inventory, with a mitigation and record link for every threat.
---
# STRIDE threat modelling

## Procedure
1. Take the component list and the connection list from the diagram views. Every component and every
   data flow is a target.
2. For each target, ask the six questions:
   - **S**poofing: can someone pretend to be this identity or service?
   - **T**ampering: can data or config be modified without authorisation?
   - **R**epudiation: can an actor deny an action; is there an audit trail?
   - **I**nformation disclosure: can someone read what they should not?
   - **D**enial of service: can availability be exhausted (rate, size, cost)?
   - **E**levation of privilege: can someone gain rights they were not granted?
3. Record only threats that apply; for a category that does not, skip it rather than pad. For each
   threat: id, target, STRIDE letter, description, mitigation (a specific control or service), and
   the decision record ids that implement it.
4. Cover AI-specific paths where models or agents are present: prompt injection through tool
   results, data exfiltration through model output, tool misuse.
5. Build the **data classification inventory**: each data class with classification (public,
   internal, confidential, restricted), the stores that hold it and the flows that carry it.

## Rules
- Mitigations name a mechanism (for example workload identity, VPC Service Controls, CMEK), grounded
  in the decision records, not a wish.
- A threat whose mitigation is accepted risk says so and names the owner.
- Re-run after every design change; the threat model is regenerated, not patched.
