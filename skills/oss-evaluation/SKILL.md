---
name: oss-evaluation
description: Evaluate open-source frameworks and tools against managed alternatives using registry and repository facts for release recency, licence and maintenance, never memory.
---
# Open-source evaluation

## Facts to retrieve (never from memory)
- **Release recency**: latest release and its date from the package registry (for Python, the PyPI
  JSON API) and the repository's releases.
- **Maintenance activity**: recent commits, open versus closed issue trend, number of active
  maintainers, response time on issues, from the repository.
- **Licence**: the declared licence from the registry and the repository file. Flag AGPL, SSPL,
  BSL and "source available" licences for the compliance stakeholder.
- **Adoption signals**: downloads, stars and named production users; treat as weak signals.
- **Security posture**: published advisories and the project's disclosure policy.

## Compare against
Always include the cloud-native managed option. Compare on: fit to requirements, operational burden
(who patches, scales, upgrades), team skills, lock-in and exit cost, total cost including the people
time, and the licence risk.

## Rules
- Use vendor-registry domains for third-party facts; community posts give gotchas, not facts.
- A project with no release in the configured maximum age, or one maintainer and rising unanswered
  issues, is recorded as a maintenance risk with a mitigation or a rejection.
- An open-source pick carries `oss` evidence for each fact and states what "managed" would have
  cost, so the trade-off is visible.
- Unobtainable facts are written `UNVERIFIED`.
