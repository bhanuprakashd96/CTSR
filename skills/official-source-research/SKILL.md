---
name: official-source-research
description: Research procedure for grounding every design fact in official sources first, then verified community evidence. Use before stating any capability, limit, price, SLA, region, launch stage or lifecycle.
---
# Official-source research

Model memory is never evidence. Every fact you rely on comes from a source retrieved in this run.

## Procedure
1. **Search the docs MCP** with the query templates from the source map for the cloud and area.
2. **Confirm on the specific official pages.** Open the exact page for each decision-critical fact
   (docs page, pricing page, quotas page, SLA page, launch-stage page). A search snippet is a lead,
   not confirmation.
3. **Models: read both surfaces.** For a Google model, read the Gemini API / AI Studio page
   (capabilities, newest releases) and the Vertex AI model page (enterprise availability, regions,
   quotas, SLA, pricing). Cite both and state which surface the design uses and why; enterprise
   production normally means Vertex AI. For other providers cite the provider's own model page.
4. **Check release notes** (product release notes, support bulletins, launch-stages page) for
   deprecation, retirement and preview status. A model or service with a retirement date inside the
   design horizon is flagged.
5. **Search community blogs and forums** (Medium, dev.to, MarkTechPost, Stack Overflow, vendor
   forums) for real-world gotchas, patterns and benchmarks. They feed ideation and failure modes;
   they do not settle facts.
6. **Verify.** Run `verify_claim` for any decision-critical fact taken from a community source. If an
   official source confirms it, attach that evidence. If not, keep it `community_unverified` and say
   so in the record.

## Evidence kinds per decision type
| Decision type | Required evidence kinds |
|---|---|
| Any GCP service | `docs`, `launch_stage` |
| Billable service | + `price` |
| Scale-sensitive (throughput, storage, QPS) | + `quota` |
| Availability claim | + `sla` |
| Data residency applies | + `region` |
| Model choice | `model` (both surfaces where applicable), `release_notes`, `price`, `region` |
| Open-source or third-party pick | `oss` (registry and repository facts) or vendor-domain `docs`, plus `price` where public |
| Standards claim | `standard` |
| Imported client material | `document` |

A preview-stage service is not recommended for enterprise production without an explicit defence in
the decision record.

## Quality signals for community posts
Weigh each post by: **author** (named, with relevant standing), **date** (recent; older than the
configured maximum age counts for little, and any post predating the relevant release counts for
nothing), **cites official docs** (links to the page it relies on), and **agrees with official
docs**. Record author and publish date on the evidence. A single anonymous or undated post is never
enough for a decision-critical fact.

## Rules
- Official wins over community; note the conflict when they disagree.
- Evidence you cannot obtain is written `UNVERIFIED`; never drop it, never fill it from memory.
- Strip tracking parameters from URLs before recording them.
- Record the retrieval time with every fact.
