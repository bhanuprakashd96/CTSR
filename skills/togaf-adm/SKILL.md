---
name: togaf-adm
description: Apply the TOGAF Architecture Development Method phases as a checklist for enterprise fit, mapping each phase to the stage where its output is produced.
---
# TOGAF ADM as a checklist

Use the ADM to check enterprise fit; do not run it as a ceremony. For each phase, name the artefact
that already answers it or record a gap.

| Phase | Question | Where answered |
|---|---|---|
| Preliminary | Which principles, standards and SOPs govern this? | Org profile, standards packs |
| A. Vision | What business outcome and scope? Who are the stakeholders? | Requirement brief |
| B. Business | Which processes and capabilities change? | Brief, approach |
| C. Information systems | Which data entities, applications and flows? | Data layer, integration, data classification |
| D. Technology | Which platform, network and runtime? | Cloud design, decision records |
| E. Opportunities and solutions | What alternatives, build versus buy, reuse? | Ideation, feasibility |
| F. Migration planning | In what order does it ship, with what dependencies? | Rollout outline |
| G. Implementation governance | How is conformance to the design assured? | Standards conformance, review |
| H. Change management | How does the design evolve? | Refinement, versioned records |
| Requirements management | Is every decision traceable to a requirement? | Traceability |

## Rules
- Reuse before new build: name existing enterprise services or patterns considered.
- Flag lock-in and exit paths for the enterprise architect.
- A gap becomes an assumption or an open risk, never silence.
