---
name: arc42-document
description: Assemble the architecture description using the arc42 section structure, filling each section from the design's decision records, diagrams and analyses.
---
# arc42 architecture document

Fill the twelve arc42 sections from existing artefacts; do not restate what a linked record already
says, link it.

1. **Introduction and goals**: the brief's goal, top quality goals, stakeholders.
2. **Constraints**: technical, organisational and regulatory, including profile and standards.
3. **Context and scope**: business and technical context; the overview diagram.
4. **Solution strategy**: the chosen approach and the key decisions that shape everything else.
5. **Building block view**: the layered stack table and the container/component views.
6. **Runtime view**: the key sequence diagrams (request path, failure and recovery paths).
7. **Deployment view**: network and deployment topology, environments, regions.
8. **Cross-cutting concepts**: identity, security, observability, resilience, data handling, cost
   governance.
9. **Architecture decisions**: the decision records, grouped by layer, with dissent preserved.
10. **Quality requirements**: quality tree with measurable scenarios drawn from the NFRs and SLOs.
11. **Risks and technical debt**: open risks (including unresolved objections verbatim), assumptions
    with flip conditions, items marked `UNVERIFIED`.
12. **Glossary**: terms and abbreviations.

## Rules
- Every claim links to a decision record id or evidence.
- Keep sections short; a missing section is stated "not applicable, because ...".
- Record the pack and prompt versions used so the document is reproducible.
