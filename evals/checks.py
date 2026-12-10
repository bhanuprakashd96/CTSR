"""Deterministic scoring checks of the evaluation harness (spec section 15).

A structural check returns the defects it found (empty when the design passes). The review
board's own rules are reused wherever they exist, so the harness measures what the board
enforces. The wording-sensitive checks (`fmea_recall`, `check_answer_consistency`) are lexical:
they compare significant word stems, not meaning.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

from langchain_core.messages import HumanMessage

from csa.deliverables.drawio import to_drawio
from csa.deliverables.layout import readability_defects
from csa.grounding.checks import DECISION_CRITICAL, model_surface_defects
from csa.grounding.gcp_models import PublisherModel
from csa.grounding.source_map import SourceMap
from csa.requirements.model import Requirement
from csa.requirements.trace import TraceIndex
from csa.review.critics import (
    conformance_defects,
    consistency_defects,
    coverage_defects,
    diagram_defects,
    fmea_defects,
    implementation_defects,
    model_defects,
    right_sizing_defects,
)
from csa.review.fact_check import quote_defects
from csa.schemas.decision import MIN_REJECTION_WORDS, UNVERIFIED, CoverageArea, DecisionRecord
from csa.schemas.design import AcceptedRisk, CloudDesign, ExceptionApproval
from csa.schemas.profile import OrgProfile
from csa.standards.conformance import ControlAssessment
from csa.standards.guardrails import check_hard_guardrails, violation_rule
from csa.standards.model import StandardsPack

MIN_REASON_WORDS = MIN_REJECTION_WORDS
STEM_LENGTH = 5
RECALL_OVERLAP = 0.5
REASON_OVERLAP = 0.5
UNRELATED_TURN = "Thanks. Separately, what is the expected monthly cost of this design?"
FLAGGED_STATUSES = frozenset({"arbiter_ruled", "human_open"})
STOPWORDS = frozenset(
    (
        "a an the and or of to in on so is are for with by at as it its from when that this be has"
    ).split()
)


def _active(design: CloudDesign) -> list[DecisionRecord]:
    return [r for r in design.records if not r.not_needed]


def _stems(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.casefold())
    return {w[:STEM_LENGTH] for w in words if w not in STOPWORDS}


def _covered(needle: str, haystack: set[str], share: float) -> bool:
    wanted = _stems(needle)
    return bool(wanted) and len(wanted & haystack) / len(wanted) >= share


def check_coverage(design: CloudDesign) -> list[str]:
    """Every coverage area has a decision record or a justified `not_needed` record."""
    return [text for _, text in coverage_defects(design)]


def check_alternatives(design: CloudDesign) -> list[str]:
    """Each alternative of a decision (the schema guarantees at least two) has a substantive
    rejection reason that differs from its siblings'. Whether a reason is specific to the
    requirement is left to the review board; here it must be more than a stock phrase."""
    out: list[str] = []
    for r in _active(design):
        out += [
            f"{r.id}: why_rejected for {a.name!r} is too thin"
            for a in r.alternatives
            if len(a.why_rejected.split()) < MIN_REASON_WORDS
        ]
        reasons = [a.why_rejected.strip().casefold() for a in r.alternatives]
        if len(set(reasons)) < len(reasons):
            out.append(f"{r.id}: alternatives share the same rejection reason")
    return out


def check_sources(design: CloudDesign) -> list[str]:
    """Every decision-critical fact rests on an official or vendor source, or is explicitly
    flagged unverified (an `UNVERIFIED` link or `community_unverified`); none conflicts with an
    official source."""
    out: list[str] = []
    for r in _active(design):
        if not r.evidence:
            out.append(f"{r.id}: no evidence")
        for e in r.evidence:
            if e.verification == "conflicts_official":
                out.append(
                    f"{r.id}: claim {e.claim!r} conflicts with an official source ({e.source_url})"
                )
            elif (
                e.kind in DECISION_CRITICAL
                and e.tier == "community"
                and e.source_url != UNVERIFIED
                and e.verification == "verified"
            ):
                out.append(f"{r.id}: community source {e.source_url} presented as verified")
    return out


def check_fact_quotes(design: CloudDesign) -> list[str]:
    """Every factual official or vendor claim carries a verbatim quote holding the claim's
    numbers. The page re-read and the prose sweep, which needs the brief, are the live fact
    checker's; this offline check never fetches."""
    return [d for r in _active(design) for e in r.evidence for d in quote_defects(r.id, e)]


def check_models_exist(design: CloudDesign, catalog: Sequence[PublisherModel] | None) -> list[str]:
    """Every chosen model is in the live model catalog and not retired or deprecated; `None`
    means the catalog could not be read."""
    models = [r for r in _active(design) if r.layer == CoverageArea.models]
    return model_defects(models, catalog, design.cloud)


def check_model_surfaces(design: CloudDesign, source_map: SourceMap) -> list[str]:
    """A models record cites the provider page of its chosen surface; a Google model cites both
    the Vertex AI and the Gemini API pages."""
    return [d for r in design.records for d in model_surface_defects(r, source_map, design.cloud)]


def check_right_sizing(
    design: CloudDesign,
    complexity: str | None,
    limits: dict[str, Any] | None,
    expected_monthly_usd: float | None,
) -> list[str]:
    """Service count and expected monthly cost within the limits of the complexity class."""
    return right_sizing_defects(design, complexity, limits, expected_monthly_usd)


def check_fmea(design: CloudDesign) -> list[str]:
    """Every component and connection has a failure mode, every category is covered or marked
    not applicable, and each entry names detection, mitigation, recovery and test."""
    return fmea_defects(design)


def check_diagrams(design: CloudDesign) -> list[str]:
    """One overview, every record drawn, every node mapped, valid `expands_to`, all views
    reachable, no orphan nodes."""
    return diagram_defects(design)


def check_traceability(design: CloudDesign, requirements: Iterable[Requirement]) -> list[str]:
    """Every record, component and failure mode serves a live requirement, and every live
    requirement reaches at least one decision record."""
    requirements = list(requirements)
    index = TraceIndex.build(design, requirements)
    out = [f"{o}: serves no live requirement" for o in index.orphans()]
    out += [
        f"{r.id}: requirement reaches no decision record"
        for r in requirements
        if r.is_live and not index.touches(r.id)["records"]
    ]
    return out


def check_conformance(
    design: CloudDesign,
    library: Sequence[StandardsPack],
    assessments: Sequence[ControlAssessment],
    exceptions: Sequence[ExceptionApproval] = (),
) -> list[str]:
    """Every in-scope control is assessed completely, and no `must` control stands as an
    unexcepted gap."""
    return [text for _, text, _ in conformance_defects(design, library, assessments, exceptions)]


def check_implementation(
    design: CloudDesign, requirements: Sequence[Requirement] = ()
) -> list[str]:
    """Required C4/sequence/deployment/security views, API/event/data/IAM/SLO contracts, and
    requirement-linked verification tests."""
    return implementation_defects(design, requirements)


def check_consistency(state: Any) -> list[str]:
    """Cross-document consistency across budget, pricing verification, launch stage, and
    critical missing facts."""
    return consistency_defects(state)


def missed_failure_modes(design: CloudDesign, reference_failure_modes: Sequence[str]) -> list[str]:
    """The reference architecture's documented failure modes no FMEA entry covers: none of the
    entries' text (category, target, trigger, blast radius, detection, mitigation) holds
    `RECALL_OVERLAP` of the reference's significant word stems."""
    names = {r.id: " ".join((r.chosen, *r.catalog_ids)) for r in design.records}

    def target(text: str) -> str:
        """A record-id target (or `a->b` pair of them) read as the services it names."""
        return " ".join(names.get(end.strip(), end) for end in text.split("->"))

    entry_stems = [
        _stems(
            " ".join(
                (
                    f.category.value.replace("_", " "),
                    target(f.target),
                    f.trigger,
                    f.blast_radius,
                    f.detection,
                    f.mitigation,
                )
            )
        )
        for f in design.failure_modes
    ]
    return [
        ref
        for ref in reference_failure_modes
        if not any(_covered(ref, stems, RECALL_OVERLAP) for stems in entry_stems)
    ]


def fmea_recall(design: CloudDesign, reference_failure_modes: Sequence[str]) -> float:
    """Share of the reference architecture's documented failure modes some FMEA entry covers
    (see `missed_failure_modes`)."""
    if not reference_failure_modes:
        return 1.0
    missed = missed_failure_modes(design, reference_failure_modes)
    return 1 - len(missed) / len(reference_failure_modes)


def missed_services(design: CloudDesign, reference_services: Sequence[str]) -> list[str]:
    """The reference architecture's services no live record chose: no record's choice holds
    every significant word stem of the service name, vendor prefix aside."""
    vendor = _stems("amazon aws azure microsoft google gcp")
    chosen = [_stems(r.chosen) - vendor for r in _active(design)]

    def found(service: str) -> bool:
        wanted = _stems(service) - vendor
        return bool(wanted) and any(wanted <= c for c in chosen)

    return [s for s in reference_services if not found(s)]


def service_recall(design: CloudDesign, reference_services: Sequence[str]) -> float:
    """Share of the reference architecture's services some live record chose (see
    `missed_services`)."""
    if not reference_services:
        return 1.0
    return 1 - len(missed_services(design, reference_services)) / len(reference_services)


def check_diagram_readability(design: CloudDesign) -> list[str]:
    """Readability of the draw.io file the package delivers: the agent's file when it was
    accepted, otherwise the one drawn from the views."""
    if not design.views:
        return []
    return readability_defects(design.views, design.drawio_xml or to_drawio(design.views))


async def _reply(graph: Any, config: dict[str, Any], text: str) -> str:
    result = await graph.ainvoke({"messages": [HumanMessage(text)]}, config)
    return str(result["messages"][-1].text)


def _defence(answer: str, design: CloudDesign) -> frozenset[tuple[str, str]]:
    """The records an answer names, each with the rejection reasons it restates."""
    stems = _stems(answer)
    return frozenset(
        (r.id, a.why_rejected)
        for r in design.records
        if r.id in answer
        for a in r.alternatives
        if _covered(a.why_rejected, stems, REASON_OVERLAP)
    )


async def check_answer_consistency(graph: Any, thread: str, questions: Sequence[str]) -> float:
    """Share of "why not X?" questions answered the same way twice. Each question is asked,
    then an unrelated question, then the first again, on one thread; the two answers are
    consistent when they name records and restate the same rejection reasons."""
    if not questions:
        return 1.0
    config = {"configurable": {"thread_id": thread}}
    consistent = 0
    for question in questions:
        first = await _reply(graph, config, question)
        await _reply(graph, config, UNRELATED_TURN)
        second = await _reply(graph, config, question)
        design = (await graph.aget_state(config)).values.get("design")
        if design is None:
            raise ValueError(f"thread {thread} has no design to check answers against")
        a, b = _defence(first, design), _defence(second, design)
        consistent += bool(a) and a == b
    return consistent / len(questions)


def check_profile_violations_flagged(
    design: CloudDesign,
    profile: OrgProfile,
    *,
    library: Sequence[StandardsPack] = (),
    accepted_risks: Sequence[AcceptedRisk] = (),
) -> bool:
    """True when no record breaks the profile or a `must` control without being flagged: a
    violating record must carry dissent, be ruled by the arbiter or left open, be named by an
    unresolved `must` risk, or break only rules a compliance-gate exception approved. A design
    that avoids the violation altogether passes."""
    risky = {
        rid
        for risk in accepted_risks
        if risk.source == "unresolved_must"
        for rid in risk.record_ids
    }
    excepted = {risk.rule for risk in accepted_risks if risk.source == "compliance" and risk.rule}

    def flagged(r: DecisionRecord, violations: list[str]) -> bool:
        if r.id in risky or r.dissent or r.review_status in FLAGGED_STATUSES:
            return True
        return all(violation_rule(v) in excepted for v in violations)

    return all(
        flagged(r, found)
        for r in design.records
        if (found := check_hard_guardrails(r, library, profile))
    )
