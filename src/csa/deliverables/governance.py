"""AI governance deliverables built from the decision records: the Responsible-AI section, a model
card per chosen model, and the decision trace that explains every decision of the run."""

from __future__ import annotations

from collections.abc import Sequence

from csa.deliverables.markdown import anchor, bullets, fields, lit, section, sub, table
from csa.graph.state import DesignState
from csa.review.stakeholders import AGENT_STAKEHOLDERS
from csa.schemas.decision import COVERAGE_GROUPS, CoverageArea, DecisionRecord, Evidence

GOVERNANCE_AREAS = COVERAGE_GROUPS["ai_governance"]
AI_AREAS = frozenset(COVERAGE_GROUPS["ai_platform"]) | frozenset(GOVERNANCE_AREAS)
CARD_AREAS = (
    CoverageArea.ai_evaluation,
    CoverageArea.guardrails,
    CoverageArea.human_oversight,
    CoverageArea.ai_monitoring,
    CoverageArea.fairness_bias,
)


def uses_ai(records: Sequence[DecisionRecord]) -> bool:
    return any(r.layer in AI_AREAS and not r.not_needed for r in records)


def _by_layer(records: Sequence[DecisionRecord]) -> dict[CoverageArea, DecisionRecord]:
    return {r.layer: r for r in records if r.layer is not None and not r.not_needed}


def _model_card(model: DecisionRecord, by_layer: dict[CoverageArea, DecisionRecord]) -> str:
    related = [(a.value, by_layer[a].chosen) for a in CARD_AREAS if a in by_layer]
    body = fields(
        [
            ("Model", model.chosen),
            ("Provider", f"{model.vendor or model.provider} ({model.model_surface or 'n/a'})"),
            ("Launch stage", model.launch_stage),
            ("Intended use", model.question),
            ("Why this model", model.why),
            ("Alternatives", "; ".join(f"{a.name}: {a.why_rejected}" for a in model.alternatives)),
            ("Switch when", model.flips_when),
            ("Requirements", ", ".join(model.requirement_ids)),
            *related,
            ("Sources", ", ".join(str(e.source_url) for e in model.evidence) or "none"),
        ]
    )
    return section(
        f"Model card: {lit(model.chosen)}", body, level=4, ident=anchor("card", model.id)
    )


def responsible_ai_md(state: DesignState, records: Sequence[DecisionRecord]) -> str:
    """The Responsible-AI subsection: risk tier, the governance decisions and a model card per
    model. Empty when the design uses no AI."""
    if not uses_ai(records):
        return ""
    brief = state.get("brief")
    tier = getattr(brief, "ai_risk_tier", "none")
    reason = getattr(brief, "ai_risk_reason", "") or "not stated"
    by_layer = _by_layer(records)
    rows = [
        [a.value, r.chosen, r.why, ", ".join(r.controls_satisfied) or "none"]
        if (r := by_layer.get(a))
        else [a.value, "not designed", "", ""]
        for a in GOVERNANCE_AREAS
    ]
    models = [r for r in records if r.layer == CoverageArea.models and not r.not_needed]
    return sub(
        "Responsible AI and AI governance",
        "\n\n".join(
            [
                fields([("EU AI Act risk tier", tier), ("Reason", reason)]),
                table(["Area", "Decision", "Why", "Controls satisfied"], rows),
                *(_model_card(m, by_layer) for m in models),
            ]
        ),
    )


def _evidence_line(e: Evidence) -> str:
    flag = "" if e.verification == "verified" else f" [FLAGGED: {e.verification}]"
    if str(e.source_url) == "UNVERIFIED":
        flag = " [FLAGGED: no source]"
    return f"{e.claim} ({e.source_url}, {e.tier}){flag}"


def _signers(record: DecisionRecord, state: DesignState) -> list[str]:
    owners = {
        s.key
        for s in AGENT_STAKEHOLDERS
        if record.layer
        and any(record.layer in COVERAGE_GROUPS.get(g, ()) for g in s.relevant_groups)
    }
    return sorted(
        {
            f"{s.stakeholder} ({s.status})"
            for s in state.get("signoffs", [])
            if s.stakeholder in owners
        }
    )


def _trace_entry(
    record: DecisionRecord, state: DesignState, requirement_text: dict[str, str]
) -> str:
    approvals = {e.rule: e.approver for e in state.get("exceptions", [])}
    deviated = [
        f"{d.control_id} excepted: {d.reason}; compensating: {d.compensating_measure}"
        + (f"; approved by {approvals[d.control_id]}" if d.control_id in approvals else "")
        for d in record.controls_deviated
    ]
    requirements = [
        f"{i}: {requirement_text.get(i, 'unregistered')}" for i in record.requirement_ids
    ]
    signers = _signers(record, state)
    body = fields(
        [
            ("Requirements", "; ".join(requirements)),
            ("Decision", f"{record.chosen}" + (" (not needed)" if record.not_needed else "")),
            ("Why", record.why),
            ("Review", f"{record.review_status}; signed: {', '.join(signers) or 'none recorded'}"),
            ("Dissent", "; ".join(record.dissent) or "none"),
        ]
    )
    alternatives = table(
        ["Alternative rejected", "Why"], [[a.name, a.why_rejected] for a in record.alternatives]
    )
    controls = bullets([*(f"{c} satisfied" for c in record.controls_satisfied), *deviated])
    evidence = bullets(_evidence_line(e) for e in record.evidence)
    return section(
        f"{lit(record.id)} ({record.layer.value if record.layer else record.stage})",
        body,
        alternatives,
        f"**Controls**\n\n{controls}",
        f"**Evidence**\n\n{evidence}",
        level=2,
        ident=anchor("trace", record.id),
    )


def decision_trace_md(state: DesignState, records: Sequence[DecisionRecord]) -> str:
    """For each decision: requirement -> decision -> alternatives rejected -> evidence ->
    controls -> sign-off. Unverified evidence is flagged, never dropped."""
    requirement_text = {
        str(getattr(r, "id", r)): str(getattr(r, "text", "")) for r in state.get("requirements", [])
    }
    flagged = [
        r.id
        for r in records
        if any(
            e.verification != "verified" or str(e.source_url) == "UNVERIFIED" for e in r.evidence
        )
    ]
    head = [
        "# Decision trace",
        "Why the system made each decision, what it rejected, and the evidence it relied on.",
        f"Records with flagged evidence: {', '.join(flagged) or 'none'}",
    ]
    entries = [_trace_entry(r, state, requirement_text) for r in records]
    return "\n\n".join([*head, *entries]) + "\n"
