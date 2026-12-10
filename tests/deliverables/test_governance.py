"""AI governance deliverables: the decision trace, the Responsible-AI section with model cards, and
the governance workstream the plan must carry."""

from __future__ import annotations

from pathlib import Path

from csa.deliverables.governance import decision_trace_md, responsible_ai_md
from csa.deliverables.markdown import anchor
from csa.deliverables.package import write_package
from csa.schemas.decision import COVERAGE_GROUPS
from csa.schemas.design import CloudDesign
from csa.stages.planning import Milestone, _plan_defects, governance_milestones
from tests.deliverables.conftest import BRIEF, MANIFEST, make_design, make_state
from tests.grounding.conftest import evidence

AI_AREAS = {*COVERAGE_GROUPS["ai_platform"], *COVERAGE_GROUPS["ai_governance"]}


def _cited(design: CloudDesign) -> CloudDesign:
    flagged = evidence(
        verification="community_unverified",
        tier="community",
        author="someone",
        published_at="2026-01-01",
    )
    records = [
        r.model_copy(
            update={"evidence": [evidence(), *([flagged] if r.id == "rec-models" else [])]}
        )
        for r in design.records
    ]
    return design.model_copy(update={"records": records})


def _without_ai(design: CloudDesign) -> CloudDesign:
    records = [r for r in design.records if r.layer not in AI_AREAS]
    return design.model_copy(update={"records": records})


def test_every_record_is_traced_with_alternatives_and_evidence() -> None:
    design = _cited(make_design())
    trace = decision_trace_md(make_state(design=design), design.records)
    for r in design.records:
        entry = trace.split(f"{{#{anchor('trace', r.id)}}}", 1)[1].split("\n## ", 1)[0]
        if not r.not_needed:
            assert len(r.alternatives) >= 2
            assert all(a.name in entry for a in r.alternatives)
        assert "https://" in entry
    assert "Records with flagged evidence: rec-models" in trace
    assert "[FLAGGED: community_unverified]" in trace.replace("\\", "")


def test_responsible_ai_section_has_the_tier_and_a_model_card() -> None:
    tiered = BRIEF.model_copy(update={"ai_risk_tier": "limited", "ai_risk_reason": "chatbot"})
    design = make_design()
    text = responsible_ai_md(make_state(design=design, brief=tiered), design.records)
    assert "EU AI Act risk tier:** limited" in text
    assert "Model card: pick models" in text
    assert all(a.value in text for a in COVERAGE_GROUPS["ai_governance"])


def test_a_design_without_ai_gets_no_responsible_ai_section() -> None:
    design = _without_ai(make_design())
    assert responsible_ai_md(make_state(design=design), design.records) == ""


def test_package_writes_the_trace_and_the_section(tmp_path: Path) -> None:
    out = write_package(make_state(design=_cited(make_design()), manifest=MANIFEST), tmp_path)
    assert (out / "decision_trace.md").read_text().startswith("# Decision trace")
    assert "Responsible AI and AI governance" in (out / "design.md").read_text()


def test_plan_must_carry_the_governance_workstream() -> None:
    high = BRIEF.model_copy(update={"ai_risk_tier": "high"})
    state = make_state(design=make_design(), brief=high)
    wanted = governance_milestones(state)
    assert "conformity assessment" in wanted
    assert governance_milestones(make_state(design=_without_ai(make_design()))) == ()

    plan = make_state()["plan"]
    named = [Milestone(name=n.title(), week=1, exit_criteria="done") for n in wanted]
    short = plan.model_copy(update={"milestones": named[:-1]})
    assert _plan_defects(short, state["design"], wanted) == [  # type: ignore[arg-type]
        f"AI governance milestone missing: {wanted[-1]}"
    ]
    loose = plan.model_copy(
        update={
            "milestones": [Milestone(name="Red teaming, model card", week=1, exit_criteria="x")]
        }
    )
    assert _plan_defects(loose, state["design"], ("red-teaming", "model cards")) == []  # type: ignore[arg-type]
