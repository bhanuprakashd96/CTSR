from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from csa.graph.state import ConstraintDelta
from csa.memory.documents import ExtractedInsight, Extraction
from csa.schemas.manifest import Objection
from csa.stages.refine import RefineOutput
from tests.graph.conftest import (
    RUN,
    SchemaRunner,
    Stubs,
    executed,
    first_turn,
    last_text,
    put_profile,
    turn,
)
from tests.graph.test_refine import EXTENDS_FIRST, Graph, state_of, updates_of

SOP_TEXT = (
    "Cloud spend for this programme must not exceed 1000 USD a month.\n"
    "The CISO worries that Cloud Run cold starts break the login SLA.\n"
    "Which identity provider will the workforce use?\n"
    "The steering committee decided that all data stays in europe-west3.\n"
    "Staff must be able to export their data on request.\n"
)
BUDGET_LINE = "Cloud spend for this programme must not exceed 1000 USD a month."
CONCERN_LINE = "The CISO worries that Cloud Run cold starts break the login SLA."
QUESTION_LINE = "Which identity provider will the workforce use?"
DECISION_LINE = "The steering committee decided that all data stays in europe-west3."
REQUIREMENT_LINE = "Staff must be able to export their data on request."
FROM_BOARD = ["intake", "refine", "review_board", "external_review", "planning", "composer"]
FROM_DESIGN = [
    "intake", "refine", "cloud_design", "cost_review", "review_board", "external_review",
    "planning", "composer",
]  # fmt: skip


def insight(kind: str, quote: str, **kw: Any) -> ExtractedInsight:
    return ExtractedInsight.model_validate(
        {"kind": kind, "text": f"{kind} text", "quote": quote, **kw}
    )


def doc_turn(path: Path, text: str = "Here is the document.") -> dict[str, Any]:
    return {**turn(text), "pending_inputs": [str(path)]}


@pytest.fixture
def sop(tmp_path: Path) -> Path:
    path = tmp_path / "program-sop.md"
    path.write_text(SOP_TEXT)
    return path


async def started(
    graph_for: Graph, store: InMemoryStore, **script: Any
) -> tuple[Any, SchemaRunner]:
    await put_profile(store, budget_monthly_usd=2000.0)
    runner = SchemaRunner(script)
    graph = graph_for(runner)
    await executed(graph, first_turn())
    return graph, runner


async def test_sop_constraint_triggers_a_design_rerun_with_provenance(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore, sop: Path
) -> None:
    delta = ConstraintDelta(kind="budget", changes={"budget_monthly_usd": 1000.0})
    graph, runner = await started(
        graph_for, store,
        document_extractor=[Extraction(insights=[insight("constraint", BUDGET_LINE)])],
        refine=[delta],
    )  # fmt: skip

    ran = await executed(graph, doc_turn(sop))

    assert ran == FROM_DESIGN
    assert [c["budget"] for c in stubs.design_calls] == [2000.0, 1000.0]
    state = await state_of(graph)
    [kept] = state["insights"]
    assert (kept.kind, kept.source, kept.quote) == ("constraint", "program-sop.md", BUDGET_LINE)
    assert state["pending_inputs"] == [] and state["profile_overrides"] == {
        "budget_monthly_usd": 1000.0
    }
    assert "program-sop.md" in runner.users[runner.calls.index(("refine", ConstraintDelta))]


async def test_concern_becomes_an_open_objection_the_board_reviews_and_cannot_overrule(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore, sop: Path
) -> None:
    concern = insight("stakeholder_concern", CONCERN_LINE, raised_by="CISO", location="Risks")
    graph, _ = await started(graph_for, store, document_extractor=[Extraction(insights=[concern])])

    update = await updates_of(graph, doc_turn(sop), "refine")

    [objection] = update["human_objections"]
    assert isinstance(objection, Objection)
    assert objection.is_human and objection.raised_by == "CISO"
    assert CONCERN_LINE in objection.text and "program-sop.md" in objection.text
    assert update["start_stage"] == "review_board"
    assert [c["areas"] for c in stubs.design_calls] == [None]
    state = await state_of(graph)
    assert [o.id for o in state["human_objections"]] == [objection.id]
    assert any(r.source == "human_open" for r in state["accepted_risks"])


async def test_concern_without_a_named_person_is_attributed_to_the_document(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore, sop: Path
) -> None:
    graph, _ = await started(
        graph_for, store,
        document_extractor=[Extraction(insights=[insight("stakeholder_concern", CONCERN_LINE)])],
    )  # fmt: skip
    update = await updates_of(graph, doc_turn(sop), "refine")
    assert update["human_objections"][0].raised_by == "imported:program-sop.md"


async def test_open_imported_objection_survives_the_next_refine(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore, sop: Path
) -> None:
    concern = insight("stakeholder_concern", CONCERN_LINE, raised_by="CISO")
    graph, _ = await started(
        graph_for, store,
        document_extractor=[Extraction(insights=[concern])],
        refine=[RefineOutput(kind="component_override", record_id=RUN)],
    )  # fmt: skip
    await executed(graph, doc_turn(sop))
    before = (await state_of(graph))["human_objections"]

    ran = await executed(graph, turn("Use GKE instead"))

    assert ran == FROM_DESIGN
    assert (await state_of(graph))["human_objections"] == before


async def test_open_question_is_asked_in_chat_and_ends_the_turn(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore, sop: Path
) -> None:
    graph, _ = await started(
        graph_for, store,
        document_extractor=[Extraction(insights=[insight("open_question", QUESTION_LINE)])],
    )  # fmt: skip

    assert await executed(graph, doc_turn(sop)) == ["intake", "refine"]

    state = await state_of(graph)
    assert state["open_questions"] == ["open_question text"]
    assert "open_question text" in last_text(state) and len(stubs.design_calls) == 1


async def test_open_question_alongside_a_rerun_is_asked_in_chat_too(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore, sop: Path
) -> None:
    both = Extraction(
        insights=[
            insight("open_question", QUESTION_LINE),
            insight("stakeholder_concern", CONCERN_LINE, raised_by="CISO"),
        ]
    )
    graph, _ = await started(graph_for, store, document_extractor=[both])

    assert await executed(graph, doc_turn(sop)) == FROM_BOARD

    state = await state_of(graph)
    assert state["open_questions"] == ["open_question text"]
    assert any("open_question text" in str(m.content) for m in state["messages"])


async def test_stakeholder_decision_is_applied_as_a_constraint(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore, sop: Path
) -> None:
    delta = ConstraintDelta(
        kind="regions_residency", changes={"approved_regions": ["europe-west3"]}
    )
    graph, _ = await started(
        graph_for, store,
        document_extractor=[Extraction(insights=[insight("stakeholder_decision", DECISION_LINE)])],
        refine=[delta],
    )  # fmt: skip

    ran = await executed(graph, doc_turn(sop))

    assert ran[:3] == ["intake", "refine", "framing"]
    assert (await state_of(graph))["profile_overrides"] == {"approved_regions": ["europe-west3"]}


async def test_requirement_change_reopens_framing_with_the_new_requirement(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore, sop: Path
) -> None:
    graph, _ = await started(
        graph_for, store,
        document_extractor=[
            Extraction(insights=[insight("requirement_change", REQUIREMENT_LINE)])
        ],
        requirements_analyst=[EXTENDS_FIRST],
    )  # fmt: skip

    ran = await executed(graph, doc_turn(sop))
    ran += await executed(graph, Command(resume={"decision": "accept"}))

    assert ran[:3] == ["intake", "refine", "framing"]
    assert (await state_of(graph))["requirement"].endswith(
        "Requirement change: requirement_change text"
    )


async def test_reimporting_a_document_adds_nothing(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore, sop: Path
) -> None:
    same = Extraction(insights=[insight("open_question", QUESTION_LINE)])
    graph, _ = await started(graph_for, store, document_extractor=[same, same])
    await executed(graph, doc_turn(sop))

    assert await executed(graph, doc_turn(sop)) == ["intake", "refine"]

    state = await state_of(graph)
    assert len(state["insights"]) == 1 and state["open_questions"] == ["open_question text"]
    assert "Nothing new" in last_text(state)


async def test_rejected_document_is_reported_without_a_rerun(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore, tmp_path: Path
) -> None:
    bad = tmp_path / "tool.exe"
    bad.write_bytes(b"MZ")
    graph, _ = await started(graph_for, store)

    assert await executed(graph, doc_turn(bad)) == ["intake", "refine"]

    state = await state_of(graph)
    assert "tool.exe" in last_text(state) and "not an allowed type" in last_text(state)
    assert state["pending_inputs"] == [] and len(stubs.design_calls) == 1


async def test_constraint_that_cannot_be_applied_is_reported_without_a_rerun(
    graph_for: Graph, stubs: Stubs, store: InMemoryStore, sop: Path
) -> None:
    bad = ConstraintDelta(kind="budget", changes={"budget_monthly_usd": "a lot"})
    graph, _ = await started(
        graph_for,
        store,
        document_extractor=[Extraction(insights=[insight("constraint", BUDGET_LINE)])],
        refine=[bad],
    )

    assert await executed(graph, doc_turn(sop)) == ["intake", "refine"]

    assert "I could not apply that constraint change" in last_text(await state_of(graph))
    assert len(stubs.design_calls) == 1
