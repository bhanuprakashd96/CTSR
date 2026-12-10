from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.store.memory import InMemoryStore

from csa.context import RunContext
from csa.memory.store import NS
from csa.memory.versions import list_versions, read_decisions
from csa.program.model import ProgramProject
from csa.program.service import ProgramService
from csa.schemas.design import AcceptedRisk, ExceptionApproval
from csa.stages.composer import design_status
from tests.deliverables.conftest import (
    ORG,
    PROJECT,
    THREAD,
    make_design,
    make_state,
    signed_by_human,
)
from tests.grounding.conftest import NOW

Run = Callable[..., Any]


def blocking(rule: str | None = "owasp-top10:A01") -> AcceptedRisk:
    return AcceptedRisk(
        id="risk:unresolved_must:1",
        text="banned service",
        owner="ciso",
        source="unresolved_must",
        record_ids=[],
        blocking=True,
        rule=rule,
    )


def chat_text(result: dict[str, Any]) -> str:
    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    return str(last.content)


async def test_composer_writes_a_versioned_package_and_saves_the_version(
    make_composer_ctx: Callable[..., RunContext], run_composer: Run, store: InMemoryStore
) -> None:
    ctx = make_composer_ctx()

    result = await run_composer(ctx, make_state())

    out = Path(ctx.settings.output_dir) / PROJECT / "v1"
    assert result["package_path"] == str(out)
    assert (out / "design.md").is_file() and (out / "design.docx").is_file()
    assert (out / "design.html").is_file()
    versions = await list_versions(store, ORG, PROJECT)
    assert [(v.version, v.status) for v in versions] == [(1, "draft")]
    assert versions[0].trigger == "Make videos"
    assert versions[0].change_summary.startswith("Initial design")
    assert result["version"] == versions[0]


async def test_manifest_is_complete_and_includes_source_map_versions(
    make_composer_ctx: Callable[..., RunContext], run_composer: Run
) -> None:
    ctx = make_composer_ctx()

    result = await run_composer(ctx, make_state())

    manifest = result["manifest"]
    for field in ("models", "prompts", "skills", "standards", "source_maps", "packages"):
        assert getattr(manifest, field), field
    assert manifest.config_hash
    assert manifest.models["reasoning"] == ctx.settings.models.reasoning
    assert list(manifest.standards) == ["google-well-architected"]
    assert manifest.standards["google-well-architected"].endswith("+seed")
    assert manifest.source_maps["gcp"]
    written = json.loads((Path(result["package_path"]) / "manifest.json").read_text())
    assert written["config_hash"] == manifest.config_hash


async def test_replaying_composer_with_the_same_run_key_creates_no_new_version(
    make_composer_ctx: Callable[..., RunContext], run_composer: Run, store: InMemoryStore
) -> None:
    ctx = make_composer_ctx()
    first = await run_composer(ctx, make_state())
    (Path(first["package_path"]) / "design.md").write_text("stale")

    again = await run_composer(ctx, make_state())

    assert again["version"].version == first["version"].version == 1
    assert again["package_path"] == first["package_path"]
    assert len(await list_versions(store, ORG, PROJECT)) == 1
    assert "stale" not in (Path(first["package_path"]) / "design.md").read_text()
    assert not (Path(ctx.settings.output_dir) / PROJECT / "v2").exists()


async def test_a_replay_after_a_settings_change_keeps_disk_and_version_manifests_equal(
    make_composer_ctx: Callable[..., RunContext], run_composer: Run
) -> None:
    import dataclasses

    ctx = make_composer_ctx()
    first = await run_composer(ctx, make_state())
    resilience = ctx.settings.resilience.model_copy(
        update={"max_tool_turns": ctx.settings.resilience.max_tool_turns + 1}
    )
    changed = dataclasses.replace(
        ctx, settings=ctx.settings.model_copy(update={"resilience": resilience})
    )

    again = await run_composer(changed, make_state())

    on_disk = (Path(again["package_path"]) / "manifest.json").read_text()
    assert json.loads(on_disk) == json.loads(again["manifest"].model_dump_json())
    assert again["manifest"] == first["manifest"]


async def test_a_refine_produces_a_new_draft_and_the_diff_lists_changed_ids(
    make_composer_ctx: Callable[..., RunContext], run_composer: Run, store: InMemoryStore
) -> None:
    ctx = make_composer_ctx()
    first = await run_composer(ctx, make_state(signoffs=[signed_by_human()]))
    assert first["status"] == "final"

    second = await run_composer(
        ctx,
        make_state(
            run_seq=2,
            design=make_design(edit="rec-latency"),
            messages=[HumanMessage("Make latency better")],
        ),
    )

    assert second["status"] == "draft"
    assert second["version"].version == 2
    assert second["version"].changed_record_ids == ["rec-latency"]
    assert second["version"].trigger == "Make latency better"
    assert "1 decision record(s) changed: rec-latency" in second["version"].change_summary
    assert read_decisions(first["package_path"])  # v1 stays readable
    assert [v.version for v in await list_versions(store, ORG, PROJECT)] == [1, 2]


async def test_chat_summary_shows_the_run_spend_and_call_count(
    make_composer_ctx: Callable[..., RunContext], run_composer: Run, store: InMemoryStore
) -> None:
    ctx = make_composer_ctx()
    await ctx.budget.charge(store, ORG, THREAD, 1, "finops", 0.25, calls=3)
    await ctx.budget.charge(store, ORG, THREAD, 1, "sre", 0.5, calls=2)
    await ctx.budget.charge(store, ORG, THREAD, 2, "sre", 9.0)  # another run: not counted

    result = await run_composer(ctx, make_state())

    text = chat_text(result)
    assert "This run used 5 model calls costing $0.7500." in text
    assert "Expected monthly cost: $2.00." in text
    assert "Design v1 is draft." in text


async def test_chat_summary_names_the_next_planned_program_project(
    make_composer_ctx: Callable[..., RunContext], run_composer: Run, store: InMemoryStore
) -> None:
    programs = ProgramService(ORG)
    projects = [
        ProgramProject(project_id=PROJECT, title="Current", scope="c", status="designing"),
        ProgramProject(project_id="p2", title="Data platform", scope="d"),
    ]
    await programs.create(store, "platform", projects, program_id="prog-1")
    ctx = make_composer_ctx(programs=programs)

    with_program = await run_composer(ctx, make_state(program_id="prog-1"))
    without = await run_composer(ctx, make_state(run_seq=2))

    assert "Next planned project in the program: Data platform." in chat_text(with_program)
    assert "Next planned" not in chat_text(without)


async def test_error_gives_an_incomplete_partial_package(
    make_composer_ctx: Callable[..., RunContext], run_composer: Run, store: InMemoryStore
) -> None:
    ctx = make_composer_ctx()
    state = make_state(
        error="spend limit exceeded",
        failed_stage="feasibility",
        signoffs=[signed_by_human()],
    )
    state.pop("design")  # type: ignore[misc]
    from csa.runtime.stage_cache import DESIGN_FILES_NS

    checkpoint = (DESIGN_FILES_NS, ORG, THREAD, str(state["run_seq"]))
    await store.aput(checkpoint, "/decisions/sql.json", {"content": '{"id": "sql"}'})
    for odd in ("", "/../escape.json", "/decisions/sql.json/inner"):
        await store.aput(checkpoint, odd, {"content": "x"})

    result = await run_composer(ctx, state)

    assert result["status"] == "incomplete"
    pkg = Path(result["package_path"])
    assert "INCOMPLETE" in (pkg / "design.md").read_text()
    assert (pkg / "design.docx").is_file()  # partial documents beat none
    assert (pkg / "partial" / "decisions" / "sql.json").read_text() == '{"id": "sql"}'
    status_data = json.loads((pkg / "status.json").read_text())
    assert status_data["status"] == "incomplete"
    assert status_data["partial_files"] == ["partial/decisions/sql.json"]
    assert status_data["failed_stage"] == "feasibility"
    assert status_data["resume_command"] == f"csa resume --thread {THREAD}"
    assert "partial: spend limit exceeded" in chat_text(result)
    assert f"csa resume --thread {THREAD}" in chat_text(result)
    assert [v.status for v in await list_versions(store, ORG, PROJECT)] == ["incomplete"]


async def test_design_summary_is_upserted_by_project_and_version(
    make_composer_ctx: Callable[..., RunContext], run_composer: Run, store: InMemoryStore
) -> None:
    ctx = make_composer_ctx()
    await run_composer(ctx, make_state())
    await run_composer(ctx, make_state())  # replay: same key

    items = await store.asearch(NS.design_summaries(ORG), limit=10)

    assert [i.key for i in items] == [f"{PROJECT}:v1"]
    assert "Generate marketing video" in items[0].value["summary"]
    assert items[0].value["status"] == "draft"


async def test_export_failure_is_a_note_not_a_crash(
    make_composer_ctx: Callable[..., RunContext],
    run_composer: Run,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_a: Any, **_k: Any) -> list[Path]:
        raise RuntimeError("pandoc missing")

    monkeypatch.setattr("csa.stages.composer.export_package", boom)

    result = await run_composer(make_composer_ctx(), make_state())

    assert "composer: document export failed: pandoc missing" in result["stage_notes"]
    assert result["version"].version == 1


async def test_a_missing_docx_template_is_reported(
    make_composer_ctx: Callable[..., RunContext],
    run_composer: Run,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dataclasses

    monkeypatch.setattr("csa.stages.composer.export_package", lambda *_a, **_k: [])
    ctx = make_composer_ctx()
    export = ctx.settings.export.model_copy(update={"reference_docx": "nowhere/brand.docx"})
    ctx = dataclasses.replace(ctx, settings=ctx.settings.model_copy(update={"export": export}))

    result = await run_composer(ctx, make_state())

    assert any("nowhere/brand.docx not found" in n for n in result["stage_notes"])


def test_final_only_after_a_signed_external_signoff() -> None:
    assert design_status(make_state()) == "draft"
    assert design_status(make_state(signoffs=[signed_by_human()])) == "final"
    withheld = signed_by_human().model_copy(update={"status": "withheld"})
    assert design_status(make_state(signoffs=[withheld])) == "draft"
    agent = signed_by_human().model_copy(update={"stakeholder": "ciso"})
    assert design_status(make_state(signoffs=[agent])) == "draft"


def test_human_open_blocks_final() -> None:
    design = make_design()
    open_record = design.records[0].model_copy(update={"review_status": "human_open"})
    on_record = design.model_copy(update={"records": [open_record, *design.records[1:]]})
    risk = AcceptedRisk(id="r", text="t", owner="o", source="human_open", record_ids=[])

    assert design_status(make_state(design=on_record, signoffs=[signed_by_human()])) == "draft"
    assert design_status(make_state(accepted_risks=[risk], signoffs=[signed_by_human()])) == "draft"


def test_blocking_risk_blocks_final_unless_its_rule_has_an_exception() -> None:
    exception = ExceptionApproval(
        id="ex", rule="owasp-top10:A01", approver="ciso", reason="accepted", at=NOW
    )
    base = {"signoffs": [signed_by_human()], "accepted_risks": [blocking()]}

    assert design_status(make_state(**base)) == "draft"
    assert design_status(make_state(**base, exceptions=[exception])) == "final"
    assert (
        design_status(
            make_state(**{**base, "accepted_risks": [blocking(rule=None)]}, exceptions=[exception])
        )
        == "draft"
    )
    nonblocking = blocking().model_copy(update={"blocking": False})
    assert (
        design_status(make_state(signoffs=[signed_by_human()], accepted_risks=[nonblocking]))
        == "final"
    )


async def test_version_conformance_feeds_impacted_by_standards(
    make_composer_ctx: Callable[..., RunContext], run_composer: Run, store: InMemoryStore
) -> None:
    from datetime import UTC, datetime, timedelta

    from csa.standards.conformance import ControlAssessment, impacted_by_standards

    ctx = make_composer_ctx()
    assessment = ControlAssessment(
        pack_id="owasp-top10",
        control_id="A01",
        status="met",
        linked_ids=["rec-api_gateway"],
    )
    result = await run_composer(ctx, make_state(assessments=[assessment]))
    assert result["version"].conformance == [assessment]

    later = (datetime.now(UTC) + timedelta(seconds=10)).isoformat()
    await store.aput(
        NS.standards_changes(ORG),
        "owasp-top10",
        {"changes": [{"at": later, "control_ids": ["A01"]}]},
    )
    assert await impacted_by_standards(store, ORG) == [(PROJECT, ["A01"])]
