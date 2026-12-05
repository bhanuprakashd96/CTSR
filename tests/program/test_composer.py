from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore

from csa.context import RunContext
from csa.memory.store import NS
from csa.program.model import ProgramProject
from csa.program.service import ProgramService
from csa.stages import composer as composer_module
from tests.deliverables.conftest import (  # noqa: F401  (fixtures)
    PROJECT,
    make_composer_ctx,
    make_state,
    run_composer,
    store,
)
from tests.grounding.conftest import record

Run = Callable[..., Any]


def text_of(result: dict[str, Any]) -> str:
    return str(result["messages"][-1].text)


async def test_composer_promotes_shared_decisions_flags_impact_and_writes_the_program_view(
    make_composer_ctx: Callable[..., RunContext],  # noqa: F811
    run_composer: Run,  # noqa: F811
    store: InMemoryStore,  # noqa: F811
) -> None:
    svc = ProgramService("default")
    projects = [
        ProgramProject(project_id=PROJECT, title="Video", scope="videos", status="designing"),
        ProgramProject(project_id="p2", title="Portal", scope="portal", status="draft",
                       depends_on=[PROJECT], latest_version=1),
        ProgramProject(project_id="p3", title="Data platform", scope="data"),
    ]  # fmt: skip
    made = await svc.create(store, "Media platform", projects)
    old = record(id="old-auth", layer="authentication", chosen="Old IdP")
    await svc.promote_shared_decision(store, made.id, old, PROJECT)
    ctx = make_composer_ctx(programs=svc)

    result = await run_composer(ctx, make_state(program_id=made.id))

    text = text_of(result)
    assert "Next planned project in the program: Data platform." in text
    assert (
        "Program project Portal (p2) is impacted: shared decision authentication changed to "
        "'pick authentication' in project Video" in text
    )
    program = await svc.get(store, made.id)
    assert program is not None
    assert [(p.project_id, p.status, p.latest_version) for p in program.projects] == [
        (PROJECT, "draft", 1),
        ("p2", "impacted", 1),
        ("p3", "planned", None),
    ]
    assert "authentication" in {s.id for s in program.shared_decisions}
    package = Path(result["package_path"])
    md = (package / "program.md").read_text()
    assert "# Program: Media platform" in md and "| Portal | p2 | impacted | v1 |" in md
    assert "Video" in (package / "diagrams" / "program.mmd").read_text()


async def test_a_standalone_project_has_no_program_overhead(
    make_composer_ctx: Callable[..., RunContext],  # noqa: F811
    run_composer: Run,  # noqa: F811
    store: InMemoryStore,  # noqa: F811
) -> None:
    ctx = make_composer_ctx(programs=ProgramService("default"))

    result = await run_composer(ctx, make_state())

    package = Path(result["package_path"])
    assert not (package / "program.md").exists()
    assert not (package / "diagrams" / "program.mmd").exists()
    assert "Program" not in text_of(result)
    assert await store.asearch(NS.programs("default")) == []


async def test_program_view_on_a_designless_aws_run_keeps_the_aws_cloud(
    make_composer_ctx: Callable[..., RunContext],  # noqa: F811
    run_composer: Run,  # noqa: F811
    store: InMemoryStore,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = ProgramService("default")
    projects = [ProgramProject(project_id=PROJECT, title="Video", scope="videos")]
    made = await svc.create(store, "Media platform", projects)
    seen: list[str] = []
    real = composer_module.write_package

    def spy(state: Any, out: Any) -> Any:
        seen.append(state["design"].cloud)
        return real(state, out)

    monkeypatch.setattr(composer_module, "write_package", spy)
    state = make_state(program_id=made.id, cloud="aws")
    del state["design"]

    await run_composer(make_composer_ctx(programs=svc), state)

    assert seen == ["aws"]
