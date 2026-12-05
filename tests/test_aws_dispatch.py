"""Every per-cloud dispatch point picks the box and source map of the state's cloud, not GCP's."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from csa.config import Settings
from csa.context import RunContext, build_context
from csa.prompts import PromptRegistry
from csa.review import critics
from csa.review.critics import (
    catalog_critic,
    grounding_critic,
    research_completeness_critic,
)
from csa.review.stakeholders import role_tools
from csa.schemas.design import CloudDesign
from csa.stages import framing as framing_stage
from csa.stages import gates, grounded
from csa.stages.grounded import run_grounded
from tests.fakes import FakeAgentRunner
from tests.review.conftest import base_state, in_graph, rec
from tests.stages.conftest import framed


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore()


class Box:
    """GroundingTools stand-in that names every tool it hands out after its cloud."""

    def __init__(self, cloud: str, **extra: Any) -> None:
        self.cloud = cloud
        self.__dict__.update(extra)

    def as_langchain_tools(self, role: str) -> list[Any]:
        return [SimpleNamespace(name=f"{self.cloud}:{role}")]

    def __contains__(self, name: object) -> bool:
        return True

    def __getitem__(self, name: str) -> Any:
        return SimpleNamespace(name=f"{self.cloud}:{name}")


class MapStub:
    google_model_families: tuple[str, ...] = ()

    def __init__(self, cloud: str) -> None:
        self.cloud = cloud

    def required_kinds(self, *_: Any) -> set[str]:
        return {f"{self.cloud}_kind"}


def make_ctx(s: Settings, runner: Any = None, **fields: Any) -> RunContext:
    base: dict[str, Any] = {
        "tools": {"gcp": Box("gcp"), "aws": Box("aws")},
        "source_maps": {"gcp": MapStub("gcp"), "aws": MapStub("aws")},
        "skills": SimpleNamespace(skills_for=lambda _role: ()),
        "prompts": PromptRegistry(),
        "library_for": lambda *_: [],
        "critics": [],
    }
    return build_context(s, runner=runner or FakeAgentRunner({}), **{**base, **fields})


def aws_state(**over: Any) -> dict[str, Any]:
    return base_state(cloud="aws", **over)


def test_role_tools_use_the_state_cloud(s: Settings) -> None:
    tools = role_tools(make_ctx(s), aws_state(), "sre")  # type: ignore[arg-type]
    assert [t.name for t in tools] == ["aws:sre"]


class Empty(BaseModel):
    pass


async def test_run_grounded_uses_the_state_cloud_box_and_source_map(
    s: Settings, store: InMemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    async def spy(_rec: Any, source_map: Any, *_: Any, **__: Any) -> list[str]:
        seen.append(source_map)
        return []

    monkeypatch.setattr(grounded, "evidence_defects", spy)
    runner = FakeAgentRunner({"ideation": [Empty()]})
    ctx = make_ctx(s, runner)

    async def go(state: Any) -> Any:
        return await run_grounded(
            ctx, state, role="ideation", user="u", schema=Empty,
            records_of=lambda _o: [rec("r1")], extra_defects=lambda _o: [],
        )  # fmt: skip

    await in_graph(store, go, cloud="aws")
    assert runner.calls[0][4] == ["aws:ideation"]
    assert [m.cloud for m in seen] == ["aws"]


async def test_framing_offers_the_state_cloud_box(s: Settings, store: InMemoryStore) -> None:
    runner = FakeAgentRunner({"framing": [framed()]})
    ctx = make_ctx(s, runner)

    async def go(state: Any) -> Any:
        return await framing_stage.framing_node(state, ctx=ctx)

    await in_graph(store, go, cloud="aws", requirement="Build it")
    assert runner.calls[0][4] == ["aws:search_documents", "aws:search_standards"]


async def test_reopen_revalidates_with_the_design_cloud_box(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    used: list[Any] = []

    async def spy(d: CloudDesign, tools: Any, _settings: Settings) -> tuple[CloudDesign, list[str]]:
        used.append(tools)
        return d, []

    monkeypatch.setattr(gates, "revalidate", spy)
    await gates.reopen(aws_state(design=CloudDesign(cloud="aws", records=[rec("r1")])), make_ctx(s))  # type: ignore[arg-type]
    assert [t.cloud for t in used] == ["aws"]


async def test_grounding_critic_uses_the_state_cloud_source_map(
    s: Settings, store: InMemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    async def spy(_rec: Any, source_map: Any, *_: Any, **__: Any) -> list[str]:
        seen.append(source_map)
        return []

    monkeypatch.setattr(critics, "evidence_defects", spy)
    ctx = make_ctx(s)
    await in_graph(store, lambda st: grounding_critic(st, ctx), cloud="aws")
    assert [m.cloud for m in seen] == ["aws"]


async def test_research_critic_requires_the_state_clouds_evidence_kinds(
    s: Settings, store: InMemoryStore
) -> None:
    ctx = make_ctx(s)
    got = await in_graph(store, lambda st: research_completeness_critic(st, ctx), cloud="aws")
    assert [o.text for o in got] == ["r1: missing aws_kind evidence"]


async def test_catalog_critic_uses_the_state_cloud_box(s: Settings, store: InMemoryStore) -> None:
    async def never() -> Any:
        raise AssertionError("the GCP catalog was read for an AWS design")

    gcp = Box("gcp", publisher_models=never, billing_service_names=never)
    ctx = make_ctx(s, tools={"gcp": gcp, "aws": Box("aws")})
    # an AWS box has no Vertex catalog, so the critic does not apply
    aws_design = CloudDesign(
        cloud="aws", records=[rec("r1", "models", catalog_ids=["x"], model_surface="bedrock")]
    )
    got = await in_graph(store, lambda st: catalog_critic(st, ctx), cloud="aws", design=aws_design)
    assert got == []
