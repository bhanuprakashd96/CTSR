"""System resilience (spec 15a): faults injected at the model, network, budget and process
edges of the real graph and grounding tools. Models are `ScriptedChatModel`s or role-scripted
runners and the network is respx, so every run is deterministic."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest
import respx
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel, SecretStr

from csa.config import Settings, load_settings
from csa.context import RunContext
from csa.graph import build
from csa.graph.state import DesignState
from csa.grounding.checks import evidence_defects
from csa.grounding.gcp_backend import GcpBackend
from csa.grounding.source_map import SourceMap
from csa.grounding.tools import GroundingTools
from csa.hooks.policy import BudgetMiddleware
from csa.memory.store import make_checkpointer
from csa.memory.versions import list_versions
from csa.requirements.registry import RequirementRegistry
from csa.review.board import ArbiterOutput
from csa.review.critics import make_objection
from csa.review.stakeholders import RaisedObjection, StakeholderOutput
from csa.runtime import attempts
from csa.runtime.budget import CallBudget
from csa.runtime.runner import LangChainAgentRunner, MalformedModelOutput
from csa.schemas.manifest import Ruling
from csa.schemas.profile import OrgProfile
from tests.fakes import ScriptedChatModel, tool_call
from tests.graph.conftest import cfg, first_turn
from tests.graph.test_real_nodes import CEILING, ChargingRunner, Designer
from tests.grounding.conftest import MODEL_PAGE, NOW, VENDORS, ledger, no_token, record

Saver = BaseCheckpointSaver[Any]
MakeCtx = Callable[..., RunContext]
MakeTools = Callable[..., GroundingTools]
NewSaver = Callable[[], Awaitable[Saver]]
POSTGRES_URI = os.environ.get("CSA_POSTGRES_URI")
FALLBACK_ID = "google_genai:fallback-x"
COMMUNITY = "https://medium.com/gemini-context"
BILLING_SERVICES = "https://cloudbilling.googleapis.com/v1/services"
STAGE_NAMES = {n for n in build.NODES if n not in ("intake", "refine")}


class Out(BaseModel):
    answer: str


# --- model faults -------------------------------------------------------------------------


@pytest.fixture
def with_fallback(default_yaml: Path, full_env: dict[str, str]) -> Settings:
    env = {**full_env, "CSA__MODELS__FALLBACKS__REASONING": f"[{FALLBACK_ID}]"}
    return load_settings(default_yaml, env)


def real_runner(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, *models: ScriptedChatModel
) -> LangChainAgentRunner:
    """The production runner; each model the runner builds is the next of `models`."""
    queue = list(models)
    monkeypatch.setattr(attempts, "init_chat_model", lambda *_, **__: queue.pop(0))
    return LangChainAgentRunner(settings, lambda role: [])


async def test_primary_model_timeout_falls_back_to_the_fallback_model(
    with_fallback: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary = ScriptedChatModel(script=[TimeoutError("primary stalled")])
    fallback = ScriptedChatModel(script=[tool_call("Out", {"answer": "from fallback"})])
    runner = real_runner(with_fallback, monkeypatch, primary, fallback)
    out = await runner.run("lead", system="s", user="q", schema=Out)
    assert out == Out(answer="from fallback")
    assert (primary.requests, fallback.requests) == (1, 1)


async def test_all_models_down_ends_the_run_with_an_incomplete_partial_package(
    graph_for: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    down = ScriptedChatModel(script=[TimeoutError("down"), TimeoutError("down")])
    graph = graph_for(real_runner(settings, monkeypatch, down))
    await graph.ainvoke(first_turn(), cfg())
    state = (await graph.aget_state(cfg())).values
    assert down.requests == 2  # primary, then one retry: the 2x attempt budget
    assert state["status"] == "incomplete"
    assert state["error"].startswith("framing: all models failed")
    design_md = (Path(state["package_path"]) / "design.md").read_text()
    assert "**INCOMPLETE:** framing: all models failed" in design_md
    assert (await graph.aget_state(cfg())).next == ()


async def test_malformed_output_is_retried_once_then_flagged(
    graph_for: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    bad = tool_call("Out", {"wrong": 1})
    good = tool_call("Out", {"answer": "ok"})
    healed = ScriptedChatModel(script=[bad, good])
    runner = real_runner(settings, monkeypatch, healed)
    assert await runner.run("lead", system="s", user="q", schema=Out) == Out(answer="ok")
    assert healed.requests == 2

    broken = ScriptedChatModel(script=[tool_call("FramingOutput", {"wrong": 1})] * 3)
    graph = graph_for(real_runner(settings, monkeypatch, broken))
    await graph.ainvoke(first_turn(), cfg())
    state = (await graph.aget_state(cfg())).values
    assert broken.requests == 2  # the answer and its single revision
    assert state["status"] == "incomplete"
    assert state["error"].startswith("framing: malformed output")
    with pytest.raises(MalformedModelOutput):
        await real_runner(settings, monkeypatch, ScriptedChatModel(script=[bad, bad])).run(
            "lead", system="s", user="q", schema=Out
        )


# --- grounding faults ---------------------------------------------------------------------


def failing_docs(failure: Exception, counter: list[int]) -> Any:
    """A docs-search MCP tool that is down: it raises on every call."""

    async def search_documents(query: str) -> str:
        """Docs search."""
        counter.append(1)
        raise failure

    return StructuredTool.from_function(coroutine=search_documents, name="search_documents")


@pytest.fixture
def no_backoff(s: Settings) -> Settings:
    grounding = s.grounding.model_copy(update={"backoff_base_s": 0.0})
    return s.model_copy(update={"grounding": grounding})


async def test_docs_mcp_down_then_page_fetch_failing_gives_unverified(
    router: respx.MockRouter,
    client: httpx.AsyncClient,
    source_maps: dict[str, SourceMap],
    no_backoff: Settings,
) -> None:
    calls: list[int] = []
    backend = GcpBackend(
        "test-key",
        client,
        docs_tools=[failing_docs(httpx.ConnectError("mcp down"), calls)],
        token_provider=no_token,
    )
    tools = GroundingTools(
        no_backoff,
        cloud="gcp",
        backend=backend,
        source_maps=source_maps,
        vendors=VENDORS,
        client=client,
        clock=lambda: NOW,
    )
    claim = "Gemini 2.5 Pro has a 1048576 token context window"
    found = await tools.verify(claim, "model", None)
    assert found.source_url == "UNVERIFIED" and found.kind == "model"
    assert len(calls) == 2  # one retry, then give up

    page = router.get(MODEL_PAGE).respond(503)
    args = {"url": MODEL_PAGE, "query": "context window"}
    status = json.loads(await tools["fetch_official_page"].ainvoke(args))
    assert status["status"] == "UNVERIFIED"
    assert page.call_count == 2


async def test_pricing_503_is_retried_once_then_unverified(
    router: respx.MockRouter, make_tools: MakeTools, no_backoff: Settings
) -> None:
    route = router.get(BILLING_SERVICES).respond(503)
    tools = make_tools(settings=no_backoff)
    out = json.loads(await tools["gcp_price_lookup"].ainvoke({"service": "Cloud Run"}))
    assert out["status"] == "UNVERIFIED" and "503" in out["reason"]
    assert route.call_count == 2


async def test_pricing_recovers_when_the_retry_succeeds(
    router: respx.MockRouter, make_tools: MakeTools, no_backoff: Settings
) -> None:
    route = router.get(BILLING_SERVICES)
    route.side_effect = [httpx.Response(503), httpx.Response(200, json={"services": []})]
    tools = make_tools(settings=no_backoff)
    out = json.loads(await tools["gcp_price_lookup"].ainvoke({"service": "Cloud Run"}))
    assert out["status"] == "NOT_FOUND"
    assert route.call_count == 2


async def test_blog_contradicting_the_docs_loses_and_the_conflict_is_noted(
    router: respx.MockRouter,
    make_tools: MakeTools,
    source_maps: dict[str, SourceMap],
    s: Settings,
    store: InMemoryStore,
) -> None:
    claim = "Gemini 2.5 Pro has a 32000 token context window"
    router.get(COMMUNITY).respond(
        text="<meta name='author' content='Ada'><meta name='date' content='2026-11-01'>"
    )
    router.get(MODEL_PAGE).respond(text="Gemini 2.5 Pro context window: 1,048,576 tokens")
    found = await make_tools(f"hit {MODEL_PAGE}").verify(claim, "model", COMMUNITY)
    assert (found.tier, found.verification) == ("official", "conflicts_official")
    assert str(found.source_url) == MODEL_PAGE

    await ledger(store, MODEL_PAGE)
    rec = record(evidence=[found])
    defects = await evidence_defects(
        rec, source_maps["gcp"], OrgProfile(), s, store=store, org_id="default", project_id="p1"
    )
    assert (
        f"r1: claim {claim!r} conflicts with an official source; use the official value" in defects
    )


# --- budget faults ------------------------------------------------------------------------


@pytest.fixture
def ceiling_settings(settings: Settings) -> Settings:
    resilience = settings.resilience.model_copy(update={"run_model_call_ceiling": CEILING})
    return settings.model_copy(update={"resilience": resilience})


def real_graph(
    make_ctx: MakeCtx, own: Settings, store: InMemoryStore, runner: Any, saver: Saver, **fields: Any
) -> Any:
    ctx = make_ctx(runner, own=own, budget=CallBudget(own), **fields)
    return build.build_graph(ctx, checkpointer=saver, store=store)


async def test_run_budget_stops_a_runaway_debate(
    make_ctx: MakeCtx, ceiling_settings: Settings, store: InMemoryStore
) -> None:
    unbounded = ceiling_settings.review.model_copy(update={"max_debate_rounds": 1000})
    tight = ceiling_settings.resilience.model_copy(update={"run_model_call_ceiling": 80})
    own = ceiling_settings.model_copy(update={"review": unbounded, "resilience": tight})
    objection = RaisedObjection(record_id="cloud_design-run", text="Cold starts break the SLO")
    raised = make_objection("sre", objection.text, record_id=objection.record_id)
    revise = Ruling(objection_id=raised.id, outcome="revise", reasoning="never satisfied")
    script: dict[str, list[BaseModel]] = {
        "sre": [StakeholderOutput(objections=[objection])] * 500,
        "arbiter": [ArbiterOutput(rulings=[revise])] * 500,
    }
    budget = CallBudget(own)
    runner = ChargingRunner(budget, script)
    designer = Designer()
    ctx = make_ctx(runner, own=own, budget=budget, design_agent_factory=designer)
    graph = build.build_graph(ctx, checkpointer=InMemorySaver(), store=store)

    await graph.ainvoke(first_turn(), cfg())
    state = (await graph.aget_state(cfg())).values
    assert state["status"] == "incomplete"
    assert state["error"].startswith("review_board: model call ceiling 80 exceeded")
    assert 1 <= state["debate_round"] < 1000 and designer.calls == state["debate_round"] + 1
    spend = await budget.summary(store, "default", "t1", state["run_seq"])
    assert spend["calls"] > 80  # reviewers already in flight finish; nothing new starts
    assert "**INCOMPLETE:**" in Path(state["package_path"], "design.md").read_text()


async def test_budget_exceeded_inside_a_subagent_task_ends_the_run_incomplete(
    make_ctx: MakeCtx, ceiling_settings: Settings, store: InMemoryStore
) -> None:
    exhausted = ceiling_settings.resilience.model_copy(update={"run_model_call_ceiling": 0})
    own = ceiling_settings.model_copy(update={"resilience": exhausted})
    budget = CallBudget(own)
    lead = ScriptedChatModel(
        script=[
            tool_call("task", {"description": "design the data layer", "subagent_type": "data"}),
            AIMessage(content="all designed"),
        ]
    )
    specialist = ScriptedChatModel(script=[AIMessage(content="never reached")])
    agent = create_deep_agent(
        model=lead,
        subagents=[
            {
                "name": "data",
                "description": "data specialist",
                "system_prompt": "design",
                "model": specialist,
                "middleware": [BudgetMiddleware(budget, "data")],
            }
        ],
        checkpointer=False,
    )
    ctx_runner = ChargingRunner(CallBudget(ceiling_settings), {})
    ctx = make_ctx(
        ctx_runner,
        own=ceiling_settings,
        budget=CallBudget(ceiling_settings),
        design_agent_factory=lambda *_, **__: agent,
    )
    graph = build.build_graph(ctx, checkpointer=InMemorySaver(), store=store)

    await graph.ainvoke(first_turn(), cfg())
    state = (await graph.aget_state(cfg())).values
    assert state["status"] == "incomplete"
    assert state["error"].startswith("cloud_design: model call ceiling 0 exceeded")
    assert specialist.requests == 0 and lead.requests == 1
    assert "**INCOMPLETE:**" in Path(state["package_path"], "design.md").read_text()
    assert (await graph.aget_state(cfg())).next == ()


# --- process and database faults ----------------------------------------------------------


class ProcessKilled(RuntimeError):
    """Stands in for the process dying: it is not a run-ending error, so nothing catches it."""


needs_postgres = [
    pytest.mark.integration,
    pytest.mark.skipif(not POSTGRES_URI, reason="needs CSA_POSTGRES_URI"),
]


@pytest.fixture
async def open_postgres(settings: Settings) -> AsyncIterator[NewSaver]:
    """Opens a Postgres checkpointer on a new connection, as a freshly started process would."""
    opened: list[Any] = []

    async def open_saver() -> Saver:
        uri = SecretStr(POSTGRES_URI or "")
        pg = settings.model_copy(
            update={"secrets": settings.secrets.model_copy(update={"postgres_uri": uri})}
        )
        saver = await make_checkpointer(pg)
        opened.append(saver)
        return saver

    yield open_saver
    for saver in opened:
        if not saver.conn.closed:
            await saver.conn.close()


@pytest.fixture(params=["memory", pytest.param("postgres", marks=needs_postgres)])
def new_saver(request: pytest.FixtureRequest) -> NewSaver:
    """Opens a checkpointer: the one in-memory saver (whose state survives the 'kill'), or a new
    Postgres connection each time."""
    if request.param == "postgres":
        return request.getfixturevalue("open_postgres")  # type: ignore[no-any-return]
    memory = InMemorySaver()

    async def open_memory() -> Saver:
        return memory

    return open_memory


def thread_config() -> dict[str, Any]:
    return cfg(f"resilience-{uuid.uuid4().hex}")


def fail_first_run_of(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    fault: Callable[[], Awaitable[None]],
    error: type[Exception] | None = None,
) -> None:
    """Node `name` runs `fault()` the first time it is called, then (when `error` is given)
    raises it in place of the real node, as a process death mid-node would."""
    real = build.NODES[name]
    fired: list[bool] = []

    async def faulty(state: DesignState, *, ctx: RunContext) -> Any:
        if not fired:
            fired.append(True)
            await fault()
            if error is not None:
                raise error(name)
        return await real(state, ctx=ctx)

    monkeypatch.setitem(build.NODES, name, faulty)


async def no_fault() -> None:
    return None


async def names_streamed(graph: Any, value: Any, config: dict[str, Any]) -> list[str]:
    seen: list[str] = []
    async for chunk in graph.astream(value, config, stream_mode="updates"):
        seen += [name for name in chunk if name in STAGE_NAMES]
    return seen


async def test_kill_between_cost_review_and_review_board_resumes_at_review_board(
    make_ctx: MakeCtx,
    ceiling_settings: Settings,
    store: InMemoryStore,
    new_saver: NewSaver,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = thread_config()
    first_designer = Designer()
    fail_first_run_of(monkeypatch, "review_board", no_fault, ProcessKilled)
    graph = real_graph(
        make_ctx, ceiling_settings, store, ChargingRunner(CallBudget(ceiling_settings), {}),
        await new_saver(), design_agent_factory=first_designer,
    )  # fmt: skip
    with pytest.raises(ProcessKilled):
        await graph.ainvoke(first_turn(), thread)
    assert first_designer.calls == 1

    monkeypatch.undo()
    restarted = Designer()
    graph = real_graph(
        make_ctx, ceiling_settings, store, ChargingRunner(CallBudget(ceiling_settings), {}),
        await new_saver(), design_agent_factory=restarted,
    )  # fmt: skip
    assert (await graph.aget_state(thread)).next == ("review_board",)
    ran = await names_streamed(graph, None, thread)
    assert ran[0] == "review_board" and ran[-1] == "composer"
    assert "cloud_design" not in ran and "cost_review" not in ran and restarted.calls == 0
    state = (await graph.aget_state(thread)).values
    assert state["status"] == "draft" and not state.get("error")
    assert len(await list_versions(store, "default", state["project_id"])) == 1


async def terminate_connection(saver: Any) -> None:
    """Kill the checkpointer's database session from outside, as a Postgres restart would."""
    row = await (await saver.conn.execute("select pg_backend_pid() as pid")).fetchone()
    async with await psycopg.AsyncConnection.connect(POSTGRES_URI, autocommit=True) as admin:
        await admin.execute("select pg_terminate_backend(%s)", (row["pid"],))


@pytest.mark.integration
@pytest.mark.skipif(not POSTGRES_URI, reason="needs CSA_POSTGRES_URI")
async def test_postgres_restart_mid_run_resumes_from_the_last_checkpoint_without_duplicates(
    make_ctx: MakeCtx,
    ceiling_settings: Settings,
    store: InMemoryStore,
    open_postgres: NewSaver,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = thread_config()
    saver = await open_postgres()

    async def restart_database() -> None:
        await terminate_connection(saver)

    fail_first_run_of(monkeypatch, "review_board", restart_database)
    graph = real_graph(
        make_ctx, ceiling_settings, store, ChargingRunner(CallBudget(ceiling_settings), {}),
        saver, design_agent_factory=Designer(),
    )  # fmt: skip
    with pytest.raises(psycopg.Error):
        await graph.ainvoke(first_turn(), thread)

    monkeypatch.undo()
    graph = real_graph(
        make_ctx, ceiling_settings, store, ChargingRunner(CallBudget(ceiling_settings), {}),
        await open_postgres(), design_agent_factory=Designer(),
    )  # fmt: skip
    resumed = await graph.aget_state(thread)
    assert resumed.next or resumed.tasks  # the last durable checkpoint still has work to do
    project = resumed.values["project_id"]
    registry = RequirementRegistry("default")
    before = [r.id for r in await registry.list(store, project_id=project)]

    ran = await names_streamed(graph, None, thread)

    assert ran[-1] == "composer"
    after = [r.id for r in await registry.list(store, project_id=project)]
    assert before == after and len(set(after)) == len(after) >= 1
    [only] = await list_versions(store, "default", project)
    assert only.version == 1
    assert (await graph.aget_state(thread)).values["status"] == "draft"


# --- replay determinism -------------------------------------------------------------------

UNORDERED_NAMESPACES = {"budget", "audit"}


def plain(value: Any) -> Any:
    """A comparable form of a node's return value."""
    if isinstance(value, Command):
        return {"goto": value.goto, "update": plain(value.update)}
    if isinstance(value, dict):  # `at` is the replay's own wall-clock time, not content
        return {k: plain(v) for k, v in value.items() if k != "at"}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, BaseMessage):
        return (value.type, value.content)
    if isinstance(value, BaseModel):
        return plain(value.model_dump(mode="json"))
    return value


async def store_keys(store: InMemoryStore) -> set[tuple[tuple[str, ...], str]]:
    """Every (namespace, key) in the store, less the append-only budget and audit records."""
    items = await store.asearch(("default",), limit=100_000)
    return {(i.namespace, i.key) for i in items if i.namespace[1] not in UNORDERED_NAMESPACES}


async def test_every_node_replayed_on_the_same_state_gives_the_same_update_and_no_new_writes(
    make_ctx: MakeCtx,
    ceiling_settings: Settings,
    store: InMemoryStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replays: dict[str, tuple[Any, Any, set[Any]]] = {}

    def replayed(name: str, real: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        async def node(state: DesignState, *, ctx: RunContext) -> Any:
            first = await real(state, ctx=ctx)
            written = await store_keys(store)
            second = await real(state, ctx=ctx)
            new = (await store_keys(store)) - written
            replays[name] = (plain(first), plain(second), new)
            return first

        return node

    for name, real in dict(build.NODES).items():
        monkeypatch.setitem(build.NODES, name, replayed(name, real))
    graph = real_graph(
        make_ctx, ceiling_settings, store, ChargingRunner(CallBudget(ceiling_settings), {}),
        InMemorySaver(), design_agent_factory=Designer(),
    )  # fmt: skip
    await graph.ainvoke(first_turn(), cfg())

    state = (await graph.aget_state(cfg())).values
    assert state["status"] == "draft"
    assert {"intake", "framing", "cloud_design", "review_board", "composer"} <= set(replays)
    for name, (first, second, new) in replays.items():
        assert first == second, f"{name} returned a different update on replay"
        assert not new, f"{name} wrote new store entries on replay: {sorted(new)}"
    assert len(await list_versions(store, "default", state["project_id"])) == 1
