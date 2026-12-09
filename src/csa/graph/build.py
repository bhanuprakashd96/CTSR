"""The design graph: every stage wired in canonical order. Each node streams progress, and a
run-ending error (budget, models, malformed output) ends the run in the composer."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_config, get_stream_writer
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Command

from csa.cloud.design_agent import cloud_design_node, default_design_agent_factory
from csa.config import Settings, load_settings
from csa.context import RunContext, build_context
from csa.deliverables.package import all_records
from csa.graph.routing import next_stage
from csa.graph.state import DesignState
from csa.grounding.evidence import all_vendor_hosts, load_vendors
from csa.grounding.source_map import load_source_maps
from csa.grounding.tools import GroundingTools
from csa.hooks.stack import middleware_for
from csa.memory.versions import DECISIONS_FILE
from csa.observability import timed_stage
from csa.program.service import ProgramService
from csa.prompts import PromptRegistry
from csa.review.board import review_board_node
from csa.review.critics import CRITICS
from csa.review.external import external_rebut_node, external_review_node
from csa.runtime.attempts import bind_stream_writer, reset_stream_writer
from csa.runtime.budget import BudgetExceeded
from csa.runtime.runner import AllModelsFailed, MalformedModelOutput
from csa.schemas.profile import OrgProfile
from csa.skills.registry import SkillRegistry
from csa.stages.composer import composer_node
from csa.stages.cost_review import cost_review_node
from csa.stages.feasibility import feasibility_node
from csa.stages.framing import framing_node, register_requirements_node
from csa.stages.gates import (
    ask_missing_facts_node,
    budget_gate_node,
    compliance_gate_node,
    decomposition_gate_node,
    requirement_placement_node,
    review_gate,
)
from csa.stages.ideation import ideation_node
from csa.stages.intake import intake_node
from csa.stages.planning import planning_node
from csa.stages.refine import ROLE as REFINE_ROLE
from csa.stages.refine import refine_middleware, refine_node
from csa.standards.library import load_library

Node = Callable[..., Awaitable[Any]]


class Bound(Protocol):
    """A node bound to its RunContext: takes the state only."""

    def __call__(self, state: DesignState) -> Any: ...


NODES: dict[str, Node] = {
    "intake": intake_node,
    "refine": refine_node,
    "requirement_placement": requirement_placement_node,
    "framing": framing_node,
    "ask_missing_facts": ask_missing_facts_node,
    "decomposition_gate": decomposition_gate_node,
    "compliance_gate": compliance_gate_node,
    "register_requirements": register_requirements_node,
    "ideation": ideation_node,
    "feasibility": feasibility_node,
    "cloud_design": cloud_design_node,
    "cost_review": cost_review_node,
    "budget_gate": budget_gate_node,
    "review_board": review_board_node,
    "external_rebut": external_rebut_node,
    "external_review": external_review_node,
    "planning": planning_node,
    "composer": composer_node,
}
GATED_STAGES = ("framing", "ideation", "feasibility", "cost_review", "planning")


class StageDeadlineExceeded(Exception):
    """A stage ran past its wall-clock deadline (`resilience.stage_timeouts_s`)."""

    def __init__(self, stage: str, seconds: float) -> None:
        super().__init__(f"stage {stage!r} passed its {seconds:g} s deadline")


RUN_ENDING = (BudgetExceeded, AllModelsFailed, MalformedModelOutput, StageDeadlineExceeded)
COMPOSER = "composer"


def _to(target: str) -> Callable[[DesignState], str]:
    return lambda _state: target


# Successors of the nodes that return a plain update (each gated stage passes its review gate).
ROUTES: dict[str, Callable[[DesignState], str]] = {
    "register_requirements": _to("review_gate_framing"),
    "review_gate_framing": _to("ideation"),
    "ideation": _to("review_gate_ideation"),
    "review_gate_ideation": lambda s: next_stage("ideation", s),
    "feasibility": _to("review_gate_feasibility"),
    "review_gate_feasibility": lambda s: (
        "budget_gate" if s.get("budget_conflict") else "cloud_design"
    ),
    "cost_review": lambda s: (
        "budget_gate" if s.get("budget_conflict") else "review_gate_cost_review"
    ),
    "review_gate_cost_review": _to("review_board"),
    "planning": _to("review_gate_planning"),
    "review_gate_planning": _to(COMPOSER),
}
# Where each node may go (for the drawn graph); every node may also end in the composer.
DESTINATIONS: dict[str, tuple[str, ...]] = {
    "intake": ("refine", "requirement_placement", "framing"),
    "refine": (
        "requirement_placement",
        "framing",
        "ideation",
        "feasibility",
        "cloud_design",
        "review_board",
        END,
    ),
    "requirement_placement": (
        "budget_gate",
        "framing",
        "ideation",
        "feasibility",
        "cloud_design",
        "review_board",
        END,
    ),
    "framing": (
        "ask_missing_facts",
        "decomposition_gate",
        "compliance_gate",
        "register_requirements",
    ),
    "ask_missing_facts": ("framing",),
    "decomposition_gate": ("compliance_gate", "register_requirements"),
    "compliance_gate": ("framing", "register_requirements", "cost_review"),
    "register_requirements": ("review_gate_framing",),
    "review_gate_framing": ("ideation",),
    "ideation": ("review_gate_ideation",),
    "review_gate_ideation": ("feasibility",),
    "feasibility": ("review_gate_feasibility",),
    "review_gate_feasibility": ("cloud_design", "budget_gate"),
    "cloud_design": ("cost_review", "compliance_gate"),
    "cost_review": ("budget_gate", "review_gate_cost_review"),
    "review_gate_cost_review": ("review_board",),
    "budget_gate": ("review_board", "cloud_design", "requirement_placement"),
    "review_board": ("cloud_design", "external_rebut", "external_review"),
    "external_rebut": ("external_review",),
    "external_review": ("planning", "external_rebut", "external_review", "cloud_design"),
    "planning": ("review_gate_planning",),
    "review_gate_planning": (),
}


def _event(stage: str, status: str, detail: str = "") -> None:
    get_stream_writer()({"stage": stage, "status": status, "detail": detail})


def incomplete_package(state: DesignState, error: str, settings: Settings) -> dict[str, Any]:
    """The composer's error path: a minimal package that carries the error and the records made
    so far. Makes no model calls and writes no version."""
    project = state.get("project_id", "unscoped")
    out = Path(settings.output_dir) / project / f"incomplete-run{state.get('run_seq', 0)}"
    out.mkdir(parents=True, exist_ok=True)
    status = {"status": "incomplete", "error": error, "project_id": project}
    (out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    records = [r.model_dump(mode="json") for r in all_records(state)]
    (out / DECISIONS_FILE).write_text(json.dumps(records, indent=2), encoding="utf-8")
    text = f"The run ended early and the package is incomplete: {error}. Package: {out}"
    return {
        "status": "incomplete",
        "error": error,
        "package_path": str(out),
        "messages": [AIMessage(content=text)],
    }


IDENTITY_KEYS = ("org_id", "project_id", "run_seq")


@contextmanager
def run_identity_bound(state: DesignState) -> Iterator[None]:
    """Expose the state's org, project and run sequence in the runnable config while a node
    runs, so the hooks (budget, audit, evidence ledger) charge and record against this run."""
    config = get_config()
    identity = {k: state[k] for k in IDENTITY_KEYS if k in state}  # type: ignore[literal-required]
    configurable = {**config.get("configurable", {}), **identity}
    token = var_child_runnable_config.set({**config, "configurable": configurable})
    try:
        yield
    finally:
        var_child_runnable_config.reset(token)


async def _within_deadline(work: Awaitable[Any], name: str, seconds: float) -> Any:
    """Await a stage's work, ending it with StageDeadlineExceeded once `seconds` pass."""
    try:
        async with asyncio.timeout(seconds) as limit:
            return await work
    except TimeoutError as err:
        if limit.expired():
            raise StageDeadlineExceeded(name, seconds) from err
        raise


def guarded(name: str, node: Bound, settings: Settings) -> Bound:
    """Streams the node's progress and turns a run-ending error into the end of the run: the
    composer for every node, END (after a minimal package) for the composer itself. LangGraph
    control flow (`GraphBubbleUp`, which includes interrupts) passes through unchanged. A plain
    update is routed to the node's canonical successor."""
    route = ROUTES.get(name)
    resilience = settings.resilience
    deadline = resilience.stage_timeouts_s.get(name, resilience.stage_timeout_s)

    async def run(state: DesignState) -> Any:
        _event(name, "started")
        writer_token = bind_stream_writer(get_stream_writer())
        try:
            thread = str(get_config().get("configurable", {}).get("thread_id", ""))
            with run_identity_bound(state), timed_stage(thread, name):
                out = await _within_deadline(node(state), name, deadline)
        except GraphBubbleUp:
            _event(name, "waiting", "paused for the architect")
            raise
        except RUN_ENDING as err:
            detail = f"{name}: {err}"
            _event(name, "error", detail)
            if name == COMPOSER:
                return incomplete_package(state, detail, settings)
            return Command(goto=COMPOSER, update={"error": detail, "failed_stage": name})
        finally:
            reset_stream_writer(writer_token)
        _event(name, "done")
        if route is not None and isinstance(out, dict):
            return Command(update=out, goto=route({**state, **out}))
        return out

    run.__name__ = name
    return run


def build_graph(
    ctx: RunContext,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None,
    store: BaseStore | None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the design graph. Under `langgraph dev`/server pass None for both: the platform
    supplies its checkpointer and store."""
    graph = StateGraph(DesignState)
    nodes: dict[str, Node] = {**NODES, **{f"review_gate_{s}": review_gate(s) for s in GATED_STAGES}}
    for name, fn in nodes.items():
        destinations = DESTINATIONS.get(name)
        bound = guarded(name, partial(fn, ctx=ctx), ctx.settings)
        if destinations is None:
            graph.add_node(name, bound)
        else:
            graph.add_node(name, bound, destinations=(*destinations, COMPOSER))
    graph.add_edge(START, "intake")
    graph.add_edge(COMPOSER, END)
    return graph.compile(checkpointer=checkpointer, store=store)


async def production_context(settings: Settings) -> RunContext:
    """RunContext with the real runner, hooks, grounding tools, skills, prompts and standards."""
    source_maps, vendors, skills, prompts = await asyncio.gather(
        asyncio.to_thread(load_source_maps, settings.paths.sources_dir),
        asyncio.to_thread(load_vendors, settings.paths.vendors),
        asyncio.to_thread(SkillRegistry, settings),
        asyncio.to_thread(PromptRegistry),
    )
    hosts = all_vendor_hosts(vendors)
    tools = await GroundingTools.create_all(settings, source_maps=source_maps, vendors=vendors)

    def middleware(role: str, ctx: RunContext) -> list[AgentMiddleware]:
        from csa.hooks.compaction import ContextCompactionMiddleware

        compaction = ContextCompactionMiddleware(
            keep_recent_tools=settings.cache.compact_keep_recent_tools,
            compact_after_chars=settings.cache.compact_message_chars,
            batch=settings.cache.compact_batch,
        )
        extra = refine_middleware(settings) if role == REFINE_ROLE else []
        return [*middleware_for(role, ctx, vendor_hosts=hosts), compaction, *extra]

    async def library_for(store: BaseStore, profile: OrgProfile, org_id: str) -> Any:
        return await load_library(settings, profile, store, org_id)

    return build_context(
        settings,
        middleware_for=middleware,
        tools=tools,
        docs_map=next((t.docs_map for t in tools.values() if t.docs_map is not None), None),
        design_agent_factory=default_design_agent_factory,
        library_for=library_for,
        skills=skills,
        prompts=prompts,
        source_maps=source_maps,
        critics=list(CRITICS),
        programs=ProgramService(settings.org_id),
    )


_GRAPH_LOCK = asyncio.Lock()
_GRAPH_CACHE: tuple[tuple[str, int, str], CompiledStateGraph[Any, Any, Any, Any]] | None = None


def _ensure_exe_dir_on_path() -> None:
    """Ensure the virtualenv bin directory (e.g. `dot` for Graphviz) is discoverable on PATH."""
    exe_dir = str(Path(sys.executable).parent)
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if exe_dir not in parts:
        os.environ["PATH"] = f"{exe_dir}{os.pathsep}{os.environ['PATH']}" if parts[0] else exe_dir


async def make_graph() -> CompiledStateGraph[Any, Any, Any, Any]:
    """Graph factory for `langgraph.json` (the platform supplies checkpointer and store).
    Caches the compiled graph + MCP grounding tools across requests for the same config."""
    global _GRAPH_CACHE
    _ensure_exe_dir_on_path()
    settings = await asyncio.to_thread(load_settings)
    key = (settings.model_dump_json(), id(GroundingTools), str(Path.cwd()))
    if _GRAPH_CACHE is not None and _GRAPH_CACHE[0] == key:
        return _GRAPH_CACHE[1]
    async with _GRAPH_LOCK:
        if _GRAPH_CACHE is not None and _GRAPH_CACHE[0] == key:
            return _GRAPH_CACHE[1]
        compiled = build_graph(await production_context(settings), checkpointer=None, store=None)
        _GRAPH_CACHE = (key, compiled)
        return compiled
