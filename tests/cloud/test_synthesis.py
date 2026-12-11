"""The synthesis pipeline's pieces: the evidence pack read in code and the designer that writes
the design agent's files from one call per batch."""

from __future__ import annotations

import json
from collections.abc import Collection
from types import SimpleNamespace
from typing import Any

import pytest
from deepagents.backends.utils import create_file_data
from langchain_core.messages import HumanMessage

from csa.cloud import pack
from csa.cloud.collector import FMEA, LINKS, THREATS, collect, file_text
from csa.cloud.pack import FETCH_TOOL, PackPage, base_targets, outline_targets, pack_section
from csa.cloud.synthesis import ArtefactsOutput, SynthesisDesigner, SynthesisOutput
from csa.config import Settings
from csa.grounding.source_map import SourceMap
from csa.prompts import PromptRegistry
from csa.runtime.runner import MalformedModelOutput
from csa.schemas.outline import ArchitectureOutline, OutlineComponent
from csa.schemas.profile import OrgProfile
from tests.cloud.conftest import design_files, rec

BATCHES = {"platform": ("compute_infra",), "data_ai": ("data",)}


class Page:
    def __init__(self, fail: Collection[str]) -> None:
        self.fail = set(fail)

    async def ainvoke(self, args: dict[str, str]) -> str:
        if args["url"] in self.fail:
            return json.dumps({"status": "UNVERIFIED", "error": "404"})
        return json.dumps({"url": args["url"], "passages": [{"text": f"about {args['query']}"}]})


class Tools:
    def __init__(self, fail: Collection[str] = ()) -> None:
        self.page = Page(fail)

    def __contains__(self, name: object) -> bool:
        return name == FETCH_TOOL

    def __getitem__(self, name: str) -> Page:
        return self.page


def outline(product: str = "run") -> ArchitectureOutline:
    api = OutlineComponent(
        name="api", service="Cloud Run", area="compute_model", product=product, query="limits"
    )
    return ArchitectureOutline(components=[api], integration_style="sync")


def test_base_pages_need_no_product_and_outline_pages_fill_it(gcp_map: SourceMap) -> None:
    base = base_targets(gcp_map, "an HR bot")
    assert base and all("{" not in t.url and t.area == "" for t in base)
    assert len({t.url for t in base}) == len(base)
    own = outline_targets(gcp_map, outline())
    assert "https://cloud.google.com/run/docs" in {t.url for t in own}
    assert {t.area for t in own} == {"compute_model"}
    assert {t.query for t in own} == {"limits"} and {t.product for t in own} == {"run"}
    assert outline_targets(gcp_map, outline(product="")) == []


async def test_pages_are_read_in_code_ledgered_and_failures_left_out(
    s: Settings, gcp_map: SourceMap, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledgered: list[dict[str, str]] = []

    async def record(entries: list[dict[str, str]]) -> None:
        ledgered.extend(entries)

    monkeypatch.setattr(pack, "record_evidence", record)
    targets = outline_targets(gcp_map, outline())
    ctx = SimpleNamespace(
        tools={"gcp": Tools({targets[0].url})}, settings=s, source_maps={"gcp": gcp_map}
    )

    read = await pack.read_targets(ctx, "gcp", targets[:3])  # type: ignore[arg-type]
    pages = [p for _, p in read if p is not None]

    assert [t for t, _ in read] == targets[:3] and read[0][1] is None
    assert [p.url for p in pages] == [t.url for t in targets[1:3]]
    assert [e["url"] for e in ledgered] == [p.url for p in pages]
    assert {e["tier"] for e in ledgered} == {"official"}
    assert all(p.text == "about limits" for p in pages)


async def test_no_page_tool_means_an_empty_pack(s: Settings, gcp_map: SourceMap) -> None:
    ctx = SimpleNamespace(tools={}, settings=s, source_maps={"gcp": gcp_map})
    targets = outline_targets(gcp_map, outline())
    assert await pack.read_targets(ctx, "gcp", targets) == []  # type: ignore[arg-type]


def test_a_prompt_gets_shared_pages_and_only_its_own_areas_pages() -> None:
    pages = [
        PackPage(url="https://a/shared", kind="docs", text="s" * 5000),
        PackPage(url="https://a/run", kind="docs", area="compute_model", text="run"),
        PackPage(url="https://a/sql", kind="docs", area="operational_db", text="sql"),
    ]
    text = pack_section(pages, {"compute_model"}, page_chars=100)
    assert "https://a/shared" in text and "https://a/run" in text
    assert "https://a/sql" not in text
    assert "s" * pack.SHARED_CHARS in text and "s" * (pack.SHARED_CHARS + 1) not in text
    assert "UNVERIFIED" in pack_section([], page_chars=100)


class Runner:
    """Records each call's areas; a batch answers with one record per area."""

    def __init__(self, fail: Collection[str] = (), empty: Collection[str] = ()) -> None:
        self.calls: list[str] = []
        self.users: list[str] = []
        self.fail = set(fail)
        self.empty = set(empty)

    async def run(self, role: str, *, schema: type[Any], user: str, **_: Any) -> Any:
        self.users.append(user)
        if schema is ArtefactsOutput:
            self.calls.append("artefacts")
            raw = design_files([rec("r", "compute_model")])
            return ArtefactsOutput(fmea=json.loads(raw[FMEA]), threats=json.loads(raw[THREATS]))
        areas = user.split("## Your areas\n", 1)[1].split("\n", 1)[0].split(", ")
        self.calls.append(",".join(areas))
        if self.fail & set(areas):
            raise MalformedModelOutput(role, "bad json")
        if self.empty & set(areas):
            return SynthesisOutput()
        return SynthesisOutput(records=[rec(f"rec-{a}", a) for a in areas])


def designer(s: Settings, runner: Runner, areas: Any = None) -> SynthesisDesigner:
    design = s.design.model_copy(update={"pipeline": "synthesis", "synthesis_batches": BATCHES})
    settings = s.model_copy(update={"design": design})
    ctx = SimpleNamespace(settings=settings, prompts=PromptRegistry(), runner=runner)
    return SynthesisDesigner(
        ctx,  # type: ignore[arg-type]
        "gcp",
        areas,
        profile=OrgProfile(),
        library=[],
        shared=[],
        pages=[],
    )


def task(*fixes: str) -> dict[str, Any]:
    return {"messages": [HumanMessage("task"), *(HumanMessage(f) for f in fixes)]}


async def test_first_pass_runs_every_batch_once_then_the_artefacts(s: Settings) -> None:
    runner = Runner()
    out = await designer(s, runner).ainvoke({**task(), "files": {}})

    assert len(runner.calls) == 4 and runner.calls[-1] == "artefacts"  # 2 named, 1 other
    found = collect(out["files"], cloud="gcp", require_diagrams=False)
    layers = {r.layer.value for r in found.records if r.layer}
    assert {"compute_model", "operational_db", "api_gateway"} <= layers
    assert all(r.stage == "cloud_design" for r in found.records)
    assert FMEA in out["files"]


async def test_a_reask_redoes_only_the_batch_the_defects_name(s: Settings) -> None:
    runner = Runner()
    d = designer(s, runner)
    first = await d.ainvoke({**task(), "files": {}})
    runner.calls.clear()

    fix = "fix:\n- rec-compute_model: missing quota evidence"
    out = await d.ainvoke({**task(fix), "files": first["files"]})

    assert runner.calls == ["compute_model,networking,regions_residency"]
    assert set(out["files"]) == set(first["files"])


async def test_a_batch_with_unreadable_output_is_redone_on_the_reask(s: Settings) -> None:
    runner = Runner(fail={"compute_model"})
    d = designer(s, runner, areas=["compute_model", "operational_db"])
    first = await d.ainvoke({**task(), "files": {}})
    found = collect(first["files"], cloud="gcp", require_diagrams=False)
    [defect] = [x for x in found.defects if "unfinished" in x]
    runner.fail.clear()
    runner.calls.clear()

    out = await d.ainvoke({**task(f"fix:\n- {defect}"), "files": first["files"]})

    assert runner.calls == ["compute_model"]
    redone = collect(out["files"], cloud="gcp", require_diagrams=False)
    assert not [x for x in redone.defects if "unfinished" in x]
    assert {r.id for r in redone.records} == {"rec-compute_model", "rec-operational_db"}


async def test_a_revision_designs_only_the_rerun_areas_and_sees_their_earlier_records(
    s: Settings,
) -> None:
    runner = Runner()
    old = create_file_data(json.dumps(rec("old-gateway", "api_gateway")))
    d = designer(s, runner, areas=["api_gateway"])

    await d.ainvoke({**task(), "files": {"/existing/decisions/old-gateway.json": old}})

    assert runner.calls == ["api_gateway", "artefacts"]
    assert "old-gateway" in runner.users[0]
    assert "old-gateway" in runner.users[1]  # the artefacts cover the full merged record set


async def test_lessons_skip_dead_pages_and_name_readable_products(
    s: Settings, gcp_map: SourceMap
) -> None:
    from langgraph.graph import END, START, StateGraph
    from langgraph.store.memory import InMemoryStore

    from csa.cloud.lessons import dead_pages, product_hints
    from csa.graph.state import DesignState

    store = InMemoryStore()
    targets = outline_targets(gcp_map, outline())
    dead = targets[0].url
    tools = Tools({dead})
    asked: list[str] = []
    real = tools.page.ainvoke

    async def counted(args: dict[str, str]) -> str:
        asked.append(args["url"])
        return await real(args)

    tools.page.ainvoke = counted  # type: ignore[method-assign]
    ctx = SimpleNamespace(tools={"gcp": tools}, settings=s, source_maps={"gcp": gcp_map})

    async def node(state: DesignState) -> dict[str, Any]:
        await pack._pages(ctx, state, "gcp", targets)  # type: ignore[arg-type]
        return {}

    graph = StateGraph(DesignState)
    graph.add_node("n", node)
    graph.add_edge(START, "n")
    graph.add_edge("n", END)
    run = graph.compile(store=store)
    counts = []
    for _ in range(3):
        before = len(asked)
        await run.ainvoke({"org_id": "o", "project_id": "p"})
        counts.append(len(asked) - before)
    assert counts[1] == counts[0] and counts[2] == counts[0] - 1  # skipped after two failures
    assert await dead_pages(store, "o", "gcp") == {dead}
    assert await dead_pages(store, "other-org", "gcp") == set()
    hints = await product_hints(store, "o", "gcp")
    assert "- compute_model: run" in hints
    assert await product_hints(store, "o", "aws") == ""


async def test_an_empty_batch_is_redone_and_an_area_named_in_a_defect_redoes_its_batch(
    s: Settings,
) -> None:
    runner = Runner(empty={"operational_db"})
    d = designer(s, runner, areas=["compute_model", "operational_db"])
    first = await d.ainvoke({**task(), "files": {}})
    found = collect(first["files"], cloud="gcp", require_diagrams=False)
    [defect] = [x for x in found.defects if "unfinished" in x]
    runner.empty.clear()
    runner.calls.clear()
    out = await d.ainvoke({**task(f"fix:\n- {defect}"), "files": first["files"]})
    assert runner.calls == ["operational_db"]
    assert {r.id for r in collect(out["files"], cloud="gcp", require_diagrams=False).records} == {
        "rec-compute_model", "rec-operational_db"}  # fmt: skip

    runner.calls.clear()
    gap = "- operational_db: no decision record and no not_needed record"
    await d.ainvoke({**task(f"fix:\n{gap}"), "files": out["files"]})
    assert runner.calls == ["operational_db"]


async def test_each_batch_is_told_the_evidence_kinds_its_records_must_carry(s: Settings) -> None:
    runner = Runner()
    await designer(s, runner, areas=["compute_model", "availability_slo"]).ainvoke(
        {**task(), "files": {}}
    )
    prompts = "\n".join(runner.users)
    assert "## Evidence each record must carry" in prompts
    assert "- compute_model: docs, launch_stage (+ `price` when it has `catalog_ids`)" in prompts
    assert "- availability_slo: docs, launch_stage, quota, sla\n" in prompts


class FixOnlyRunner(Runner):
    """Answers a re-ask with just the record it was told to fix."""

    async def run(self, role: str, *, schema: type[Any], user: str, **kw: Any) -> Any:
        out = await super().run(role, schema=schema, user=user, **kw)
        if "## Fix these defects" in user and schema is SynthesisOutput:
            return SynthesisOutput(
                records=[r for r in out.records if r["layer"] == "compute_model"]
            )
        return out


async def test_a_reask_that_answers_only_the_fixed_record_keeps_the_rest_of_its_batch(
    s: Settings,
) -> None:
    runner = FixOnlyRunner()
    d = designer(s, runner)
    first = await d.ainvoke({**task(), "files": {}})

    fix = "fix:\n- rec-compute_model: missing quota evidence"
    out = await d.ainvoke({**task(fix), "files": first["files"]})

    assert set(out["files"]) == set(first["files"])


async def test_the_artefacts_call_is_told_which_records_are_drawn_and_sees_what_it_fixes(
    s: Settings,
) -> None:
    runner = Runner()
    d = designer(s, runner, areas=["compute_model", "availability_slo"])
    out = await d.ainvoke({**task(), "files": {}})
    first = runner.users[-1]
    drawn = first.split("## Drawn components", 1)[1].split("\n\n", 1)[0]
    assert "rec-compute_model" in drawn and "rec-availability_slo" not in drawn

    runner.users.clear()
    gap = f"- {FMEA}: add a component failure mode with target `rec-compute_model`"
    await d.ainvoke({**task(f"fix:\n{gap}"), "files": out["files"]})
    assert runner.calls[-1] == "artefacts"
    fix_prompt = runner.users[-1]
    assert f"## Current {FMEA}" in fix_prompt
    assert '"failure_modes"' in fix_prompt.split(f"## Current {FMEA}", 1)[1]


def test_the_artefacts_call_is_given_the_enums_its_lists_must_use(s: Settings) -> None:
    system = designer(s, Runner()).artefacts_system
    for value in ("restricted", "adversarial", "purpose"):
        assert value in system


class RenamingRunner(Runner):
    """Answers a re-ask with the same areas under new record ids."""

    async def run(self, role: str, *, schema: type[Any], user: str, **kw: Any) -> Any:
        out = await super().run(role, schema=schema, user=user, **kw)
        if "## Fix these defects" in user and schema is SynthesisOutput:
            return SynthesisOutput(records=[{**r, "id": f"new-{r['id']}"} for r in out.records])
        return out


async def test_a_redone_batch_keeps_each_areas_record_id_so_artefacts_stay_valid(
    s: Settings,
) -> None:
    runner = RenamingRunner()
    d = designer(s, runner)
    first = await d.ainvoke({**task(), "files": {}})
    out = await d.ainvoke(
        {**task("fix:\n- rec-compute_model: missing quota evidence"), "files": first["files"]}
    )
    ids = {r.id for r in collect(out["files"], cloud="gcp", require_diagrams=False).records}
    assert "rec-compute_model" in ids and not any(i.startswith("new-") for i in ids)


class SplittingRunner(Runner):
    """Answers a re-ask with two records for each area under new ids."""

    async def run(self, role: str, *, schema: type[Any], user: str, **kw: Any) -> Any:
        out = await super().run(role, schema=schema, user=user, **kw)
        if "## Fix these defects" in user and schema is SynthesisOutput:
            return SynthesisOutput(
                records=[{**r, "id": f"{r['id']}-{n}"} for r in out.records for n in (1, 2)]
            )
        return out


async def test_artefacts_are_redone_when_a_record_they_may_cite_disappears(s: Settings) -> None:
    runner = SplittingRunner()
    d = designer(s, runner, areas=["compute_model", "operational_db"])
    first = await d.ainvoke({**task(), "files": {}})
    runner.calls.clear()
    await d.ainvoke(
        {**task("fix:\n- rec-compute_model: missing quota evidence"), "files": first["files"]}
    )
    assert runner.calls[-1] == "artefacts"


class ArtefactFixOnlyRunner(Runner):
    """Answers an artefacts re-ask with just the failure mode it was told to add."""

    async def run(self, role: str, *, schema: type[Any], user: str, **kw: Any) -> Any:
        out = await super().run(role, schema=schema, user=user, **kw)
        if "## Fix these defects" in user and schema is ArtefactsOutput:
            added = {**out.fmea["failure_modes"][0], "id": "FM-new", "target": "a->b"}
            return ArtefactsOutput(fmea={"failure_modes": [added]})
        return out


async def test_an_artefacts_reask_that_answers_only_the_fix_extends_the_files(
    s: Settings,
) -> None:
    d = designer(s, ArtefactFixOnlyRunner())
    first = await d.ainvoke({**task(), "files": {}})
    before = json.loads(file_text(first["files"][FMEA]))

    gap = f"- {FMEA}: add a connection failure mode with target `a->b`"
    out = await d.ainvoke({**task(f"fix:\n{gap}"), "files": first["files"]})

    assert file_text(out["files"][THREATS]) == file_text(first["files"][THREATS])
    after = json.loads(file_text(out["files"][FMEA]))
    targets = [m["target"] for m in after["failure_modes"]]
    assert targets == [*(m["target"] for m in before["failure_modes"]), "a->b"]
    assert after["not_applicable"] == before["not_applicable"]


class RewritesThreatsRunner(ArtefactFixOnlyRunner):
    """Answers an FMEA fix and also rewrites the threats, which the fix did not name."""

    async def run(self, role: str, *, schema: type[Any], user: str, **kw: Any) -> Any:
        out = await super().run(role, schema=schema, user=user, **kw)
        if "## Fix these defects" in user and schema is ArtefactsOutput:
            return out.model_copy(update={"threats": [{"id": "T-partial"}]})
        return out


async def test_an_artefacts_reask_leaves_the_files_its_defects_do_not_name(s: Settings) -> None:
    d = designer(s, RewritesThreatsRunner())
    first = await d.ainvoke({**task(), "files": {}})

    gap = f"- {FMEA}: add a connection failure mode with target `a->b`"
    out = await d.ainvoke({**task(f"fix:\n{gap}"), "files": first["files"]})

    assert file_text(out["files"][THREATS]) == file_text(first["files"][THREATS])
    assert "a->b" in file_text(out["files"][FMEA])


class AddsOneLinkRunner(Runner):
    """Writes two links first; answers a links fix with only the new link."""

    async def run(self, role: str, *, schema: type[Any], user: str, **kw: Any) -> Any:
        out = await super().run(role, schema=schema, user=user, **kw)
        if schema is not ArtefactsOutput:
            return out
        if "## Fix these defects" in user:
            return out.model_copy(update={"links": [link("rec-compute_model", "rec-api_gateway")]})
        return out.model_copy(
            update={"links": [link("rec-compute_model", "rec-operational_db"), link("x", "gone")]}
        )


def link(src: str, dst: str) -> dict[str, str]:
    return {"src": src, "dst": dst, "purpose": "uses"}


async def test_a_links_fix_adds_to_the_stated_links_and_drops_ones_naming_no_record(
    s: Settings,
) -> None:
    d = designer(s, AddsOneLinkRunner())
    first = await d.ainvoke({**task(), "files": {}})

    gap = f"- {LINKS}: drawn component `rec-api_gateway` has no stated connection"
    out = await d.ainvoke({**task(f"fix:\n{gap}"), "files": first["files"]})

    links = [(k["src"], k["dst"]) for k in json.loads(file_text(out["files"][LINKS]))]
    assert links == [
        ("rec-compute_model", "rec-operational_db"),
        ("rec-compute_model", "rec-api_gateway"),
    ]
