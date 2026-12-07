from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from csa import cli
from csa.config import Settings
from csa.context import build_context
from csa.memory.documents import ExtractedInsight, Extraction
from csa.memory.store import NS
from csa.memory.versions import DesignVersion, save_version
from csa.stages.intake import PROFILE_KEY
from tests.deliverables.conftest import MANIFEST
from tests.fakes import FakeAgentRunner
from tests.grounding.conftest import NOW


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> InMemoryStore:
    shared = InMemoryStore()
    monkeypatch.setattr(cli, "make_store", lambda _settings: shared)
    return shared


def test_emit_langgraph_writes_the_graph_and_store_index_from_config(
    s: Settings, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "langgraph.json"
    assert cli.main(["config", "emit-langgraph", "--out", str(out)], s) == 0
    data = json.loads(out.read_text())
    assert data["graphs"] == {"csa": "./src/csa/graph/build.py:make_graph"}
    assert data["store"] == {"index": {"embed": "google_genai:embed-x", "dims": 768}}
    assert data["dependencies"] == ["."]


def test_langgraph_config_without_embeddings_has_no_store_index(s: Settings) -> None:
    plain = s.model_copy(
        update={
            "models": s.models.model_copy(update={"embedding_model": None, "embedding_dims": None})
        }
    )
    assert "store" not in cli.langgraph_config(plain)


def test_shipped_langgraph_json_points_at_the_graph_factory() -> None:
    data = json.loads(Path("langgraph.json").read_text())
    assert data["graphs"] == {"csa": cli.GRAPH_PATH}
    assert set(data["store"]["index"]) == {"embed", "dims"}


def test_parse_sets_reads_yaml_values() -> None:
    assert cli.parse_sets(["budget=500", "regions=[eu, us]", "o={a: 1}"]) == {
        "budget": 500,
        "regions": ["eu", "us"],
        "o": {"a": 1},
    }
    with pytest.raises(ValueError, match="key=value"):
        cli.parse_sets(["no-equals"])


@pytest.mark.parametrize("cloud", ["gcp", "aws", "azure"])
@pytest.mark.parametrize(("bad", "code"), [(False, 0), (True, 1)])
def test_sources_check_reports_broken_links(
    s: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cloud: str,
    bad: bool,
    code: int,
) -> None:
    checked: list[str] = []

    async def fake_check(urls: Any, client: Any) -> dict[str, str]:
        found = list(urls)
        checked.extend(found)
        return {u: ("404" if bad and i == 0 else "ok") for i, u in enumerate(found)}

    monkeypatch.setattr(cli, "check_links", fake_check)
    assert cli.main(["sources", "check", "--cloud", cloud], s) == code
    assert checked and all(u.startswith("https://") for u in checked)
    printed = capsys.readouterr().out
    assert ("BROKEN 404" in printed) is bad


def test_profile_set_stores_the_org_profile(
    s: Settings, store: InMemoryStore, tmp_path: Path
) -> None:
    path = tmp_path / "profile.yaml"
    path.write_text("budget_monthly_usd: 1500\napproved_regions: [europe-west1]\n")
    assert cli.main(["profile", "set", "--org", str(path)], s) == 0
    item = asyncio.run(store.aget(NS.profile("default"), PROFILE_KEY))
    assert item is not None and item.value["budget_monthly_usd"] == 1500


def test_versions_lists_a_projects_versions(
    s: Settings, store: InMemoryStore, capsys: pytest.CaptureFixture[str]
) -> None:
    version = DesignVersion(
        version=1, created_at=NOW, trigger="t", change_summary="Initial design.",
        changed_record_ids=[], package_path="out/p1/v1", status="draft", manifest=MANIFEST,
    )  # fmt: skip
    asyncio.run(save_version(store, "default", "p1", version, "t1:1"))
    assert cli.main(["versions", "--project", "p1"], s) == 0
    printed = capsys.readouterr().out
    assert "v1 draft" in printed and "Initial design." in printed


def test_fork_command_forks_from_the_checkpointer(
    s: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    async def saver(_settings: Settings) -> InMemorySaver:
        return InMemorySaver()

    async def fake_fork(graph: Any, thread: str, checkpoint: str, sets: Any) -> str:
        seen.update(thread=thread, checkpoint=checkpoint, sets=sets, graph=graph)
        return "t1-fork-x"

    monkeypatch.setattr(cli, "make_checkpointer", saver)
    monkeypatch.setattr(cli, "fork", fake_fork)
    argv = ["fork", "--thread", "t1", "--checkpoint", "c1", "--set", "status=draft"]
    assert cli.main(argv, s) == 0
    assert capsys.readouterr().out.strip() == "t1-fork-x"
    assert seen["sets"] == {"status": "draft"} and seen["checkpoint"] == "c1"
    assert "intake" in seen["graph"].get_graph().nodes


def test_import_indexes_documents_and_prints_insights(
    s: Settings,
    store: InMemoryStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    quote = "The CISO objects to keys outside Secret Manager."
    found = ExtractedInsight(
        kind="stakeholder_concern", text="Keys must stay in Secret Manager", quote=quote,
        location="Risks", raised_by="CISO",
    )  # fmt: skip
    runner = FakeAgentRunner({"document_extractor": [Extraction(insights=[found])]})
    real = build_context
    monkeypatch.setattr(
        cli,
        "build_context",
        lambda settings, **kw: real(settings, runner=runner, **kw),
    )
    sop = tmp_path / "sop.md"
    sop.write_text(f"# SOP\n{quote}\n")
    bad = tmp_path / "tool.exe"
    bad.write_bytes(b"MZ")

    code = cli.main(["import", "--project", "p1", "--scope", "org", str(sop), str(bad)], s)

    out = capsys.readouterr().out
    assert code == 1
    assert "sop.md: 1 insight(s)" in out and "[stakeholder_concern] (CISO)" in out
    assert "REJECTED tool.exe" in out
    [chunk] = asyncio.run(store.asearch(NS.org_docs("default"), limit=10))
    assert chunk.value["source"] == "sop.md"


def test_purge_removes_a_document_or_the_expired_ones(
    s: Settings, store: InMemoryStore, capsys: pytest.CaptureFixture[str]
) -> None:
    ns = NS.project_docs("default", "p1")
    old = {"doc_id": "d1", "source": "a.md", "text": "a", "retain_until": NOW.timestamp() - 1}
    new = {"doc_id": "d2", "source": "b.md", "text": "b", "retain_until": NOW.timestamp() * 2}
    asyncio.run(store.aput(ns, "d1:0", old))
    asyncio.run(store.aput(ns, "d2:0", new))
    asyncio.run(store.aput(ns, "d2:1", new))

    assert cli.main(["purge", "--expired"], s) == 0
    assert capsys.readouterr().out.strip() == "purged 1 chunk(s)"
    assert cli.main(["purge", "--doc", "d2"], s) == 0
    assert capsys.readouterr().out.strip() == "purged 2 chunk(s)"
    assert asyncio.run(store.asearch(ns, limit=10)) == []


def test_purge_needs_expired_or_a_document() -> None:
    with pytest.raises(SystemExit):
        cli.main(["purge"])


def test_resume_helper_restarts_from_failed_stage() -> None:
    from langgraph.graph import END, START, StateGraph
    from typing_extensions import TypedDict

    class S(TypedDict, total=False):
        failed_stage: str | None
        error: str | None
        ran: list[str]

    attempts_count = {"n": 0}

    async def stage_a(state: S) -> dict[str, Any]:
        attempts_count["n"] += 1
        if attempts_count["n"] == 1:
            return {"error": "stage_a: timeout", "failed_stage": "stage_a"}
        return {"ran": [*state.get("ran", []), "stage_a"], "error": None, "failed_stage": None}

    async def stage_b(state: S) -> dict[str, Any]:
        return {"ran": [*state.get("ran", []), "stage_b"]}

    builder = StateGraph(S)
    builder.add_node("stage_a", stage_a)
    builder.add_node("stage_b", stage_b)
    builder.add_edge(START, "stage_a")
    builder.add_conditional_edges(
        "stage_a",
        lambda st: END if st.get("error") else "stage_b",
        {"stage_b": "stage_b", END: END},
    )
    builder.add_edge("stage_b", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    first = asyncio.run(graph.ainvoke({}, {"configurable": {"thread_id": "t-res"}}))
    assert first["failed_stage"] == "stage_a"

    resumed = asyncio.run(cli.resume(graph, "t-res"))
    assert resumed["ran"] == ["stage_a", "stage_b"]
    assert resumed["failed_stage"] is None
