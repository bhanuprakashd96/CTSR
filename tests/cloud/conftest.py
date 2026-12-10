from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any

import httpx
import pytest
from langgraph.store.base import BaseStore

from csa.config import Settings
from csa.context import RunContext, build_context
from csa.grounding.gcp_backend import GcpBackend
from csa.grounding.source_map import SourceMap
from csa.grounding.tools import GroundingTools
from csa.memory.store import NS
from csa.prompts import PromptRegistry
from csa.schemas.decision import DecisionRecord
from csa.skills.registry import SkillRegistry
from tests.conftest import REPO_ROOT
from tests.grounding.conftest import VENDORS

NOW = datetime(2026, 12, 4, tzinfo=UTC)
DOC = "https://cloud.google.com/sql/docs"
ORG, PROJECT = "default", "p1"


def ev(kind: str = "docs", url: str = "UNVERIFIED", **kw: Any) -> dict[str, Any]:
    return {
        "claim": kw.pop("claim", f"{kind} fact"),
        "source_url": url,
        "retrieved_at": NOW.isoformat(),
        "kind": kind,
        **kw,
    }


def community_ev(kind: str, **kw: Any) -> dict[str, Any]:
    return ev(
        kind,
        "https://medium.com/p/x",
        tier="community",
        author="a",
        published_at=date(2026, 11, 1).isoformat(),
        **kw,
    )


def rec(rid: str, layer: str, **kw: Any) -> dict[str, Any]:
    return {
        "id": rid,
        "stage": "cloud_design",
        "layer": layer,
        "question": f"which {layer}?",
        "chosen": kw.pop("chosen", "Cloud SQL for PostgreSQL"),
        "provider": "gcp",
        "why": "fits",
        "alternatives": [
            {"name": "AlloyDB", "why_rejected": "costs more than the budget allows"},
            {"name": "Spanner", "why_rejected": "global scale is not a requirement here"},
        ],
        "flips_when": "write volume x10",
        "how": "regional instance",
        "who": "platform team",
        "evidence": kw.pop("evidence", [ev("docs"), ev("launch_stage")]),
        "requirement_ids": ["R-1"],
        **kw,
    }


def record(rid: str, layer: str, **kw: Any) -> DecisionRecord:
    return DecisionRecord.model_validate(rec(rid, layer, **kw))


def view(vid: str, record_ids: list[str], kind: str = "overview") -> dict[str, Any]:
    nodes = [{"id": f"n-{r}", "label": r, "record_ids": [r]} for r in record_ids]
    return {"id": vid, "title": vid, "kind": kind, "nodes": nodes, "edges": []}


def failure_mode(fid: str, target: str) -> dict[str, Any]:
    return {
        "id": fid,
        "requirement_ids": ["R-1"],
        "target": target,
        "target_kind": "component",
        "category": "dependency_outage",
        "trigger": "zone down",
        "likelihood": "low",
        "blast_radius": "reads",
        "detection": "uptime check",
        "mitigation": "HA",
        "recovery": "failover",
        "test": "game day",
        "evidence": [],
    }


def artefacts(tag: str, record_ids: list[str]) -> dict[str, str]:
    """A complete, valid artefact set; `tag` makes ids distinguishable between runs."""
    return {
        f"/diagrams/{tag}-overview.json": json.dumps(view(f"{tag}-overview", record_ids)),
        "/fmea.json": json.dumps(
            {"failure_modes": [failure_mode(f"{tag}-F1", record_ids[0])], "not_applicable": []}
        ),
        "/threats.json": json.dumps(
            [
                {
                    "id": f"{tag}-T1",
                    "target": record_ids[0],
                    "stride": "S",
                    "description": "spoof",
                    "mitigation": "IAM",
                    "record_ids": record_ids[:1],
                }
            ]
        ),
        "/data_classes.json": json.dumps(
            [{"name": f"{tag}-faq", "classification": "internal", "stores": ["db"], "flows": []}]
        ),
        "/edge_cases.json": json.dumps(
            [
                {
                    "id": f"{tag}-E1",
                    "scenario": "empty question",
                    "input_class": "empty",
                    "expected_behaviour": "ask again",
                    "record_ids": record_ids[:1],
                    "test": "unit",
                }
            ]
        ),
        "/resilience_tests.json": json.dumps(
            [
                {
                    "id": f"{tag}-RT1",
                    "kind": "chaos",
                    "target": record_ids[0],
                    "hypothesis": "h",
                    "method": "kill",
                    "success_criteria": "ok",
                    "failure_mode_ids": [f"{tag}-F1"],
                }
            ]
        ),
    }


def design_files(records: list[dict[str, Any]], tag: str = "run") -> dict[str, str]:
    files = {f"/decisions/{r['id']}.json": json.dumps(r) for r in records}
    return files | artefacts(tag, [r["id"] for r in records])


async def ledger(store: BaseStore, *urls: str) -> None:
    for url in urls:
        key = hashlib.sha256(url.encode()).hexdigest()
        await store.aput(NS.evidence(ORG, PROJECT), key, {"url": url})


@pytest.fixture
def gcp_map() -> SourceMap:
    return SourceMap.load(REPO_ROOT / "config" / "sources" / "gcp.yaml")


@pytest.fixture
def make_ctx(
    s: Settings, gcp_map: SourceMap, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., RunContext]:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.chdir(REPO_ROOT)

    def make(**fields: Any) -> RunContext:
        client = httpx.AsyncClient()
        tools = GroundingTools(
            s,
            cloud="gcp",
            backend=GcpBackend("test-key", client),
            source_maps={"gcp": gcp_map},
            vendors=VENDORS,
            client=client,
        )
        base: dict[str, Any] = {
            "tools": {"gcp": tools},
            "prompts": PromptRegistry(),
            "skills": SkillRegistry(s),
            "source_maps": {"gcp": gcp_map},
            "library_for": lambda store, profile, org: [],
        }
        return build_context(s, **{**base, **fields})

    return make
