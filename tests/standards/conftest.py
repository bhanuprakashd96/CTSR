from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from langgraph.store.memory import InMemoryStore

from csa.config import Settings
from csa.schemas.decision import Alternative, DecisionRecord
from csa.standards.model import Control, SourceDoc, StandardsPack
from tests.fakes import FakeEmbeddings

NOW = datetime(2026, 12, 4, tzinfo=UTC)
SRC = "https://standards.example.org/doc"


def control(cid: str, severity: str = "should", **kw: Any) -> Control:
    return Control.model_validate(
        {
            "id": cid,
            "title": kw.pop("title", f"Title {cid}"),
            "summary": kw.pop("summary", f"Summary of {cid}"),
            "applies_to": kw.pop("applies_to", []),
            "source_url": kw.pop("source_url", SRC),
            "severity": severity,
            **kw,
        }
    )


def pack(pid: str, controls: list[Control], scope: str = "global", **kw: Any) -> StandardsPack:
    return StandardsPack.model_validate(
        {
            "id": pid,
            "name": kw.pop("name", f"Pack {pid}"),
            "version": "1.0",
            "pack_build": "test",
            "scope": scope,
            "owner_role": kw.pop("owner_role", "ciso"),
            "stages": kw.pop("stages", []),
            "controls": [c.model_dump(mode="json") for c in controls],
            "sources": kw.pop("sources", []),
            **kw,
        }
    )


def source_doc(url: str = SRC, sha: str = "a" * 64) -> SourceDoc:
    return SourceDoc(
        url=url, retrieved_at=NOW, sha256=sha, path=f"raw/{sha[:4]}.html", media_type="text/html"
    )


def record(**kw: Any) -> DecisionRecord:
    base: dict[str, Any] = {
        "id": "D-1",
        "stage": "cloud_design",
        "layer": "compute_model",
        "question": "Where does it run?",
        "chosen": "Cloud Run in europe-west1",
        "provider": "gcp",
        "launch_stage": "ga",
        "why": "serverless fits",
        "alternatives": [
            Alternative(name="GKE", why_rejected="too heavy for REQ-1"),
            Alternative(name="GCE", why_rejected="no autoscaling for REQ-1"),
        ],
        "flips_when": "sustained load",
        "how": "one service per component",
        "who": "platform",
        "evidence": [],
        "requirement_ids": ["REQ-001"],
    }
    return DecisionRecord.model_validate({**base, **kw})


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore(index={"dims": 64, "embed": FakeEmbeddings(64)})


@pytest.fixture
def std_dirs(tmp_path: Path) -> tuple[Path, Path]:
    packs, ent = tmp_path / "standards", tmp_path / "standards" / "enterprise"
    ent.mkdir(parents=True)
    return packs, ent


def write_pack(directory: Path, p: StandardsPack) -> None:
    (directory / f"{p.id}.yaml").write_text(yaml.safe_dump(p.model_dump(mode="json")))


@pytest.fixture
def cfg(s: Settings, std_dirs: tuple[Path, Path]) -> Settings:
    packs, ent = std_dirs
    standards = s.standards.model_copy(
        update={"packs_dir": str(packs), "enterprise_packs_dir": str(ent)}
    )
    return s.model_copy(update={"standards": standards})
