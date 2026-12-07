"""Design versions: one numbered, immutable entry per completed run, plus the idempotency
marker that makes saving a run safe to replay."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from langgraph.store.base import BaseStore

from csa.memory.store import NS
from csa.schemas.base import Frozen
from csa.schemas.decision import DecisionRecord
from csa.schemas.manifest import RunManifest
from csa.standards.conformance import ControlAssessment

PAGE = 200
DECISIONS_FILE = "decisions.json"


class DesignVersion(Frozen):
    version: int
    created_at: datetime
    trigger: str
    change_summary: str
    changed_record_ids: list[str]
    package_path: str
    status: Literal["draft", "final", "incomplete"]
    manifest: RunManifest
    conformance: list[ControlAssessment] = []


def record_diff(old: Sequence[DecisionRecord], new: Sequence[DecisionRecord]) -> list[str]:
    """Ids of records that were added, removed or changed between two designs (sorted)."""
    before = {r.id: r for r in old}
    after = {r.id: r for r in new}
    changed = {i for i in before.keys() & after.keys() if before[i] != after[i]}
    return sorted(before.keys() ^ after.keys() | changed)


def read_decisions(package_path: str | Path) -> list[DecisionRecord]:
    """The records a package's `decisions.json` holds; none when the package has no such file."""
    file = Path(package_path) / DECISIONS_FILE
    if not file.is_file():
        return []
    return [DecisionRecord.model_validate(r) for r in json.loads(file.read_text("utf-8"))]


async def _all(store: BaseStore, ns: tuple[str, ...]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    while True:
        page = await store.asearch(ns, limit=PAGE, offset=len(values))
        values += [item.value for item in page]
        if len(page) < PAGE:
            return values


async def list_versions(store: BaseStore, org_id: str, project_id: str) -> list[DesignVersion]:
    """Every saved version of the project, oldest first."""
    found = [
        DesignVersion.model_validate(v) for v in await _all(store, NS.versions(org_id, project_id))
    ]
    return sorted(found, key=lambda v: v.version)


async def version_for_run(
    store: BaseStore, org_id: str, project_id: str, run_key: str
) -> DesignVersion | None:
    """The version a run already saved, if any."""
    item = await store.aget(NS.version_idem(org_id, project_id), run_key)
    return DesignVersion.model_validate(item.value) if item else None


async def next_version_number(store: BaseStore, org_id: str, project_id: str) -> int:
    versions = await list_versions(store, org_id, project_id)
    return versions[-1].version + 1 if versions else 1


async def save_version(
    store: BaseStore, org_id: str, project_id: str, v: DesignVersion, run_key: str
) -> DesignVersion:
    """Save `v` once per `run_key` (`"{thread_id}:{run_seq}"`). A replay returns the version
    already saved. The idempotency marker is the commit point and carries the whole version, so a
    crash between the two writes is repaired by the replay."""
    saved = await version_for_run(store, org_id, project_id, run_key)
    if saved is None or (saved.status == "incomplete" and v.status != "incomplete"):
        saved = v
        await store.aput(
            NS.version_idem(org_id, project_id), run_key, saved.model_dump(mode="json"), index=False
        )
    await store.aput(
        NS.versions(org_id, project_id),
        f"v{saved.version}",
        saved.model_dump(mode="json"),
        index=False,
    )
    return saved
