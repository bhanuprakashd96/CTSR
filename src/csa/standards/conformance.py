"""Control assessments and the link from a standards change to the designs it affects."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from langgraph.store.base import BaseStore

from csa.memory.store import NS
from csa.schemas.base import Frozen

PAGE = 200
AssessmentStatus = Literal["met", "partial", "gap", "not_applicable"]


class ControlAssessment(Frozen):
    pack_id: str
    control_id: str
    status: AssessmentStatus
    linked_ids: list[str] = []
    mitigation: str | None = None
    accepted_risk_owner: str | None = None
    reason: str | None = None


def _filled(text: str | None) -> bool:
    return bool(text and text.strip())


def validate_assessment(a: ControlAssessment) -> list[str]:
    """What is missing for the assessment to count: `met` links the records, components or tests
    that satisfy it; `partial` and `gap` carry a mitigation or an accepted risk with an owner;
    `not_applicable` carries a reason."""
    where = f"{a.pack_id}/{a.control_id}"
    if a.status == "met" and not a.linked_ids:
        return [f"{where}: met needs the ids of the records, components or tests that satisfy it"]
    if a.status in ("partial", "gap") and not (
        _filled(a.mitigation) or _filled(a.accepted_risk_owner)
    ):
        return [f"{where}: {a.status} needs a mitigation or an accepted risk with an owner"]
    if a.status == "not_applicable" and not _filled(a.reason):
        return [f"{where}: not_applicable needs a reason"]
    return []


async def _all(store: BaseStore, ns: tuple[str, ...]) -> list[tuple[str, dict[str, Any]]]:
    out, offset = [], 0
    while page := await store.asearch(ns, limit=PAGE, offset=offset):
        out += [(i.key, i.value) for i in page]
        offset += PAGE
    return out


async def _all_namespaces(store: BaseStore, prefix: tuple[str, ...]) -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = []
    while page := await store.alist_namespaces(prefix=prefix, limit=PAGE, offset=len(out)):
        out += page
    return out


async def impacted_by_standards(store: BaseStore, org_id: str) -> list[tuple[str, list[str]]]:
    """`(project_id, control_ids)` for each project whose latest design version cited a control
    that a standards refresh changed after that version was created. A version's item carries
    its `conformance` assessments and `created_at`."""
    changes: dict[str, list[tuple[datetime, set[str]]]] = {}
    for pack_id, value in await _all(store, NS.standards_changes(org_id)):
        changes[pack_id] = [
            (datetime.fromisoformat(str(c["at"])), set(c["control_ids"])) for c in value["changes"]
        ]
    if not changes:
        return []
    impacted: list[tuple[str, list[str]]] = []
    for ns in await _all_namespaces(store, (org_id, "versions")):
        latest = max(await _all(store, ns), key=lambda kv: int(kv[1]["version"]), default=None)
        if latest is None:
            continue
        created = datetime.fromisoformat(str(latest[1]["created_at"]))
        cited = {(a["pack_id"], a["control_id"]) for a in latest[1].get("conformance", [])}
        hit = sorted(
            {
                cid
                for pack_id, entries in changes.items()
                for at, ids in entries
                if at > created
                for cid in ids
                if (pack_id, cid) in cited
            }
        )
        if hit:
            impacted.append((ns[-1], hit))
    return sorted(impacted)
