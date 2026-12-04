from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore

from csa.memory.store import NS
from csa.standards.conformance import ControlAssessment, impacted_by_standards, validate_assessment
from csa.standards.library import record_standards_changes

ORG = "acme"
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def assess(status: str, **kw: Any) -> ControlAssessment:
    return ControlAssessment(pack_id="p", control_id="c", status=status, **kw)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("a", "ok"),
    [
        (assess("met", linked_ids=["D-1"]), True),
        (assess("met"), False),
        (assess("partial", mitigation="add WAF rule"), True),
        (assess("gap", accepted_risk_owner="ciso"), True),
        (assess("gap"), False),
        (assess("partial", mitigation="  "), False),
        (assess("not_applicable", reason="no PII stored"), True),
        (assess("not_applicable"), False),
    ],
)
def test_validate_assessment(a: ControlAssessment, ok: bool) -> None:
    assert (validate_assessment(a) == []) is ok


async def put_version(
    store: InMemoryStore, project: str, n: int, cites: list[tuple[str, str]], at: datetime
) -> None:
    await store.aput(
        NS.versions(ORG, project),
        f"v{n}",
        {
            "version": n,
            "created_at": at.isoformat(),
            "conformance": [
                assess("met", linked_ids=["D-1"])
                .model_copy(update={"pack_id": p, "control_id": c})
                .model_dump(mode="json")
                for p, c in cites
            ],
        },
    )


async def test_impacted_designs_cite_a_changed_control_and_predate_the_change(
    store: InMemoryStore,
) -> None:
    await put_version(store, "old", 1, [("owasp", "A01"), ("owasp", "A02")], T0)
    await put_version(store, "fresh", 1, [("owasp", "A01")], T0 + timedelta(days=10))
    await put_version(store, "other", 1, [("owasp", "A09")], T0)
    await put_version(store, "multi", 1, [("owasp", "A01")], T0)
    await put_version(store, "multi", 2, [("owasp", "A02")], T0 + timedelta(days=1))
    await record_standards_changes(store, ORG, "owasp", ["A01", "A02"], at=T0 + timedelta(days=2))
    got = await impacted_by_standards(store, ORG)
    assert got == [("multi", ["A02"]), ("old", ["A01", "A02"])]


async def test_changes_accumulate_per_pack(store: InMemoryStore) -> None:
    await put_version(store, "p1", 1, [("owasp", "A01"), ("owasp", "A02")], T0)
    await record_standards_changes(store, ORG, "owasp", ["A01"], at=T0 + timedelta(days=1))
    await record_standards_changes(store, ORG, "owasp", ["A02"], at=T0 + timedelta(days=2))
    assert await impacted_by_standards(store, ORG) == [("p1", ["A01", "A02"])]


async def test_a_change_to_another_pack_with_the_same_control_id_does_not_match(
    store: InMemoryStore,
) -> None:
    await put_version(store, "p1", 1, [("nist", "A01")], T0)
    await record_standards_changes(store, ORG, "owasp", ["A01"], at=T0 + timedelta(days=1))
    assert await impacted_by_standards(store, ORG) == []


async def test_no_changes_means_nothing_impacted(store: InMemoryStore) -> None:
    await put_version(store, "p1", 1, [("owasp", "A01")], T0)
    assert await impacted_by_standards(store, ORG) == []


async def test_impacted_pages_past_the_default_namespace_limit(store: InMemoryStore) -> None:
    for i in range(205):
        await put_version(store, f"proj-{i:03d}", 1, [("owasp", "A01")], T0)
    await record_standards_changes(store, ORG, "owasp", ["A01"], at=T0 + timedelta(days=1))
    got = await impacted_by_standards(store, ORG)
    assert len(got) == 205
