"""The design agent's virtual files: reading them into a design, and seeding a design back in."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel, TypeAdapter, ValidationError

from csa.schemas.decision import DecisionRecord
from csa.schemas.design import CloudDesign
from csa.schemas.diagram import DiagramView
from csa.schemas.failure import (
    DataClass,
    EdgeCase,
    FailureMode,
    NotApplicable,
    ResilienceTest,
    Threat,
)

DECISIONS = "/decisions/"
DIAGRAMS = "/diagrams/"
FMEA = "/fmea.json"
THREATS = "/threats.json"
DATA_CLASSES = "/data_classes.json"
EDGE_CASES = "/edge_cases.json"
RESILIENCE_TESTS = "/resilience_tests.json"
EXISTING = "/existing"
MAX_ERRORS_SHOWN = 3

M = TypeVar("M", bound=BaseModel)


@dataclass(frozen=True)
class CollectResult:
    records: list[DecisionRecord] = field(default_factory=list)
    views: list[DiagramView] = field(default_factory=list)
    failure_modes: list[FailureMode] = field(default_factory=list)
    not_applicable: list[NotApplicable] = field(default_factory=list)
    threats: list[Threat] = field(default_factory=list)
    data_classes: list[DataClass] = field(default_factory=list)
    edge_cases: list[EdgeCase] = field(default_factory=list)
    resilience_tests: list[ResilienceTest] = field(default_factory=list)
    defects: list[str] = field(default_factory=list)


def file_text(value: Any) -> str:
    """A virtual file's text: a plain string or a Deep Agents `FileData` dict."""
    if isinstance(value, dict):
        content = value.get("content", "")
        return "\n".join(content) if isinstance(content, list) else str(content)
    return str(value)


def _why(error: Exception) -> str:
    if isinstance(error, ValidationError):
        shown = error.errors()[:MAX_ERRORS_SHOWN]
        return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'record'}: {e['msg']}" for e in shown)
    return str(error)


class _Reader:
    def __init__(self, files: Mapping[str, Any]) -> None:
        self.files = files
        self.defects: list[str] = []

    def parse(self, path: str, adapter: TypeAdapter[Any], what: str) -> Any:
        try:
            return adapter.validate_python(json.loads(file_text(self.files[path])))
        except (ValueError, ValidationError) as e:
            self.defects.append(f"{path}: invalid {what}: {_why(e)}")
            return None

    def many(self, prefix: str, model: type[M], what: str) -> list[M]:
        adapter = TypeAdapter(model)
        paths = sorted(p for p in self.files if p.startswith(prefix) and p.endswith(".json"))
        parsed = [self.parse(p, adapter, what) for p in paths]
        return [p for p in parsed if p is not None]

    def listed(self, path: str, model: type[M], what: str) -> list[M]:
        if path not in self.files:
            self.defects.append(f"{path}: missing; regenerate it over the full record set")
            return []
        return self.parse(path, TypeAdapter(list[model]), what) or []  # type: ignore[valid-type]


class _Fmea(BaseModel):
    failure_modes: list[FailureMode]
    not_applicable: list[NotApplicable] = []


def collect(files: Mapping[str, Any]) -> CollectResult:
    """Decision records, views and artefacts the agent wrote; every file that is missing or does
    not validate (including a record with fewer than two alternatives) is reported in `defects`.
    Seeded `/existing/` files are not read."""
    read = _Reader(files)
    records = read.many(DECISIONS, DecisionRecord, "decision record")
    views = read.many(DIAGRAMS, DiagramView, "diagram view")
    if not views:
        read.defects.append(f"{DIAGRAMS}: no diagram views; write an overview and detail views")
    fmea = None
    if FMEA in files:
        fmea = read.parse(FMEA, TypeAdapter(_Fmea), "FMEA")
    else:
        read.defects.append(f"{FMEA}: missing; regenerate it over the full record set")
    return CollectResult(
        records=records,
        views=views,
        failure_modes=fmea.failure_modes if fmea else [],
        not_applicable=fmea.not_applicable if fmea else [],
        threats=read.listed(THREATS, Threat, "threat model"),
        data_classes=read.listed(DATA_CLASSES, DataClass, "data classification"),
        edge_cases=read.listed(EDGE_CASES, EdgeCase, "edge cases"),
        resilience_tests=read.listed(RESILIENCE_TESTS, ResilienceTest, "resilience tests"),
        defects=read.defects,
    )


def _dump(items: list[Any]) -> str:
    return json.dumps([i.model_dump(mode="json") for i in items])


def seed_files(design: CloudDesign) -> dict[str, str]:
    """The design's records, views and artefacts as virtual files under `/existing/`, so a
    re-run agent sees the full set without them counting as re-emitted."""
    files = {f"{EXISTING}{DECISIONS}{r.id}.json": r.model_dump_json() for r in design.records}
    files |= {f"{EXISTING}{DIAGRAMS}{v.id}.json": v.model_dump_json() for v in design.views}
    fmea = {
        "failure_modes": [f.model_dump(mode="json") for f in design.failure_modes],
        "not_applicable": [n.model_dump(mode="json") for n in design.not_applicable],
    }
    files[f"{EXISTING}{FMEA}"] = json.dumps(fmea)
    files[f"{EXISTING}{THREATS}"] = _dump(design.threats)
    files[f"{EXISTING}{DATA_CLASSES}"] = _dump(design.data_classes)
    files[f"{EXISTING}{EDGE_CASES}"] = _dump(design.edge_cases)
    files[f"{EXISTING}{RESILIENCE_TESTS}"] = _dump(design.resilience_tests)
    return files
