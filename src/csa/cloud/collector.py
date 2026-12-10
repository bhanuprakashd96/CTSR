"""The design agent's virtual files: reading them into a design, and seeding a design back in."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel, TypeAdapter, ValidationError

from csa.schemas.decision import DecisionRecord
from csa.schemas.design import CloudDesign
from csa.schemas.diagram import DiagramView
from csa.schemas.failure import (
    DataClass,
    EdgeCase,
    FailureCategory,
    FailureMode,
    NotApplicable,
    ResilienceTest,
    Threat,
)
from csa.schemas.implementation import (
    ApiEndpoint,
    ComponentLink,
    DataStoreSpec,
    EventContract,
    IamBinding,
    SloTarget,
    StateTransition,
    VerificationCase,
)

DECISIONS = "/decisions/"
DIAGRAMS = "/diagrams/"
FMEA = "/fmea.json"
THREATS = "/threats.json"
DATA_CLASSES = "/data_classes.json"
EDGE_CASES = "/edge_cases.json"
RESILIENCE_TESTS = "/resilience_tests.json"
APIS = "/contracts/apis.json"
EVENTS = "/contracts/events.json"
STATE_MACHINE = "/contracts/state_machine.json"
DATA_MODELS = "/contracts/data_models.json"
IAM_MATRIX = "/contracts/iam_matrix.json"
LINKS = "/contracts/links.json"
SLOS = "/operations/slos.json"
TEST_PLAN = "/quality/test_plan.json"
EXISTING = "/existing"
MAX_ERRORS_SHOWN = 3

_STRIDE_MAP = {
    "s": "S",
    "spoofing": "S",
    "t": "T",
    "tampering": "T",
    "r": "R",
    "repudiation": "R",
    "i": "I",
    "information disclosure": "I",
    "information_disclosure": "I",
    "info disclosure": "I",
    "d": "D",
    "denial of service": "D",
    "denial_of_service": "D",
    "dos": "D",
    "e": "E",
    "elevation of privilege": "E",
    "elevation_of_privilege": "E",
    "eop": "E",
}
_SEVERITY_MAP = {
    "page": "page",
    "critical": "page",
    "high": "page",
    "p0": "page",
    "p1": "page",
    "sev1": "page",
    "ticket": "ticket",
    "medium": "ticket",
    "moderate": "ticket",
    "p2": "ticket",
    "warn": "warn",
    "warning": "warn",
    "low": "warn",
    "info": "warn",
    "p3": "warn",
}
_VIEW_KIND_MAP = {
    "context": "context",
    "c4_context": "context",
    "system_context": "context",
    "overview": "overview",
    "c4_overview": "overview",
    "container": "overview",
    "containers": "overview",
    "component": "overview",
    "deployment": "deployment",
    "network": "deployment",
    "resilience": "deployment",
    "reliability": "deployment",
    "dr": "deployment",
    "delivery": "deployment",
    "security": "security",
    "identity": "security",
    "auth": "security",
    "sequence": "sequence",
    "request": "sequence",
    "flow": "flow",
    "data_flow": "flow",
    "dataflow": "flow",
    "cicd": "flow",
    "operations": "flow",
    "observability": "flow",
    "quality": "flow",
    "output": "flow",
    "program": "program",
}
_C4_LEVEL_MAP = {
    "l1": "L1",
    "1": "L1",
    "level1": "L1",
    "level_1": "L1",
    "context": "L1",
    "l2": "L2",
    "2": "L2",
    "level2": "L2",
    "level_2": "L2",
    "container": "L2",
    "overview": "L2",
    "l3": "L3",
    "3": "L3",
    "level3": "L3",
    "level_3": "L3",
    "component": "L3",
}
_RESILIENCE_KIND_MAP = {
    "unit": "unit",
    "integration": "unit",
    "load": "load",
    "stress": "load",
    "performance": "load",
    "soak": "load",
    "chaos": "chaos",
    "fault_injection": "chaos",
    "fault": "chaos",
    "e2e": "chaos",
    "game_day": "game_day",
    "gameday": "game_day",
    "failover": "failover",
    "restore": "restore",
    "dr": "restore",
    "recovery": "restore",
    "backup_restore": "restore",
}
_TEST_KIND_MAP = {
    "unit": "unit",
    "integration": "integration",
    "regression": "integration",
    "e2e": "e2e",
    "end_to_end": "e2e",
    "load": "load",
    "performance": "load",
    "stress": "load",
    "chaos": "load",
    "soak": "load",
    "security": "security",
    "compliance": "security",
    "audit": "security",
    "dr": "dr",
    "failover": "dr",
    "restore": "dr",
    "game_day": "dr",
    "ai_eval": "ai_eval",
    "eval": "ai_eval",
    "acceptance": "acceptance",
}
_VALID_EVIDENCE_TIERS = ("official", "vendor", "community")
_VALID_VERIFICATIONS = ("verified", "community_unverified", "conflicts_official")
_VERIFIED_SPELLINGS = frozenset({"verified", "true", "yes", "confirmed", "official"})
_DATA_CLASS_KEYS = frozenset({"name", "classification", "stores", "flows"})


def _norm_verification(value: Any, tier: str) -> Any:
    """A supported spelling of the stated verification, never a more confident one: a status
    that is not recognised is left as written so validation reports it for correction."""
    ver = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if ver in _VALID_VERIFICATIONS:
        return ver
    if "conflict" in ver:
        return "conflicts_official"
    if ver in _VERIFIED_SPELLINGS:
        return "community_unverified" if tier == "community" else "verified"
    return value


def _norm_evidence(items: Any) -> Any:
    if not isinstance(items, list):
        return items
    out: list[Any] = []
    for ev in items:
        if not isinstance(ev, dict):
            out.append(ev)
            continue
        item = dict(ev)
        if "status" in item:
            item.setdefault("verification", item.pop("status"))
        tier = str(item.get("tier") or "official").strip().lower()
        if tier not in _VALID_EVIDENCE_TIERS:
            tier = (
                "vendor"
                if "vendor" in tier
                else ("community" if "community" in tier else "official")
            )
        item["tier"] = tier
        if "verification" in item:
            item["verification"] = _norm_verification(item["verification"], tier)
        elif tier == "community":
            item["verification"] = "community_unverified"
        out.append(item)
    return out


def _norm_record(raw: Any, cloud: str | None = None) -> Any:
    if not isinstance(raw, dict):
        return raw
    d = dict(raw)
    if "layer" not in d and "coverage_area" in d:
        d["layer"] = d.pop("coverage_area")
    else:
        d.pop("coverage_area", None)
    d.setdefault("stage", "cloud_design")
    if d.get("not_needed") is None and "not_needed" in d:
        d["not_needed"] = False
    if not d.get("provider"):
        if d.get("not_needed") is True:
            d["provider"] = "none"
        elif d.get("vendor"):
            d["provider"] = "third_party"
        elif cloud:
            d["provider"] = cloud
    if str(d.get("model_surface") or "").strip().lower() in {"", "n/a", "none", "null"}:
        d["model_surface"] = None
    if "launch_stage" in d:
        ls = str(d["launch_stage"] or "n/a").strip().lower()
        d["launch_stage"] = ls if ls in {"ga", "preview", "n/a"} else "n/a"
    if "evidence" in d:
        d["evidence"] = _norm_evidence(d["evidence"])
    return d


def _norm_view(raw: Any) -> Any:
    if not isinstance(raw, dict):
        return raw
    d = dict(raw)
    if "c4_level" in d:
        lvl = str(d["c4_level"] or "").strip().lower().replace(" ", "_")
        d["c4_level"] = _C4_LEVEL_MAP.get(lvl)
    if "kind" in d:
        k = str(d["kind"] or "").strip().lower().replace(" ", "_")
        d["kind"] = _VIEW_KIND_MAP.get(k, "flow")
    return d


def _norm_fmea(raw: Any) -> Any:
    if not isinstance(raw, dict):
        return raw
    d = dict(raw)
    modes = d.get("failure_modes")
    if isinstance(modes, list):
        fixed: list[Any] = []
        for m in modes:
            if not isinstance(m, dict):
                fixed.append(m)
                continue
            item = dict(m)
            if "target" not in item:
                item["target"] = (
                    item.pop("component", None) or item.pop("service", None) or "system"
                )
            if "target_kind" not in item:
                item["target_kind"] = "connection" if "->" in str(item["target"]) else "component"
            elif item["target_kind"] not in ("component", "connection"):
                tk = str(item["target_kind"]).lower()
                item["target_kind"] = (
                    "connection" if tk in {"edge", "flow", "link", "async"} else "component"
                )
            item.setdefault("requirement_ids", [])
            if "evidence" in item:
                item["evidence"] = _norm_evidence(item["evidence"])
            fixed.append(item)
        d["failure_modes"] = fixed
    marked = d.get("not_applicable")
    if isinstance(marked, list):  # an unknown category marks nothing; the gap check flags it
        known = {c.value for c in FailureCategory}
        d["not_applicable"] = [
            n for n in marked if not isinstance(n, dict) or n.get("category") in known
        ]
    return d


def _norm_listed(what: str, items: Any) -> Any:
    if not isinstance(items, list):
        return items
    out: list[Any] = []
    for item in items:
        if not isinstance(item, dict):
            out.append(item)
            continue
        d = dict(item)
        if what == "threat model" and "stride" in d:
            s = str(d["stride"] or "").strip().lower()
            d["stride"] = _STRIDE_MAP.get(s, str(d["stride"])[:1].upper())
        elif what == "data classification":
            if "classification" in d:
                d["classification"] = str(d["classification"]).strip().lower()
            d = {k: v for k, v in d.items() if k in _DATA_CLASS_KEYS}
        elif what == "resilience tests" and "kind" in d:
            k = str(d["kind"] or "").strip().lower().replace(" ", "_")
            d["kind"] = _RESILIENCE_KIND_MAP.get(k, "chaos")
        elif what == "test plan" and "kind" in d:
            k = str(d["kind"] or "").strip().lower().replace(" ", "_")
            d["kind"] = _TEST_KIND_MAP.get(k, "integration")
        elif what == "SLO targets" and "severity" in d:
            sev = str(d["severity"] or "").strip().lower()
            d["severity"] = _SEVERITY_MAP.get(sev, "ticket")
        elif what in {"API endpoints", "event contracts", "state machine"}:
            for field_name in ("request_schema", "response_schema", "payload_schema"):
                if field_name in d and not isinstance(d[field_name], str):
                    d[field_name] = "" if d[field_name] is None else json.dumps(d[field_name])
            if what == "state machine" and d.get("from_state") is None and "from_state" in d:
                d["from_state"] = "initial"
        out.append(d)
    return out


_NORMALIZERS: dict[str, Callable[[Any], Any]] = {
    "decision record": _norm_record,
    "diagram view": _norm_view,
    "FMEA": _norm_fmea,
}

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
    api_endpoints: list[ApiEndpoint] = field(default_factory=list)
    event_contracts: list[EventContract] = field(default_factory=list)
    state_transitions: list[StateTransition] = field(default_factory=list)
    data_stores: list[DataStoreSpec] = field(default_factory=list)
    iam_bindings: list[IamBinding] = field(default_factory=list)
    links: list[ComponentLink] = field(default_factory=list)
    slo_targets: list[SloTarget] = field(default_factory=list)
    verification_cases: list[VerificationCase] = field(default_factory=list)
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
    def __init__(self, files: Mapping[str, Any], *, cloud: str | None = None) -> None:
        self.files = files
        self.cloud = cloud
        self.defects: list[str] = []

    def parse(self, path: str, adapter: TypeAdapter[Any], what: str) -> Any:
        try:
            raw = json.loads(file_text(self.files[path]), strict=False)
            if what == "decision record":
                data = _norm_record(raw, self.cloud)
            else:
                norm = _NORMALIZERS.get(what)
                data = norm(raw) if norm else _norm_listed(what, raw)
            return adapter.validate_python(data)
        except (ValueError, ValidationError) as e:
            self.defects.append(f"{path}: invalid {what}: {_why(e)}")
            return None

    def many(self, prefix: str, model: type[M], what: str) -> list[M]:
        adapter = TypeAdapter(model)
        norm = _NORMALIZERS.get(what)
        paths = sorted(p for p in self.files if p.startswith(prefix) and p.endswith(".json"))
        found: list[M] = []
        for path in paths:
            try:
                raw = json.loads(file_text(self.files[path]), strict=False)
            except ValueError as e:
                self.defects.append(f"{path}: invalid {what}: {e}")
                continue
            items: list[Any]
            if isinstance(raw, list):
                items = raw
                grouped = True
            elif isinstance(raw, dict) and isinstance(raw.get("records"), list) and "id" not in raw:
                items = raw["records"]
                grouped = True
            else:
                items = [raw]
                grouped = False
            for idx, entry in enumerate(items):
                try:
                    data = (
                        _norm_record(entry, self.cloud)
                        if what == "decision record"
                        else (norm(entry) if norm else entry)
                    )
                    found.append(adapter.validate_python(data))
                except ValidationError as e:
                    loc = f"{path}[{idx}]" if grouped else path
                    self.defects.append(f"{loc}: invalid {what}: {_why(e)}")
        return found

    def listed(self, path: str, model: type[M], what: str) -> list[M]:
        if path not in self.files:
            self.defects.append(f"{path}: missing; regenerate it over the full record set")
            return []
        return self.parse(path, TypeAdapter(list[model]), what) or []  # type: ignore[valid-type]

    def optional_listed(self, path: str, model: type[M], what: str) -> list[M]:
        if path not in self.files:
            return []
        return self.parse(path, TypeAdapter(list[model]), what) or []  # type: ignore[valid-type]


class _Fmea(BaseModel):
    failure_modes: list[FailureMode]
    not_applicable: list[NotApplicable] = []


def collect(
    files: Mapping[str, Any], *, cloud: str | None = None, require_diagrams: bool = True
) -> CollectResult:
    """Decision records, views and artefacts the agent wrote; every file that is missing or does
    not validate (including a record with fewer than two alternatives) is reported in `defects`.
    Seeded `/existing/` files are not read."""
    read = _Reader(files, cloud=cloud)
    records = read.many(DECISIONS, DecisionRecord, "decision record")
    views = read.many(DIAGRAMS, DiagramView, "diagram view")
    if require_diagrams and not views:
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
        api_endpoints=read.optional_listed(APIS, ApiEndpoint, "API endpoints"),
        event_contracts=read.optional_listed(EVENTS, EventContract, "event contracts"),
        state_transitions=read.optional_listed(STATE_MACHINE, StateTransition, "state machine"),
        data_stores=read.optional_listed(DATA_MODELS, DataStoreSpec, "data stores"),
        iam_bindings=read.optional_listed(IAM_MATRIX, IamBinding, "IAM matrix"),
        links=read.optional_listed(LINKS, ComponentLink, "component links"),
        slo_targets=read.optional_listed(SLOS, SloTarget, "SLO targets"),
        verification_cases=read.optional_listed(TEST_PLAN, VerificationCase, "test plan"),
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
    for path, items in (
        (APIS, design.api_endpoints),
        (EVENTS, design.event_contracts),
        (STATE_MACHINE, design.state_transitions),
        (DATA_MODELS, design.data_stores),
        (IAM_MATRIX, design.iam_bindings),
        (LINKS, design.links),
        (SLOS, design.slo_targets),
        (TEST_PLAN, design.verification_cases),
    ):
        if items:
            files[f"{EXISTING}{path}"] = _dump(items)
    return files
