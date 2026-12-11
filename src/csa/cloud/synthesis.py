"""The synthesis designer: the design stage of the synthesis pipeline. Each batch of related
coverage groups is one structured call over the outline and the evidence pack, and one more
call writes the design-wide artefacts. It answers the design agent's contract (messages and
virtual files in, files out), so the stage's precheck, re-ask and merge apply unchanged."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

from deepagents.backends.utils import create_file_data
from langchain_core.messages import BaseMessage

from csa.cloud.collector import (
    APIS,
    DATA_CLASSES,
    DATA_MODELS,
    DECISIONS,
    EDGE_CASES,
    EVENTS,
    EXISTING,
    FMEA,
    IAM_MATRIX,
    LINKS,
    RESILIENCE_TESTS,
    SLOS,
    STATE_MACHINE,
    TEST_PLAN,
    THREATS,
    file_text,
)
from csa.cloud.pack import PackPage, pack_section
from csa.cloud.profiles import cloud_section, profile_for
from csa.cloud.specialists import STAGE, profile_section, shared_section
from csa.config import Settings
from csa.context import RunContext
from csa.grounding.source_map import required_kinds_for
from csa.runtime.attempts import run_identity
from csa.runtime.runner import MalformedModelOutput
from csa.runtime.stage_cache import cached_run, payload_hash
from csa.schemas.base import Frozen
from csa.schemas.cloud import Cloud
from csa.schemas.decision import COVERAGE_GROUPS, PRACTICE_AREAS, CoverageArea, DecisionRecord
from csa.schemas.failure import DataClass, EdgeCase, FailureMode, NotApplicable
from csa.schemas.implementation import ComponentLink
from csa.schemas.profile import OrgProfile
from csa.standards.guardrails import guardrails_for
from csa.standards.model import StandardsPack

log = logging.getLogger(__name__)

RECORDS_PROMPT = "synthesis"
ARTEFACTS_PROMPT = "artefacts"
OTHER_BATCH = "other"
REQUIRED = {"threats": THREATS, "data_classes": DATA_CLASSES, "edge_cases": EDGE_CASES,
            "resilience_tests": RESILIENCE_TESTS}  # fmt: skip
OPTIONAL = {"api_endpoints": APIS, "event_contracts": EVENTS, "state_transitions": STATE_MACHINE,
            "data_stores": DATA_MODELS, "iam_bindings": IAM_MATRIX, "slo_targets": SLOS,
            "verification_cases": TEST_PLAN, "links": LINKS}  # fmt: skip
# what identifies one entry of an artefact file, so a fix's entry replaces the one it corrects
ENTRY_KEYS: dict[str, tuple[str, ...]] = {
    DATA_CLASSES: ("name",),
    STATE_MACHINE: ("entity", "from_state", "trigger"),
    IAM_MATRIX: ("principal", "resource"),
    LINKS: ("src", "dst"),
}
RECORD_BRIEF = ("id", "layer", "chosen", "provider", "how", "requirement_ids", "not_needed")


class SynthesisOutput(Frozen):
    # plain objects: the collector validates each record, so one bad record fails alone
    records: list[dict[str, Any]] = []


class ArtefactsOutput(Frozen):
    fmea: dict[str, Any] = {}
    threats: list[dict[str, Any]] = []
    data_classes: list[dict[str, Any]] = []
    edge_cases: list[dict[str, Any]] = []
    resilience_tests: list[dict[str, Any]] = []
    api_endpoints: list[dict[str, Any]] = []
    event_contracts: list[dict[str, Any]] = []
    state_transitions: list[dict[str, Any]] = []
    data_stores: list[dict[str, Any]] = []
    iam_bindings: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    slo_targets: list[dict[str, Any]] = []
    verification_cases: list[dict[str, Any]] = []


class _Fmea(Frozen):
    failure_modes: list[FailureMode]
    not_applicable: list[NotApplicable] = []


def synthesis_batches(settings: Settings) -> dict[str, tuple[CoverageArea, ...]]:
    """Batch -> the areas it designs; groups no batch names form one last batch."""
    named = settings.design.synthesis_batches or {g: (g,) for g in COVERAGE_GROUPS}
    listed = {g for groups in named.values() for g in groups}
    left = tuple(g for g in COVERAGE_GROUPS if g not in listed)
    batches = {**named, **({OTHER_BATCH: left} if left else {})}
    return {
        b: tuple(a for g in groups for a in COVERAGE_GROUPS[g]) for b, groups in batches.items()
    }


def _schema(model: type[Any]) -> str:
    return json.dumps(model.model_json_schema(), separators=(",", ":"))


def _text(message: BaseMessage | Any) -> str:
    return str(getattr(message, "content", message))


def _json(data: Any) -> Any:
    return create_file_data(json.dumps(data))


def _decisions(files: Mapping[str, Any], prefix: str = DECISIONS) -> dict[str, dict[str, Any]]:
    """The decision files under `prefix` that parse as JSON objects, by path."""
    found = {}
    for path, data in files.items():
        if not (path.startswith(prefix) and path.endswith(".json")):
            continue
        try:
            raw = json.loads(file_text(data))
        except ValueError:
            continue
        if isinstance(raw, dict):
            found[path] = raw
    return found


def _named(defects: str) -> tuple[set[str], bool]:
    """The record ids and decision file stems the defects name, and whether they name an
    artefact file."""
    names: set[str] = set()
    artefacts = False
    for line in defects.splitlines():
        head = line.lstrip("- ").split(":", 1)[0].strip()
        if head.startswith(DECISIONS):
            names.add(re.sub(r"\[\d+\]$", "", head).removeprefix(DECISIONS).removesuffix(".json"))
        elif head.startswith("/"):
            artefacts = True
        elif head:
            names.add(head)
    return names, artefacts


def _artefact_paths(defects: str, files: Mapping[str, Any]) -> list[str]:
    """The artefact files the defects name that exist, so a fix extends them."""
    heads = (line.lstrip("- ").split(":", 1)[0].strip() for line in defects.splitlines())
    return list(dict.fromkeys(h for h in heads if h.startswith("/") and h in files))


def _record_ids(files: Mapping[str, Any]) -> set[str]:
    """The ids of the real records (not `_unfinished` markers) the artefacts may cite."""
    return {str(r.get("id")) for r in _decisions(files).values() if "error" not in r}


def _keep_ids(earlier: Mapping[str, dict[str, Any]], written: dict[str, Any]) -> dict[str, Any]:
    """`written` with each area's record renamed to the area's earlier id when the area had
    one record before and has one now, so the artefacts that cite it stay valid."""

    def by_layer(found: Mapping[str, dict[str, Any]]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for r in found.values():
            out.setdefault(str(r.get("layer")), []).append(str(r.get("id")))
        return out

    real = {p: r for p, r in earlier.items() if "error" not in r}  # not an `_unfinished` marker
    old, new = by_layer(real), by_layer(_decisions(written))
    renames = {
        ids[0]: old[layer][0]
        for layer, ids in new.items()
        if len(ids) == 1 and len(old.get(layer, [])) == 1 and ids[0] != old[layer][0]
    }
    out = {}
    for path, data in written.items():
        record = _decisions({path: data}).get(path)
        if record is None or str(record.get("id")) not in renames:
            out[path] = data
            continue
        rid = renames[str(record["id"])]
        out[f"{DECISIONS}{_file_id(rid)}.json"] = _json({**record, "id": rid})
    return out


def _current(files: Mapping[str, Any], path: str) -> Any:
    try:
        return json.loads(file_text(files[path])) if path in files else None
    except ValueError:
        return None


def _entry_key(entry: Any, keys: tuple[str, ...]) -> Any:
    if isinstance(entry, dict) and any(entry.get(k) is not None for k in keys):
        return tuple(entry.get(k) for k in keys)
    return json.dumps(entry, sort_keys=True)


def _merged(old: Any, new: Any, keys: tuple[str, ...]) -> list[Any]:
    """`old` with `new` on top, one entry per key; a new entry replaces the old one."""
    entries = [*(old if isinstance(old, list) else []), *(new if isinstance(new, list) else [])]
    return list({_entry_key(e, keys): e for e in entries}.values())


def _extended(answer: Mapping[str, Any], files: Mapping[str, Any]) -> dict[str, Any]:
    """A fix's artefacts on top of the current ones, since a fix often answers with only what
    it adds: list files gain the fix's entries (by `id`, or by `src`/`dst` for links), the FMEA
    gains its failure modes (by target and category) and not-applicable marks, and a link that
    names no record is dropped."""
    out: dict[str, Any] = {}
    for path, data in answer.items():
        current = _current(files, path)
        if path == FMEA and isinstance(current, dict) and isinstance(data, dict):
            out[path] = {
                **current,
                **data,
                "failure_modes": _merged(
                    current.get("failure_modes"), data.get("failure_modes"), ("target", "category")
                ),
                "not_applicable": _merged(
                    current.get("not_applicable"), data.get("not_applicable"), ("category",)
                ),
            }
        elif isinstance(data, list) and isinstance(current, list):
            out[path] = _merged(current, data, ENTRY_KEYS.get(path, ("id",)))
        else:
            out[path] = data or current or data
    if isinstance(out.get(LINKS), list):
        known = _record_ids(files)
        out[LINKS] = [
            k
            for k in out[LINKS]
            if not isinstance(k, dict) or {k.get("src"), k.get("dst")} <= known
        ]
    return out


def _unfinished(name: str, areas: Sequence[CoverageArea], error: str) -> dict[str, Any]:
    """A file the collector rejects, so the re-ask redoes the batch."""
    marker = {"id": f"{name}-unfinished", "layer": areas[0].value, "error": error}
    return {f"{DECISIONS}{name}-unfinished.json": _json(marker)}


def _file_id(record_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "-", record_id) or "record"


def _brief(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: r[k] for k in RECORD_BRIEF if k in r} for r in records]


def _sections(*parts: str) -> str:
    return "\n\n".join(p for p in parts if p)


class SynthesisDesigner:
    """One call per batch of areas, then one for the artefacts. Built per stage run."""

    def __init__(
        self,
        ctx: RunContext,
        cloud: Cloud,
        areas: Sequence[CoverageArea] | None,
        *,
        profile: OrgProfile,
        library: Sequence[StandardsPack],
        shared: Sequence[Any],
        pages: Sequence[PackPage],
    ) -> None:
        self.ctx, self.library, self.pages, self.profile = ctx, library, pages, profile
        self.role = profile_for(cloud).lead_role
        scope = None if areas is None else set(areas)
        self.batches = {
            name: kept
            for name, members in synthesis_batches(ctx.settings).items()
            if (kept := tuple(a for a in members if scope is None or a in scope))
        }
        common = (
            cloud_section(cloud),
            ctx.prompts.get("grounding_rules").text,
            profile_section(profile),
            shared_section(shared),
        )
        self.records_system = _sections(
            ctx.prompts.get(RECORDS_PROMPT).text,
            *common,
            f"## Decision record JSON schema\n{_schema(DecisionRecord)}",
        )
        self.artefacts_system = _sections(
            ctx.prompts.get(ARTEFACTS_PROMPT).text,
            *common,
            f"## `fmea` JSON schema\n{_schema(_Fmea)}",
            f"## `data_classes` item JSON schema\n{_schema(DataClass)}",
            f"## `edge_cases` item JSON schema\n{_schema(EdgeCase)}",
            f"## `links` item JSON schema\n{_schema(ComponentLink)}",
        )

    async def ainvoke(self, request: Mapping[str, Any], **_: Any) -> dict[str, Any]:
        """The design agent's contract: the first message is the task, a second one lists the
        defects to fix. A re-ask redoes only the batches and artefacts the defects name."""
        messages = list(request["messages"])
        task = _text(messages[0])
        fixes = _text(messages[1]) if len(messages) > 1 else ""
        files = dict(request.get("files") or {})
        batches = self._to_redo(fixes, files) if fixes else self.batches
        done = await asyncio.gather(
            *(self._batch(name, areas, task, fixes, files) for name, areas in batches.items())
        )
        before = _record_ids(files)
        for areas, written in zip(batches.values(), done, strict=True):
            files = self._replace(files, areas, written)
        vanished = bool(before - _record_ids(files))
        if not fixes or _named(fixes)[1] or vanished:
            files |= await self._artefacts(task, fixes, files, rewrite=vanished)
        return {"files": files}

    def _to_redo(self, fixes: str, files: Mapping[str, Any]) -> dict[str, tuple[CoverageArea, ...]]:
        names, _ = _named(fixes)
        layers = {
            str(r.get("layer"))
            for path, r in _decisions(files).items()
            if str(r.get("id")) in names or path.removeprefix(DECISIONS)[: -len(".json")] in names
        }
        layers |= names  # a defect may name an area itself, e.g. an area left without a record
        return {n: a for n, a in self.batches.items() if layers & {x.value for x in a}}

    @staticmethod
    def _replace(
        files: dict[str, Any], areas: Sequence[CoverageArea], written: dict[str, Any]
    ) -> dict[str, Any]:
        """The files with the batch's earlier records swapped for the ones just written: each area
        the answer covers is replaced, and an area it leaves out keeps its earlier records, so a
        re-ask answering only the records it fixed loses none of the rest."""
        answered = {str(r.get("layer")) for r in _decisions(written).values()}
        mine = {a.value for a in areas} & answered
        stale = {p for p, r in _decisions(files).items() if str(r.get("layer")) in mine}
        kept = _keep_ids(_decisions(files), written)
        return {**{p: d for p, d in files.items() if p not in stale}, **kept}

    def _earlier(self, files: Mapping[str, Any], areas: Sequence[CoverageArea]) -> str:
        mine = {a.value for a in areas}
        existing = _decisions(files, f"{EXISTING}{DECISIONS}").values()
        found = [r for r in existing if str(r.get("layer")) in mine]
        if not found:
            return ""
        return "## Earlier records of your areas\n" + json.dumps(found, separators=(",", ":"))

    async def _run(self, unit: str, system: str, user: str, schema: type[Any]) -> Any:
        ident = run_identity()
        return await cached_run(
            self.ctx,
            self.role,
            unit_key=f"synthesis:{unit}:{payload_hash(user)[:12]}",
            project_id=ident.project_id,
            org_id=ident.org_id,
            system=system,
            user=user,
            schema=schema,
            run_fn=lambda: self.ctx.runner.run(self.role, system=system, user=user, schema=schema),
        )

    async def _batch(
        self,
        name: str,
        areas: tuple[CoverageArea, ...],
        task: str,
        fixes: str,
        files: Mapping[str, Any],
    ) -> dict[str, Any]:
        chars = self.ctx.settings.grounding.page_passage_chars
        user = _sections(
            task,
            f"## Your areas\n{', '.join(a.value for a in areas)}",
            self._evidence_rules(areas),
            guardrails_for(self.library, stage=STAGE, areas=areas),
            self._earlier(files, areas),
            pack_section(self.pages, {a.value for a in areas}, page_chars=chars),
            f"## Fix these defects\n{fixes}" if fixes else "",
        )
        try:
            out: SynthesisOutput = await self._run(name, self.records_system, user, SynthesisOutput)
        except MalformedModelOutput as err:
            log.warning("synthesis batch %s: unreadable output: %s", name, err)
            return _unfinished(name, areas, str(err))
        if not out.records:
            log.warning("synthesis batch %s: no records", name)
            return _unfinished(name, areas, "the answer had no records")
        written = {}
        for i, r in enumerate(out.records):
            rid = str(r.get("id") or f"{name}-{i}")
            written[f"{DECISIONS}{_file_id(rid)}.json"] = _json({**r, "id": rid, "stage": STAGE})
        return written

    def _evidence_rules(self, areas: Sequence[CoverageArea]) -> str:
        """The evidence kinds the precheck demands of each area's records, so a batch meets
        them in one call instead of on a re-ask."""
        order = ("docs", "launch_stage", "price", "quota", "sla", "model", "region")

        def rule(area: CoverageArea) -> str:
            kinds = required_kinds_for(area, billed=False, profile=self.profile)
            billed = required_kinds_for(area, billed=True, profile=self.profile) - kinds
            line = f"- {area.value}: " + ", ".join(k for k in order if k in kinds)
            return line + (" (+ `price` when it has `catalog_ids`)" if billed else "")

        lines = [rule(a) for a in areas]
        return (
            "## Evidence each record must carry\n"
            "Each record carries the kinds listed for its area. "
            "Cite the pack page that states it, or `UNVERIFIED` when none does.\n"
            + "\n".join(lines)
        )

    async def _artefacts(
        self, task: str, fixes: str, files: Mapping[str, Any], *, rewrite: bool = False
    ) -> dict[str, Any]:
        """The artefact files. A fix changes only the files its defects name (and files not
        yet written), unless `rewrite`: records the artefacts cite were renamed or removed."""
        records = _brief(list(_decisions(files).values()))
        ids = {str(r.get("id")) for r in records}
        existing = _decisions(files, f"{EXISTING}{DECISIONS}").values()
        records += _brief([r for r in existing if str(r.get("id")) not in ids])
        practices = {a.value for a in PRACTICE_AREAS}
        drawn = [
            str(r.get("id"))
            for r in records
            if not r.get("not_needed") and str(r.get("layer")) not in practices
        ]
        user = _sections(
            task,
            f"## Decision records\n{json.dumps(records, separators=(',', ':'))}",
            (
                "## Drawn components\nThe diagrams draw these records; each needs a component "
                "failure mode targeting its id: " + ", ".join(drawn)
            )
            if drawn
            else "",
            *(
                f"## Current {path}\n{file_text(files[path])}"
                for path in _artefact_paths(fixes, files)
            ),
            f"## Fix these defects\n{fixes}" if fixes else "",
        )
        try:
            out: ArtefactsOutput = await self._run(
                "artefacts", self.artefacts_system, user, ArtefactsOutput
            )
        except MalformedModelOutput as err:  # the files stay missing, so the re-ask asks again
            log.warning("synthesis artefacts: unreadable output: %s", err)
            return {}
        answer: dict[str, Any] = {FMEA: out.fmea}
        answer |= {path: getattr(out, name) for name, path in REQUIRED.items()}
        answer |= {
            path: getattr(out, name) for name, path in OPTIONAL.items() if getattr(out, name)
        }
        if fixes:
            answer = _extended(answer, files)
            if not rewrite:
                named = set(_artefact_paths(fixes, files))
                answer = {p: d for p, d in answer.items() if p in named or p not in files}
        return {path: _json(data) for path, data in answer.items()}
