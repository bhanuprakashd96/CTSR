"""Traceability index: which requirements a design element serves, and what a requirement reaches.

Built from a `CloudDesign` and the registry's requirements. Links come only from the design's own
`requirement_ids` / `record_ids` / `failure_mode_ids`, so every answer is computed, not guessed.
A requirement counts as live unless withdrawn; ids missing from the registry count as not live.
"""

from __future__ import annotations

from collections.abc import Iterable

from csa.requirements.model import Requirement
from csa.schemas.decision import CoverageArea
from csa.schemas.design import CloudDesign

_AREA_ORDER = {area: i for i, area in enumerate(CoverageArea)}


class TraceIndex:
    def __init__(self, design: CloudDesign, requirements: Iterable[Requirement]) -> None:
        self._design = design
        self._live = {r.id for r in requirements if r.is_live}
        self._record_reqs = {r.id: set(r.requirement_ids) for r in design.records}
        self._not_needed = {r.id for r in design.records if r.not_needed}
        self._node_records: dict[str, set[str]] = {}
        self._node_views: dict[str, list[str]] = {}
        self._external: set[str] = set()
        for view in design.views:
            for node in view.nodes:
                self._node_records.setdefault(node.id, set()).update(
                    rid for rid in node.record_ids if rid in self._record_reqs
                )
                self._node_views.setdefault(node.id, []).append(view.id)
                if node.external:
                    self._external.add(node.id)
        self._fm_reqs = {f.id: set(f.requirement_ids) for f in design.failure_modes}
        self._fm_targets = {f.id: f.target for f in design.failure_modes}
        self._threat_records = {t.id: set(t.record_ids) for t in design.threats}
        self._edge_case_records = {e.id: set(e.record_ids) for e in design.edge_cases}
        self._test_fms = {t.id: set(t.failure_mode_ids) for t in design.resilience_tests}
        self._verification_reqs = {v.id: set(v.requirement_ids) for v in design.verification_cases}
        self._verification_records = {v.id: set(v.record_ids) for v in design.verification_cases}

    @classmethod
    def build(cls, design: CloudDesign, requirements: Iterable[Requirement]) -> TraceIndex:
        return cls(design, requirements)

    def _reqs_of_records(self, record_ids: Iterable[str]) -> set[str]:
        out: set[str] = set()
        for rid in record_ids:
            out |= self._record_reqs.get(rid, set())
        return out

    def _reqs_of_failure_modes(self, fm_ids: Iterable[str]) -> set[str]:
        out: set[str] = set()
        for fid in fm_ids:
            out |= self._fm_reqs.get(fid, set())
        return out

    def why(self, element_id: str) -> list[str]:
        """Requirement ids behind a record, node, failure mode, threat, edge case or resilience
        test. A node resolves through its decision records. Raises KeyError for an unknown id."""
        found: set[str] = set()
        known = False
        if element_id in self._record_reqs:
            known, found = True, found | self._record_reqs[element_id]
        if element_id in self._node_records:
            known, found = True, found | self._reqs_of_records(self._node_records[element_id])
        if element_id in self._fm_reqs:
            known, found = True, found | self._fm_reqs[element_id]
        for by_record in (self._threat_records, self._edge_case_records):
            if element_id in by_record:
                known, found = True, found | self._reqs_of_records(by_record[element_id])
        if element_id in self._test_fms:
            known, found = True, found | self._reqs_of_failure_modes(self._test_fms[element_id])
        if element_id in self._verification_reqs:
            known, found = True, found | self._verification_reqs[element_id]
        if not known:
            raise KeyError(element_id)
        return sorted(found)

    def records_behind(self, element_id: str) -> list[str]:
        """Decision record ids a design element stands for: a record itself, a node's records,
        a threat's or edge case's records, and a failure mode's target (a record or node).
        Empty for an unknown id."""
        if element_id in self._record_reqs:
            return [element_id]
        found = set(self._node_records.get(element_id, set()))
        found |= self._threat_records.get(element_id, set())
        found |= self._edge_case_records.get(element_id, set())
        found |= self._verification_records.get(element_id, set())
        target = self._fm_targets.get(element_id)
        if target is not None:
            found |= {target} | self._node_records.get(target, set())
        return sorted(found & set(self._record_reqs))

    def _records_of(self, req_ids: Iterable[str]) -> list[str]:
        wanted = set(req_ids)
        return [r.id for r in self._design.records if self._record_reqs[r.id] & wanted]

    def touches(self, req_id: str) -> dict[str, list[str]]:
        """Everything a requirement reaches: records, diagram nodes and views, failure modes and
        tests (edge cases and resilience tests), each in design order."""
        records = self._records_of([req_id])
        record_set = set(records)
        nodes = [n for n, recs in self._node_records.items() if recs & record_set]
        node_set = set(nodes)
        views = [v.id for v in self._design.views if any(n.id in node_set for n in v.nodes)]
        failure_modes = [f.id for f in self._design.failure_modes if req_id in self._fm_reqs[f.id]]
        fm_set = set(failure_modes)
        tests = (
            [e.id for e in self._design.edge_cases if set(e.record_ids) & record_set]
            + [t.id for t in self._design.resilience_tests if set(t.failure_mode_ids) & fm_set]
            + [
                v.id
                for v in self._design.verification_cases
                if req_id in self._verification_reqs[v.id]
            ]
        )
        return {
            "records": records,
            "nodes": nodes,
            "views": views,
            "failure_modes": failure_modes,
            "tests": tests,
        }

    def orphans(self) -> list[str]:
        """Records, nodes and failure modes that serve no live requirement (sorted). Coverage
        placeholders (`not_needed` records) and external actors are never orphans."""
        out = [
            rid
            for rid, reqs in self._record_reqs.items()
            if rid not in self._not_needed and not reqs & self._live
        ]
        out += [
            node
            for node, recs in self._node_records.items()
            if node not in self._external and not self._reqs_of_records(recs) & self._live
        ]
        out += [fid for fid, reqs in self._fm_reqs.items() if not reqs & self._live]
        return sorted(out)

    def impact(self, changed_req_ids: Iterable[str]) -> tuple[list[CoverageArea], list[str]]:
        """Coverage areas (enum order) and diagram view ids (design order) to re-run for a
        change to these requirements."""
        records = set(self._records_of(changed_req_ids))
        areas = {r.layer for r in self._design.records if r.id in records and r.layer is not None}
        nodes = {n for n, recs in self._node_records.items() if recs & records}
        views = [v.id for v in self._design.views if any(n.id in nodes for n in v.nodes)]
        return sorted(areas, key=_AREA_ORDER.__getitem__), views
