from __future__ import annotations

import json

from deepagents.backends.utils import create_file_data

from csa.cloud.collector import collect, seed_files
from csa.schemas.design import CloudDesign
from tests.cloud.conftest import design_files, rec


def test_collector_reads_edge_cases_and_resilience_tests() -> None:
    found = collect(design_files([rec("D-db", "operational_db")]))
    assert found.defects == []
    assert [r.id for r in found.records] == ["D-db"]
    assert [e.id for e in found.edge_cases] == ["run-E1"]
    assert [t.id for t in found.resilience_tests] == ["run-RT1"]
    assert [v.id for v in found.views] == ["run-overview"]
    assert [f.id for f in found.failure_modes] == ["run-F1"]
    assert [t.id for t in found.threats] == ["run-T1"]
    assert [d.name for d in found.data_classes] == ["run-faq"]


def test_collector_reports_malformed_and_single_alternative_records() -> None:
    single = rec("D-one", "caching", alternatives=[{"name": "Redis", "why_rejected": "x"}])
    files = design_files([rec("D-db", "operational_db"), single])
    files["/decisions/D-bad.json"] = "{not json"
    found = collect(files)
    assert [r.id for r in found.records] == ["D-db"]
    assert any(
        d.startswith("/decisions/D-bad.json: invalid decision record") for d in found.defects
    )
    assert any("D-one.json" in d and "at least 2 alternatives" in d for d in found.defects)


def test_collector_reports_missing_artefacts() -> None:
    files = {"/decisions/D-db.json": json.dumps(rec("D-db", "operational_db"))}
    found = collect(files)
    assert [r.id for r in found.records] == ["D-db"]
    assert any(d.startswith("/fmea.json: missing") for d in found.defects)
    assert any(d.startswith("/threats.json: missing") for d in found.defects)
    assert any(d.startswith("/diagrams/: no diagram views") for d in found.defects)


def test_seeded_design_round_trips_under_existing_and_is_not_collected() -> None:
    first = collect(design_files([rec("D-db", "operational_db")]))
    design = CloudDesign(
        cloud="gcp",
        records=first.records,
        views=first.views,
        failure_modes=first.failure_modes,
        threats=first.threats,
        data_classes=first.data_classes,
        edge_cases=first.edge_cases,
        resilience_tests=first.resilience_tests,
    )
    seeded = seed_files(design)
    assert all(p.startswith("/existing/") for p in seeded)
    assert collect(seeded).records == []
    unprefixed = {p.removeprefix("/existing"): create_file_data(t) for p, t in seeded.items()}
    again = collect(unprefixed)
    assert again.records == design.records and again.views == design.views
    assert again.resilience_tests == design.resilience_tests and again.defects == []
