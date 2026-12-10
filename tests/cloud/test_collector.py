from __future__ import annotations

import json

from deepagents.backends.utils import create_file_data

from csa.cloud.collector import FMEA, collect, seed_files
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


def test_collector_reads_and_roundtrips_implementation_contracts() -> None:
    files = design_files([rec("D-db", "operational_db")])
    files["/contracts/apis.json"] = json.dumps(
        [
            {
                "id": "api-1",
                "method": "POST",
                "path": "/v1/jobs",
                "auth": "IAP",
                "request_schema": "{image_uri}",
                "response_schema": "{job_id}",
                "error_codes": ["400", "403"],
                "idempotency": "Idempotency-Key header",
                "rate_limit": "30 rpm",
                "record_ids": ["D-db"],
                "requirement_ids": ["R-1"],
            }
        ]
    )
    files["/contracts/events.json"] = json.dumps(
        [
            {
                "id": "ev-1",
                "channel": "pubsub:jobs",
                "producer": "api",
                "consumer": "worker",
                "payload_schema": "{job_id}",
                "dlq": "jobs-dlq",
                "record_ids": ["D-db"],
                "requirement_ids": ["R-1"],
            }
        ]
    )
    files["/contracts/state_machine.json"] = json.dumps(
        [{"entity": "Job", "from_state": "queued", "trigger": "start", "to_state": "running"}]
    )
    files["/contracts/data_models.json"] = json.dumps(
        [
            {
                "id": "ds-1",
                "store": "Firestore",
                "entity_or_prefix": "jobs/{id}",
                "keys_and_indexes": "id, created_at",
                "encryption": "CMEK",
                "retention_and_deletion": "90d purge",
            }
        ]
    )
    files["/contracts/iam_matrix.json"] = json.dumps(
        [{"principal": "sa-worker", "resource": "bucket", "roles": ["roles/storage.objectUser"]}]
    )
    files["/operations/slos.json"] = json.dumps(
        [
            {
                "id": "slo-1",
                "service": "api",
                "sli": "p95 latency",
                "slo": "< 5m",
                "alert_threshold": "> 4m",
                "severity": "page",
            }
        ]
    )
    files["/quality/test_plan.json"] = json.dumps(
        [
            {
                "id": "tp-1",
                "kind": "load",
                "target": "api",
                "scenario": "500 videos/day",
                "expected_result": "p95 < 5m",
                "requirement_ids": ["R-1"],
            }
        ]
    )
    found = collect(files)
    assert found.defects == []
    assert found.api_endpoints[0].path == "/v1/jobs"
    assert found.event_contracts[0].dlq == "jobs-dlq"
    assert found.state_transitions[0].to_state == "running"
    assert found.data_stores[0].encryption == "CMEK"
    assert found.iam_bindings[0].principal == "sa-worker"
    assert found.slo_targets[0].severity == "page"
    assert found.verification_cases[0].kind == "load"

    design = CloudDesign(
        cloud="gcp",
        records=found.records,
        views=found.views,
        failure_modes=found.failure_modes,
        threats=found.threats,
        data_classes=found.data_classes,
        edge_cases=found.edge_cases,
        resilience_tests=found.resilience_tests,
        api_endpoints=found.api_endpoints,
        event_contracts=found.event_contracts,
        state_transitions=found.state_transitions,
        data_stores=found.data_stores,
        iam_bindings=found.iam_bindings,
        slo_targets=found.slo_targets,
        verification_cases=found.verification_cases,
    )
    seeded = seed_files(design)
    unprefixed = {p.removeprefix("/existing"): create_file_data(t) for p, t in seeded.items()}
    again = collect(unprefixed)
    assert again.api_endpoints == design.api_endpoints
    assert again.verification_cases == design.verification_cases


def test_collector_accepts_grouped_record_arrays_and_raw_newlines() -> None:
    from tests.cloud.conftest import artefacts

    files = artefacts("run", ["D-1", "D-2", "D-3"])
    first = rec("D-1", "compute_model")
    second = rec("D-2", "storage")
    second["why"] = "line one\nline two"
    files["/decisions/group.json"] = json.dumps([first, second]).replace("\\n", "\n")
    files["/decisions/wrapped.json"] = json.dumps({"records": [rec("D-3", "cdn")]})
    found = collect(files)
    assert found.defects == []
    assert [r.id for r in found.records] == ["D-1", "D-2", "D-3"]


def test_collector_normalizes_common_agent_field_slips() -> None:
    files = {
        "/decisions/D-1.json": json.dumps(
            {
                "id": "D-1",
                "coverage_area": "compute_model",
                "question": "Which runtime?",
                "chosen": "Cloud Run",
                "not_needed": None,
                "model_surface": "N/A",
                "launch_stage": "GA",
                "why": "Fits budget",
                "alternatives": [
                    {"name": "GKE", "why_rejected": "ops"},
                    {"name": "VMs", "why_rejected": "patching"},
                ],
                "flips_when": "10x scale",
                "how": "HTTP POST",
                "who": "Platform",
                "evidence": [
                    {
                        "claim": "Cloud Run GA",
                        "source_url": "UNVERIFIED",
                        "retrieved_at": "2026-12-07T00:00:00Z",
                        "kind": "launch_stage",
                        "tier": "UNVERIFIED",
                        "status": "Verified",
                    }
                ],
                "requirement_ids": ["R-1"],
            }
        ),
        "/diagrams/c4-overview.json": json.dumps(
            {
                "id": "c4-overview",
                "title": "Overview",
                "kind": "container",
                "c4_level": "l2",
                "nodes": [{"id": "api", "label": "API", "record_ids": ["D-1"]}],
                "edges": [],
            }
        ),
        "/fmea.json": json.dumps(
            {
                "failure_modes": [
                    {
                        "id": "F-1",
                        "component": "API",
                        "category": "dependency_outage",
                        "trigger": "timeout",
                        "likelihood": "low",
                        "blast_radius": "1 req",
                        "detection": "alarm",
                        "mitigation": "retry",
                        "recovery": "fallback",
                        "test": "chaos",
                        "evidence": [],
                    }
                ],
                "not_applicable": [],
            }
        ),
        "/threats.json": json.dumps(
            [
                {
                    "id": "T-1",
                    "target": "api",
                    "stride": "Spoofing",
                    "description": "fake token",
                    "mitigation": "IAP",
                    "record_ids": ["D-1"],
                }
            ]
        ),
        "/data_classes.json": json.dumps(
            [
                {
                    "name": "assets",
                    "classification": "Confidential",
                    "stores": ["gcs"],
                    "flows": ["upload"],
                    "record_ids": ["D-1"],
                }
            ]
        ),
        "/edge_cases.json": json.dumps([]),
        "/resilience_tests.json": json.dumps(
            [
                {
                    "id": "RT-1",
                    "kind": "dr",
                    "target": "api",
                    "hypothesis": "h",
                    "method": "m",
                    "success_criteria": "ok",
                    "failure_mode_ids": ["F-1"],
                }
            ]
        ),
        "/contracts/apis.json": json.dumps(
            [
                {
                    "id": "api-1",
                    "method": "POST",
                    "path": "/v1/jobs",
                    "auth": "IAP",
                    "request_schema": {"type": "object"},
                    "response_schema": {"job_id": "str"},
                }
            ]
        ),
        "/operations/slos.json": json.dumps(
            [
                {
                    "id": "slo-1",
                    "service": "api",
                    "sli": "p95",
                    "slo": "<5m",
                    "alert_threshold": ">4m",
                    "severity": "critical",
                }
            ]
        ),
    }
    found = collect(files, cloud="gcp")
    assert found.defects == []
    assert found.records[0].provider == "gcp" and found.records[0].not_needed is False
    assert found.views[0].kind == "overview" and found.views[0].c4_level == "L2"
    assert found.failure_modes[0].target_kind == "component"
    assert found.threats[0].stride == "S"
    assert found.slo_targets[0].severity == "page"
    assert found.resilience_tests[0].kind == "restore"
    assert found.api_endpoints[0].request_schema == '{"type": "object"}'


def _with_verification(status: str | None) -> dict[str, object]:
    record = rec("D-db", "operational_db")
    evidence = dict(record["evidence"][0])
    evidence.pop("verification", None)
    if status is not None:
        evidence["verification"] = status
    return {**record, "evidence": [evidence]}


def test_evidence_verification_is_never_made_more_confident() -> None:
    for status in ("unverified", "pending", "false"):
        found = collect(design_files([_with_verification(status)]))
        assert not found.records and any("D-db" in d for d in found.defects), status
    for status, kept in (("Verified", "verified"), ("conflict", "conflicts_official")):
        [got] = collect(design_files([_with_verification(status)])).records
        assert got.evidence[0].verification == kept


def test_a_not_applicable_entry_with_an_unknown_category_is_dropped_not_fatal() -> None:
    files = design_files([rec("r", "compute_model")])
    fmea = json.loads(files[FMEA])
    fmea["not_applicable"] = [
        {"category": "made_up_category", "reason": "n/a"},
        {"category": "poison_messages", "reason": "no queues in this design"},
    ]
    found = collect({**files, FMEA: json.dumps(fmea)}, cloud="gcp", require_diagrams=False)
    assert not [d for d in found.defects if d.startswith(FMEA)]
    assert [n.category.value for n in found.not_applicable] == ["poison_messages"]
