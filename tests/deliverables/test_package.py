from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pypandoc
import pytest

from csa.deliverables import package as package_module
from csa.deliverables import render
from csa.deliverables.export import export_package
from csa.deliverables.markdown import anchor
from csa.deliverables.package import write_package
from csa.deliverables.render import NOTE_FILE
from csa.schemas.cloud import Cloud
from csa.schemas.decision import COVERAGE_GROUPS, UNVERIFIED, CoverageArea
from csa.schemas.design import CostEstimate
from csa.schemas.diagram import DiagramEdge, DiagramView
from csa.schemas.implementation import (
    ApiEndpoint,
    DataStoreSpec,
    EventContract,
    IamBinding,
    SloTarget,
    StateTransition,
    VerificationCase,
)
from csa.schemas.manifest import RunManifest
from tests.deliverables.conftest import BRIEF, MANIFEST, make_design, make_state, rec
from tests.grounding.conftest import evidence

ARC42_HEADINGS = [
    "## 1. Introduction and goals",
    "## 2. Constraints and standards",
    "## 3. Context and scope (C4 L1)",
    "## 4. Solution strategy",
    "## 5. Building block view",
    "## 6. Runtime view",
    "## 7. Deployment view",
    "## 8. Security, resilience and quality concepts",
    "## 9. Architecture decisions (ADRs)",
    "## 10. Quality: pillar review and conformance",
    "## 11. Risks, plan and TCO",
    "## 12. Sources consulted",
    "## 13. Glossary",
    "## 14. Notes",
]


@pytest.fixture
def package(tmp_path: Path) -> Path:
    return write_package(make_state(manifest=MANIFEST), tmp_path / "pkg")


def test_package_holds_every_file_of_the_brief(package: Path) -> None:
    names = {p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file()}

    expected = {
        "design.md",
        "decisions.json",
        "traceability.md",
        "conformance.md",
        "project_plan.md",
        "minutes.md",
        "requirement_changes.md",
        "manifest.json",
        "diagrams/diagrams.drawio",
        "diagrams/overview.mmd",
        "diagrams/request.mmd",
        "diagrams/ctx.mmd",
    }
    assert expected <= names
    if shutil.which("dot"):
        assert {"diagrams/overview.png", "diagrams/overview.svg"} <= names


def test_design_md_follows_the_arc42_order(package: Path) -> None:
    text = (package / "design.md").read_text()

    positions = [text.index(h) for h in ARC42_HEADINGS]
    assert positions == sorted(positions)


def test_stack_table_lists_every_coverage_area_and_the_component_index(package: Path) -> None:
    text = (package / "design.md").read_text()

    for areas in COVERAGE_GROUPS.values():
        for area in areas:
            assert f"| {area.value} |" in text or area.value in text.split("without a decision")[1]
    assert "| api | API Gateway | overview | rec-api_gateway |" in text
    assert "not needed (flips when:" in text


def test_an_area_without_a_record_is_shown_as_missing(tmp_path: Path) -> None:
    design = make_design()
    design = design.model_copy(
        update={"records": [r for r in design.records if r.layer != CoverageArea.latency]}
    )

    out = write_package(make_state(design=design, manifest=MANIFEST), tmp_path)

    text = (out / "design.md").read_text()
    missing = text.split("### Coverage areas without a decision", 1)[1].split("###", 1)[0]
    assert "latency" in missing


def test_every_fmea_row_and_resilience_test_is_present(package: Path) -> None:
    text = (package / "design.md").read_text()

    assert "| fm-1 | run | dependency_outage |" in text and "**Trigger:** trigger 1" in text
    assert "| fm-2 | run | dependency_outage |" in text and "**Trigger:** trigger 2" in text
    assert "**chaos**" in text and "**restore**" in text
    assert "| th-1 | api | S |" in text and "| ec-1 | empty |" in text
    assert "**Scenario:** empty prompt" in text
    assert "| hallucination | no LLM output |" in text


def test_strategy_covers_approaches_complexity_feasibility_and_managed_vs_oss(
    package: Path,
) -> None:
    text = (package / "design.md").read_text()

    assert "| Build on Vertex | build | build it |" in text
    assert "### Complexity class\n\nmoderate" in text
    assert "### Managed vs OSS comparison" in text
    assert "| feas-1 | pick models | Vendor |" in text


def test_sources_consulted_lists_the_evidence_of_every_record(package: Path) -> None:
    text = (package / "design.md").read_text()
    sources = text[text.index("## 12. Sources consulted") : text.index("## 13. Glossary")]

    for r in make_state()["design"].records:
        assert f"### {r.id}" in sources
    assert sources.count("https://cloud.google.com/run/docs") >= 62
    assert "### Cost estimate" in sources


def test_unverified_evidence_is_called_out_in_notes(tmp_path: Path) -> None:
    unverified = evidence("UNVERIFIED", "price", claim="price of X")
    state = make_state(manifest=MANIFEST)
    design = state["design"]
    design = design.model_copy(
        update={
            "records": [
                design.records[0].model_copy(update={"evidence": [unverified]}),
                *design.records[1:],
            ]
        }
    )

    out = write_package({**state, "design": design}, tmp_path)

    notes = (out / "design.md").read_text().split("## 14. Notes")[1]
    assert f"{UNVERIFIED}: {design.records[0].id}: price of X" in notes
    assert "note from a stage" in notes


def test_decisions_json_holds_every_run_record(package: Path) -> None:
    ids = [r["id"] for r in json.loads((package / "decisions.json").read_text())]

    assert ids[:2] == ["approach-1", "feas-1"]
    assert len(ids) == 2 + len(CoverageArea)


def test_conformance_and_traceability_and_requirement_changes_build(package: Path) -> None:
    conformance = (package / "conformance.md").read_text()
    trace = (package / "traceability.md").read_text()
    changes = (package / "requirement_changes.md").read_text()

    assert "| google-well-architected | 1.0+seed |" in conformance
    assert "| google-well-architected | WA-1 | partial |" in conformance
    assert "| REQ-1 | changed |" in trace
    assert "| REQ-1 | 2 |" in changes and "clarified" in changes


def test_incomplete_package_carries_the_error_and_survives_missing_sections(tmp_path: Path) -> None:
    state = make_state(manifest=MANIFEST, status="incomplete", error="model call ceiling exceeded")
    for key in ("design", "plan", "cost", "approach_record", "feasibility_records", "assessments"):
        state.pop(key)  # type: ignore[misc]

    out = write_package(state, tmp_path)

    text = (out / "design.md").read_text()
    assert "> **INCOMPLETE:** model call ceiling exceeded" in text
    assert "The run ended early: model call ceiling exceeded" in text
    assert "No review board met" in (out / "minutes.md").read_text()
    assert "Planning did not run." in (out / "project_plan.md").read_text()


def test_missing_graphviz_note_reaches_the_design_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    out = write_package(make_state(manifest=MANIFEST), tmp_path)

    assert "Graphviz" in (out / "design.md").read_text().split("## 14. Notes")[1]
    assert (out / "diagrams" / NOTE_FILE).is_file()
    assert "```mermaid" in (out / "design.md").read_text()


@pytest.mark.parametrize("dot", [True, False], ids=["with-graphviz", "without-graphviz"])
def test_a_view_with_a_dangling_edge_still_yields_a_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dot: bool
) -> None:
    if not dot:
        monkeypatch.setattr(shutil, "which", lambda _name: None)
    design = make_design()
    ghost = DiagramEdge(src="user", dst="ghost", label="x")
    broken = [
        v.model_copy(update={"edges": [*v.edges, ghost]}) if v.id == "overview" else v
        for v in design.views
    ]  # fmt: skip
    state = make_state(design=design.model_copy(update={"views": broken}), manifest=MANIFEST)

    out = write_package(state, tmp_path)

    notes = (out / "design.md").read_text().split("## 14. Notes")[1]
    assert "overview: edge" in notes and "'ghost'" in notes
    assert (out / "diagrams" / "overview.mmd").is_file()


def test_a_render_failure_is_noted_and_the_package_is_still_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(view: DiagramView, out: Path, cloud: Cloud) -> list[Path]:
        raise RuntimeError("dot crashed")

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/dot")
    monkeypatch.setattr(render, "_render_one", boom)

    out = write_package(make_state(manifest=MANIFEST), tmp_path)

    notes = (out / "design.md").read_text().split("## 14. Notes")[1]
    assert "overview: not rendered (dot crashed)" in notes
    assert "request: not rendered (dot crashed)" in notes


def test_manifest_is_required_and_written(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        write_package(make_state(), tmp_path)
    out = write_package(make_state(manifest=MANIFEST), tmp_path)
    assert RunManifest.model_validate_json((out / "manifest.json").read_text()) == MANIFEST


def test_export_writes_docx_and_html_but_pdf_only_with_an_engine(package: Path, s) -> None:  # type: ignore[no-untyped-def]
    outputs = export_package(package, s)

    assert [p.name for p in outputs] == ["design.docx", "design.html"]
    assert all(p.stat().st_size > 1000 for p in outputs)
    assert "Generate marketing video" in (package / "design.html").read_text()


def test_export_adds_pdf_when_an_engine_is_configured(
    package: Path,
    s,
    monkeypatch: pytest.MonkeyPatch,  # type: ignore[no-untyped-def]
) -> None:
    calls: list[list[str]] = []
    import pypandoc

    monkeypatch.setattr(
        pypandoc, "convert_file", lambda *a, extra_args, **k: calls.append(extra_args)
    )
    configured = s.model_copy(
        update={"export": s.export.model_copy(update={"pdf_engine": "xelatex"})}
    )

    outputs = export_package(package, configured)

    assert [p.name for p in outputs][-1] == "design.pdf"
    assert "--pdf-engine=xelatex" in calls[-1]
    assert "--toc" not in calls[0] and "--toc" in calls[1]  # docx carries its own contents
    assert any(a.startswith("--reference-doc=") for a in calls[0])


def test_not_needed_record_does_not_break_the_adr_section(package: Path) -> None:
    text = (package / "design.md").read_text()

    assert f"### ADR {rec(CoverageArea.cdn).id}" in text
    assert "- not needed" in text


def test_stack_rows_link_to_their_adr(package: Path) -> None:
    text = (package / "design.md").read_text()
    target = anchor("adr", "rec-api_gateway")
    assert f"[rec-api_gateway](#{target})" in text
    assert f"### ADR rec-api_gateway {{#{target}}}" in text


def test_aws_run_never_falls_back_to_gcp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    real_doc = package_module._Doc

    def spy(state: Any, design: Any, *rest: Any) -> Any:
        seen.append(design.cloud)
        return real_doc(state, design, *rest)

    monkeypatch.setattr(package_module, "_Doc", spy)
    brief = BRIEF.model_copy(update={"named_clouds": ["aws"]})
    state = make_state(manifest=MANIFEST, cloud="aws", brief=brief)
    del state["design"]

    write_package(state, tmp_path / "pkg")

    assert seen == ["aws"]


def test_azure_run_never_falls_back_to_gcp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    real_doc = package_module._Doc

    def spy(state: Any, design: Any, *rest: Any) -> Any:
        seen.append(design.cloud)
        return real_doc(state, design, *rest)

    monkeypatch.setattr(package_module, "_Doc", spy)
    brief = BRIEF.model_copy(update={"named_clouds": ["azure"]})
    state = make_state(manifest=MANIFEST, cloud="azure", brief=brief)
    del state["design"]

    write_package(state, tmp_path / "pkg")

    assert seen == ["azure"]


def test_package_renders_with_the_design_cloud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def spy(views: Any, out: Any, cloud: Cloud) -> list[Path]:
        seen.append(cloud)
        return []

    monkeypatch.setattr(package_module, "render_views", spy)
    state = make_state(manifest=MANIFEST, cloud="aws")
    state["design"] = make_design().model_copy(update={"cloud": "aws"})

    write_package(state, tmp_path / "pkg")

    assert seen == ["aws"]


def test_partial_post_ideation_package_keeps_traceability_and_preliminary_diagrams(
    tmp_path: Path,
) -> None:
    state = make_state(manifest=MANIFEST, status="incomplete", error="feasibility timeout")
    del state["design"]
    out = write_package(state, tmp_path / "pkg")

    trace = (out / "traceability.md").read_text()
    assert "approach-1" in trace
    assert (out / "diagrams" / "overview.mmd").is_file()
    assert (out / "diagrams" / "diagrams.drawio").is_file()
    assert "### Overview" in (out / "design.md").read_text()


def test_implementation_tables_and_unverified_finops_gate_render(tmp_path: Path) -> None:
    design = make_design().model_copy(
        update={
            "api_endpoints": [
                ApiEndpoint(
                    id="ep-1",
                    method="POST",
                    path="/jobs",
                    auth="IAP",
                    request_schema="{image_uri}",
                    response_schema="{job_id}",
                    error_codes=["403"],
                    idempotency="key",
                    rate_limit="30/min",
                )
            ],
            "event_contracts": [
                EventContract(
                    id="ev-1",
                    channel="jobs",
                    producer="api",
                    consumer="worker",
                    payload_schema="{job_id}",
                    dlq="jobs-dlq",
                )
            ],
            "state_transitions": [
                StateTransition(
                    entity="Job", from_state="queued", trigger="pull", to_state="running"
                )
            ],
            "data_stores": [
                DataStoreSpec(
                    id="ds-1",
                    store="Firestore",
                    entity_or_prefix="jobs",
                    keys_and_indexes="id",
                    encryption="CMEK",
                    retention_and_deletion="90d",
                )
            ],
            "iam_bindings": [
                IamBinding(
                    principal="sa-worker", resource="jobs", roles=["roles/pubsub.subscriber"]
                )
            ],
            "slo_targets": [
                SloTarget(id="slo-1", service="api", sli="p95", slo="<5m", alert_threshold=">4m")
            ],
            "verification_cases": [
                VerificationCase(
                    id="vc-1",
                    kind="load",
                    target="api",
                    scenario="500/day",
                    expected_result="p95<5m",
                    requirement_ids=["REQ-1"],
                )
            ],
        }
    )
    unverified_cost = CostEstimate(
        list_price_monthly_usd={"low": 10.0, "expected": 20.0, "peak": 30.0},
        by_record={},
        evidence=[],
        within_budget=None,
    )
    state = make_state(design=design, cost=unverified_cost, manifest=MANIFEST)
    out = write_package(state, tmp_path / "pkg")
    text = (out / "design.md").read_text()

    assert "| ep-1 | POST | `/jobs` |" in text
    assert "| ev-1 | `jobs` | api | worker |" in text
    assert "| Job | queued | pull | running |" in text
    assert "| ds-1 | Firestore | `jobs` |" in text and "**Encryption:** CMEK" in text
    assert "| 1 | `sa-worker` | `jobs` |" in text and "`roles/pubsub.subscriber`" in text
    assert "| slo-1 | api |" in text and "**SLI:** p95" in text
    assert "| vc-1 | load | api |" in text and "**Scenario:** 500/day" in text
    assert "| Gate 7: FinOps & TCO Estimate | CONDITIONAL |" in text
    assert "\\[Assumed at clarification cap\\] one region" in text


def test_implementation_syntax_and_prose_survive_as_literal_text(tmp_path: Path) -> None:
    design = make_design()
    design = design.model_copy(
        update={
            "api_endpoints": [
                ApiEndpoint(
                    id="ep-9", method="GET", path="/v1/<tenant_id>/jobs", auth="OAuth <scope>",
                    request_schema="List<Item>", response_schema="{items: List<Item>}",
                )
            ],
            "records": [
                r.model_copy(update={"why": "Returns *every* `<Item>` for _the_ tenant"})
                if i == 0 else r
                for i, r in enumerate(design.records)
            ],
        }
    )  # fmt: skip
    text = write_package(make_state(design=design, manifest=MANIFEST), tmp_path) / "design.md"
    md = text.read_text()

    assert "`/v1/<tenant_id>/jobs`" in md and "`List<Item>`" in md
    assert "OAuth \\<scope\\>" in md
    assert "Returns \\*every\\* \\`\\<Item\\>\\` for \\_the\\_ tenant" in md
    html = pypandoc.convert_text(md, "html", format="markdown")
    assert "&lt;tenant_id&gt;" in html and "OAuth &lt;scope&gt;" in html


def test_adr_links_resolve_for_ids_with_punctuation(tmp_path: Path) -> None:
    design = make_design()
    odd = design.records[0].model_copy(update={"id": "ADR:01"})
    design = design.model_copy(update={"records": [odd, *design.records[1:]]})
    md = write_package(make_state(design=design, manifest=MANIFEST), tmp_path) / "design.md"
    html = pypandoc.convert_text(md.read_text(), "html", format="markdown")

    target = anchor("adr", "ADR:01")
    assert f'id="{target}"' in html and f'href="#{target}"' in html
