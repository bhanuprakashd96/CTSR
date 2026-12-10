from __future__ import annotations

import re
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from langchain_core.tools import tool

from csa.config import Settings
from csa.context import build_context
from csa.deliverables.diagram_agent import (
    DiagrammerOutput,
    generate_design_diagrams,
    is_valid_drawio_xml,
)
from csa.deliverables.diagram_planner import (
    DiagramPlan,
    DiagramZone,
    PlannedDiagram,
    fallback_diagram_plan,
    plan_diagrams,
)
from csa.deliverables.diagram_views import fallback_views_from_plan, interactions
from csa.deliverables.drawio import to_drawio
from csa.deliverables.layout import MAX_LABEL_CHARS, readability_defects
from csa.deliverables.package import write_package
from csa.prompts import PromptRegistry
from csa.review.critics import ORPHAN, diagram_defects
from csa.schemas.decision import CoverageArea, DecisionRecord
from csa.schemas.design import CloudDesign
from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView, is_navigation
from csa.schemas.failure import Threat
from csa.schemas.implementation import (
    ApiEndpoint,
    DataStoreSpec,
    EventContract,
    IamBinding,
)
from csa.skills.registry import SkillRegistry
from tests.deliverables.conftest import MANIFEST, ORG, PROJECT, rec
from tests.fakes import FakeAgentRunner


def _rich_gcp_design() -> CloudDesign:
    areas = [
        (CoverageArea.waf_ddos, "Cloud Armor WAF"),
        (CoverageArea.api_gateway, "Cloud Endpoints / Apigee"),
        (CoverageArea.authentication, "Identity Platform OIDC"),
        (CoverageArea.authorization, "IAM & RBAC"),
        (CoverageArea.encryption, "Cloud KMS (CMEK)"),
        (CoverageArea.networking, "Shared VPC + Private Service Connect"),
        (CoverageArea.compute_model, "Cloud Run"),
        (CoverageArea.models, "Gemini 2.5 Pro via Vertex AI"),
        (CoverageArea.vector_db, "Vertex AI Vector Search"),
        (CoverageArea.operational_db, "Cloud SQL for PostgreSQL"),
        (CoverageArea.messaging_eventing, "Cloud Pub/Sub"),
        (CoverageArea.monitoring, "Cloud Monitoring & Logging"),
    ]
    records: list[DecisionRecord] = []
    for idx, (area, chosen) in enumerate(areas, 1):
        records.append(rec(area, id=f"R-{idx:02d}", chosen=chosen))
    return CloudDesign(
        cloud="gcp",
        records=records,
        api_endpoints=[
            ApiEndpoint(
                id="API-01",
                method="POST",
                path="/v1/chat",
                auth="OIDC Bearer JWT",
                request_schema="query:str",
                response_schema="answer:str,citations:list",
                error_codes=["401", "429"],
                idempotency="Idempotency-Key header",
                rate_limit="100 req/min/user",
                record_ids=["R-02", "R-07"],
                requirement_ids=["R-1"],
            )
        ],
        event_contracts=[
            EventContract(
                id="EV-01",
                channel="projects/p/topics/ingest-docs",
                producer="cloud-run-api",
                consumer="index-worker",
                payload_schema="doc_id:str,uri:str",
                ordering_key="doc_id",
                retry_policy="exponential backoff max 5",
                dlq="projects/p/topics/ingest-dlq",
                record_ids=["R-11"],
                requirement_ids=["R-1"],
            )
        ],
        data_stores=[
            DataStoreSpec(
                id="DS-01",
                store="Cloud SQL PostgreSQL",
                entity_or_prefix="sessions,messages",
                keys_and_indexes="PRIMARY KEY (id), INDEX (user_id)",
                encryption="CMEK Cloud KMS",
                retention_and_deletion="90d retention, hard delete",
                record_ids=["R-10"],
                requirement_ids=["R-1"],
            )
        ],
        iam_bindings=[
            IamBinding(
                principal="sa-api@p.iam.gserviceaccount.com",
                resource="projects/p/topics/ingest-docs",
                roles=["roles/pubsub.publisher"],
                condition="resource.name.startsWith('projects/p/')",
                trust_boundary="Compute -> Messaging",
                record_ids=["R-04", "R-11"],
            )
        ],
        threats=[
            Threat(
                id="T-01",
                target="Edge Ingress",
                stride="S",
                description="Forged JWT",
                mitigation="Verify OIDC signature via Identity Platform",
                record_ids=["R-03"],
            )
        ],
    )


def test_fallback_diagram_plan_and_views_satisfy_all_c4_invariants(s: Settings) -> None:
    design = _rich_gcp_design()
    plan = fallback_diagram_plan(design, max_views=6)
    kinds = [d.kind for d in plan.diagrams]
    assert kinds[0] == "overview"
    assert {"context", "deployment", "security", "sequence", "flow"} <= set(kinds)

    ctx = build_context(s, runner=None)
    import asyncio

    result = asyncio.run(generate_design_diagrams(ctx, design))
    defects = diagram_defects(design.model_copy(update={"views": result.views}))
    assert all(d.endswith(ORPHAN) for d in defects)
    reported = {g.split(":", 1)[0] for g in result.gaps}
    assert {d.split(":", 1)[0] for d in defects} <= reported
    stated = {h.label for h in interactions(design).hops}
    for view in result.views:
        for edge in view.edges:
            label = edge.label.split(". ", 1)[1] if view.kind == "sequence" else edge.label
            label = re.sub(r" \(\+\d+ more\)$", "", label)
            assert label in stated, (view.id, edge)
    sequence = next(v for v in result.views if v.kind == "sequence")
    assert {"R-02", "R-07"} <= {r for n in sequence.nodes for r in n.record_ids}
    assert is_valid_drawio_xml(result.drawio_xml)
    # Grouped views emit swimlane containers in Draw.io XML
    pages = ET.fromstring(result.drawio_xml).findall("diagram")
    assert pages[0].get("id") == "overview"
    assert any("swimlane" in (c.get("style") or "") for c in pages[0].iter("mxCell"))


def test_fallback_drawio_layout_has_no_overlaps_or_hidden_text(s: Settings) -> None:
    import asyncio

    ctx = build_context(s, runner=None)
    result = asyncio.run(generate_design_diagrams(ctx, _rich_gcp_design()))
    defects = readability_defects(result.views, result.drawio_xml)
    layout = [d for d in defects if "overlap" in d or "overflows" in d or "runs through" in d]
    assert layout == []


async def test_diagram_planner_and_drawio_mcp_agent_pipeline(s: Settings, tmp_path: Path) -> None:
    s = s.model_copy(update={"diagramming": s.diagramming.model_copy(update={"use_agent": True})})
    design = _rich_gcp_design()
    plan = DiagramPlan(
        rationale="Two-tier plan with overview and request sequence.",
        diagrams=[
            PlannedDiagram(
                id="overview",
                title="Solution Overview",
                kind="overview",
                c4_level="L2",
                purpose="Core tiers",
                zones=[DiagramZone(name="Compute", record_ids=[r.id for r in design.records])],
                record_ids=[r.id for r in design.records],
                expands_to=["sequence"],
            ),
            PlannedDiagram(
                id="sequence",
                title="Chat Flow Sequence",
                kind="sequence",
                purpose="Request path",
                layout_direction="TB",
                record_ids=["R-02", "R-07", "R-08"],
            ),
        ],
    )

    @tool
    def search_shapes(query: str) -> str:
        """Fake @drawio/mcp shape search."""
        return f"shape={query}"

    @tool
    def create_drawio_file(path: str, content: str) -> str:
        """Fake @drawio/mcp create_drawio_file."""
        return f"wrote {path}"

    custom_xml = (
        '<mxfile host="drawio-mcp">'
        '<diagram id="overview" name="Solution Overview"><mxGraphModel><root>'
        '<mxCell id="0"/><mxCell id="1" parent="0"/>'
        "</root></mxGraphModel></diagram>"
        '<diagram id="sequence" name="Chat Flow Sequence"><mxGraphModel><root>'
        '<mxCell id="0"/><mxCell id="1" parent="0"/>'
        "</root></mxGraphModel></diagram>"
        "</mxfile>"
    )
    views = [
        DiagramView(
            id="overview",
            title="Solution Overview",
            kind="overview",
            c4_level="L2",
            nodes=[
                DiagramNode(id="usr", label="User", record_ids=[], external=True, group="Users"),
                DiagramNode(
                    id="core",
                    label="Cloud Run",
                    record_ids=[r.id for r in design.records],
                    expands_to="sequence",
                    group="Compute",
                ),
            ],
            edges=[DiagramEdge(src="usr", dst="core", label="HTTPS", protocol="https")],
        ),
        DiagramView(
            id="sequence",
            title="Chat Flow Sequence",
            kind="sequence",
            direction="TB",
            nodes=[
                DiagramNode(id="usr", label="User", record_ids=[], external=True),
                DiagramNode(id="gw", label="API Gateway", record_ids=["R-02"]),
                DiagramNode(id="run", label="Cloud Run", record_ids=["R-07"]),
            ],
            edges=[
                DiagramEdge(src="usr", dst="gw", label="1. POST /v1/chat", protocol="https"),
                DiagramEdge(src="gw", dst="run", label="2. Invoke Gemini", protocol="grpc"),
            ],
        ),
    ]
    runner = FakeAgentRunner(
        {
            "diagram_planner": [plan, plan],
            "diagrammer": [DiagrammerOutput(views=views, drawio_xml=custom_xml)],
        }
    )
    ctx = build_context(
        s,
        runner=runner,
        skills=SkillRegistry(s),
        prompts=PromptRegistry(),
        drawio_mcp_tools=(search_shapes, create_drawio_file),
    )
    planned = await plan_diagrams(ctx, design)
    assert [d.id for d in planned.diagrams] == ["overview", "sequence"]

    result = await generate_design_diagrams(
        ctx, design, state={"project_id": PROJECT, "org_id": ORG}
    )
    assert result.used_mcp is False  # its empty pages do not show the views
    assert result.drawio_xml == to_drawio(result.views)
    assert any("draw.io file from the diagram agent not used" in g for g in result.gaps)
    assert diagram_defects(design.model_copy(update={"views": result.views})) == []
    # Verify MCP tools were exposed to diagrammer agent
    diagrammer_call = next(c for c in runner.calls if c[0] == "diagrammer")
    assert {"search_shapes", "create_drawio_file"} <= set(diagrammer_call[4])


@pytest.mark.skipif(shutil.which("dot") is None, reason="graphviz not installed")
def test_rendered_multi_tier_diagrams_and_drawio_output(s: Settings, tmp_path: Path) -> None:
    design = _rich_gcp_design()
    plan = fallback_diagram_plan(design, max_views=6)
    assert len(plan.diagrams) >= 4
    ctx = build_context(s, runner=None)
    import asyncio

    result = asyncio.run(generate_design_diagrams(ctx, design))
    enriched = design.model_copy(
        update={
            "views": result.views,
            "drawio_xml": result.drawio_xml,
        }
    )
    pkg_dir = write_package(
        {
            "org_id": ORG,
            "project_id": PROJECT,
            "design": enriched,
            "manifest": MANIFEST,
            "requirements": [],
        },
        tmp_path / "pkg",
    )
    diagrams_dir = pkg_dir / "diagrams"
    assert (diagrams_dir / "diagrams.drawio").is_file()
    assert (diagrams_dir / "overview.png").stat().st_size > 1000
    assert (diagrams_dir / "sequence.png").stat().st_size > 1000
    assert 'xmlns="http://www.w3.org/2000/svg"' in (diagrams_dir / "sequence.svg").read_text()
    drawio_pages = {
        p.get("id")
        for p in ET.fromstring((diagrams_dir / "diagrams.drawio").read_text()).findall("diagram")
    }
    assert drawio_pages == {v.id for v in result.views}


def test_views_off_the_approved_plan_are_reported() -> None:
    from csa.deliverables.diagram_agent import plan_mismatches

    plan = fallback_diagram_plan(_rich_gcp_design(), max_views=6)
    views = [
        DiagramView(id=d.id, title=d.title, kind=d.kind, nodes=[], edges=[]) for d in plan.diagrams
    ]
    assert plan_mismatches(plan, views) == []
    missing = plan_mismatches(plan, views[:-1])
    assert missing == [f"planned view {plan.diagrams[-1].id} ({plan.diagrams[-1].kind}) is missing"]
    extra = DiagramView(id="extra", title="x", kind="flow", nodes=[], edges=[])
    assert plan_mismatches(plan, [*views, extra]) == ["view extra is not in the plan"]


def test_smart_mode_draws_diagrams_without_model_calls(s: Settings) -> None:
    import asyncio

    runner = FakeAgentRunner({})
    ctx = build_context(s, runner=runner)
    assert s.diagramming.use_agent is False
    result = asyncio.run(generate_design_diagrams(ctx, _rich_gcp_design()))
    assert result.views and is_valid_drawio_xml(result.drawio_xml)
    assert runner.calls == []


def _service_design() -> CloudDesign:
    long = "Single pilot environment only (no separate dev, staging or prod), reviewed quarterly"
    records = [
        rec(CoverageArea.compute_model, id="compute-1", chosen="Azure App Service (B1 Linux)",
            catalog_ids=["Azure App Service"]),
        rec(CoverageArea.ci_cd, id="cicd-1", chosen="GitHub Actions zip deploy to App Service",
            catalog_ids=["Azure App Service"]),
        rec(CoverageArea.operational_db, id="db-1", chosen="Azure SQL Database serverless",
            catalog_ids=["SQL Database"]),
        rec(CoverageArea.environments, id="env-1", chosen=long),
        rec(CoverageArea.tagging_cost_governance, id="tag-1", chosen="Mandatory resource tags"),
        rec(CoverageArea.runbooks, id="runbook-1", chosen="Markdown runbooks in the repo"),
    ]  # fmt: skip
    endpoint = ApiEndpoint(
        id="API-01", method="GET", path="/items", auth="Entra ID", request_schema="-",
        response_schema="items:list", error_codes=["401"], idempotency="n/a",
        rate_limit="n/a", record_ids=["compute-1", "db-1"], requirement_ids=["R-1"],
    )  # fmt: skip
    return CloudDesign(cloud="azure", records=records, api_endpoints=[endpoint])


def test_views_draw_one_box_per_service_and_keep_practices_on_the_platform() -> None:
    design = _service_design()
    plan = fallback_diagram_plan(design, max_views=6)
    views, _ = fallback_views_from_plan(plan, design)
    practices = {"env-1", "tag-1", "runbook-1"}
    structural = [v for v in views if v.kind not in ("context", "sequence")]
    assert structural and all(
        not set(n.record_ids) & practices for v in structural for n in v.nodes
    )
    overview = next(v for v in views if v.kind == "overview")
    app = [n for n in overview.nodes if "compute-1" in n.record_ids and not is_navigation(n)]
    assert len(app) == 1 and "cicd-1" in app[0].record_ids
    context = next(v for v in views if v.kind == "context")
    assert practices <= {r for n in context.nodes for r in n.record_ids}
    drawn = design.model_copy(update={"views": views})
    assert not [d for d in diagram_defects(drawn) if "appears in no diagram view" in d]
    assert all(len(n.label) <= MAX_LABEL_CHARS for v in views for n in v.nodes)


def test_drawn_view_defects_name_the_targets_the_drawn_views_still_need() -> None:
    from csa.cloud.collector import FMEA
    from csa.cloud.design_agent import drawn_view_defects
    from csa.schemas.failure import FailureMode

    design = _service_design()
    gaps = drawn_view_defects(design, max_views=6)
    assert f"{FMEA}: add a component failure mode with target `compute-1`" in gaps
    assert f"{FMEA}: add a connection failure mode with target `client->compute-1`" in gaps
    assert not any("runbook-1" in g or "tag-1" in g for g in gaps)  # practices are not drawn
    covered = [
        FailureMode(
            id=f"FM-{i}",
            requirement_ids=["R-1"],
            target=target,
            target_kind=kind,  # type: ignore[arg-type]
            category="dependency_outage",
            trigger="t",
            likelihood="low",
            blast_radius="b",
            detection="d",
            mitigation="m",
            recovery="r",
            test="t",
            evidence=[],
        )  # fmt: skip
        for i, (kind, target) in enumerate(
            (g.split(" failure mode")[0].rsplit(" ", 1)[1], g.split("`")[1])
            for g in gaps
            if "failure mode with target" in g
        )
    ]
    left = drawn_view_defects(design.model_copy(update={"failure_modes": covered}), 6)
    assert left and all("category" in g for g in left)


def test_stated_links_connect_components_outside_any_api_path() -> None:
    from csa.cloud.collector import LINKS
    from csa.cloud.design_agent import drawn_view_defects
    from csa.schemas.implementation import ComponentLink

    design = _service_design()
    cicd = rec(CoverageArea.ci_cd, id="cicd-1", chosen="GitHub Actions", provider="third_party",
               vendor="GitHub", catalog_ids=[])  # fmt: skip
    records = [cicd if r.id == "cicd-1" else r for r in design.records]
    base = design.model_copy(update={"records": records})
    orphan = f"{LINKS}: drawn component `cicd-1` has no stated connection"
    assert any(g.startswith(orphan) for g in drawn_view_defects(base, max_views=6))
    link = ComponentLink(src="cicd-1", dst="compute-1", purpose="deploys the app")
    linked = base.model_copy(update={"links": [link]})
    views, _ = fallback_views_from_plan(fallback_diagram_plan(linked), linked)
    overview = next(v for v in views if v.kind == "overview")
    ends = {(e.src, e.dst): e.label for e in overview.edges}
    records = {n.id: n.record_ids for n in overview.nodes}
    assert any(
        "cicd-1" in records[s] and "compute-1" in records[d] and label == "deploys the app"
        for (s, d), label in ends.items()
    )
    assert not any(g.startswith(orphan) for g in drawn_view_defects(linked, max_views=6))


def test_a_view_draws_the_component_its_records_connect_to_from_outside_it() -> None:
    from csa.schemas.implementation import ComponentLink

    design = _service_design()
    kv = rec(CoverageArea.secrets, id="kv-1", chosen="Azure Key Vault", catalog_ids=["Key Vault"])
    link = ComponentLink(src="compute-1", dst="kv-1", purpose="reads secrets")
    linked = design.model_copy(update={"records": [*design.records, kv], "links": [link]})
    plan = DiagramPlan(
        rationale="r",
        diagrams=[
            PlannedDiagram(id="overview", title="o", kind="overview", purpose="p",
                           record_ids=[r.id for r in linked.records]),
            PlannedDiagram(id="security", title="s", kind="security", purpose="p",
                           record_ids=["kv-1"]),
        ],
    )  # fmt: skip
    views, _ = fallback_views_from_plan(plan, linked)
    security = next(v for v in views if v.id == "security")
    defects = diagram_defects(linked.model_copy(update={"views": views}))
    assert not [d for d in defects if d.startswith("security/") and ORPHAN in d]
    drawn = {rid for n in security.nodes for rid in n.record_ids}
    assert {"kv-1", "compute-1"} <= drawn and security.edges


def test_an_architecture_view_draws_one_connector_per_pair_of_boxes() -> None:
    design = _service_design()
    second = design.api_endpoints[0].model_copy(update={"id": "API-02", "path": "/orders"})
    busy = design.model_copy(update={"api_endpoints": [*design.api_endpoints, second]})
    views, _ = fallback_views_from_plan(fallback_diagram_plan(busy), busy)
    overview = next(v for v in views if v.kind == "overview")
    pairs = [frozenset((e.src, e.dst)) for e in overview.edges]
    assert len(pairs) == len(set(pairs))
    assert any(e.label == "GET /items (+1 more)" for e in overview.edges)
    sequence = [v for v in views if v.kind == "sequence"]
    assert all(len(v.edges) > len({frozenset((e.src, e.dst)) for e in v.edges}) for v in sequence)


def test_drawn_view_defects_name_failure_categories_left_uncovered() -> None:
    from csa.cloud.collector import FMEA
    from csa.cloud.design_agent import drawn_view_defects

    gaps = drawn_view_defects(_service_design(), max_views=6)
    assert f"{FMEA}: category credential_leak is neither covered nor marked not applicable" in gaps


def test_drawn_view_defects_name_interactions_that_cite_unknown_records() -> None:
    from csa.cloud.collector import APIS
    from csa.cloud.design_agent import drawn_view_defects

    design = _service_design()
    stale = design.api_endpoints[0].model_copy(update={"record_ids": ["compute-1", "db-old"]})
    gaps = drawn_view_defects(design.model_copy(update={"api_endpoints": [stale]}), max_views=6)
    assert f"{APIS}: API-01 names unknown record db-old" in gaps
