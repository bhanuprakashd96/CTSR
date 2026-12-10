from __future__ import annotations

from collections.abc import Collection
from datetime import date
from typing import Any

from langgraph.store.memory import InMemoryStore

from csa.context import RunContext
from csa.grounding.gcp_models import PublisherModel
from csa.review.critics import (
    CATALOG_SKIPPED_NOTE,
    CRITICS,
    catalog_critic,
    catalog_notes,
    consistency_critic,
    coverage_critic,
    design_services,
    diagram_critic,
    failure_mode_critic,
    grounding_critic,
    implementation_critic,
    profile_critic,
    research_completeness_critic,
    right_sizing_critic,
    right_sizing_defects,
    standards_critic,
    traceability_critic,
)
from csa.schemas.brief import Assumption, RequirementBrief
from csa.schemas.decision import CoverageArea
from csa.schemas.design import AcceptedRisk, CostEstimate, ExceptionApproval
from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView
from csa.schemas.failure import FailureCategory, FailureMode, NotApplicable
from csa.schemas.implementation import (
    ApiEndpoint,
    DataStoreSpec,
    EventContract,
    IamBinding,
    SloTarget,
    VerificationCase,
)
from csa.schemas.manifest import Objection
from csa.schemas.profile import OrgProfile
from csa.standards.conformance import ControlAssessment
from csa.standards.model import Control, StandardsPack
from tests.grounding.conftest import MODEL_PAGE, NOW, RUN_PAGE, evidence, ledger
from tests.review.conftest import MakeCtx, design, in_graph, rec, req

LAUNCH = "https://cloud.google.com/products"
QUOTA = "https://cloud.google.com/run/quotas"
BLOG = "https://medium.com/limits"


async def run_critic(critic: Any, ctx: RunContext, store: InMemoryStore, **state: Any) -> Any:
    return await in_graph(store, lambda st: critic(st, ctx), **state)


def texts(objections: list[Objection]) -> list[str]:
    return [o.text for o in objections]


def full_coverage(skip: str | None = None) -> list[Any]:
    return [
        rec(a.value, a.value, not_needed=True, alternatives=[], why="not in scope",
            flips_when="scope grows")
        for a in CoverageArea
        if a.value != skip
    ]  # fmt: skip


async def test_coverage_critic(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    ctx = make_ctx()
    assert await run_critic(coverage_critic, ctx, store, design=design(*full_coverage())) == []
    got = await run_critic(coverage_critic, ctx, store, design=design(*full_coverage("cdn")))
    assert texts(got) == ["cdn: no decision record and no not_needed record"]
    assert got[0].target == "cdn" and got[0].severity == "must"
    bare = full_coverage("cdn") + [
        rec("cdn", "cdn", not_needed=True, alternatives=[], flips_when="")
    ]
    got = await run_critic(coverage_critic, ctx, store, design=design(*bare))
    assert texts(got) == ["cdn: not_needed record needs a reason and a flip condition"]


async def test_grounding_critic_objects_to_a_medium_only_quota_claim(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    await ledger(store, RUN_PAGE, LAUNCH, QUOTA, BLOG)
    blog = evidence(
        BLOG, "quota", tier="community", author="Ada", published_at=date(2026, 6, 1),
        verification="community_unverified",
    )  # fmt: skip
    base = [evidence(RUN_PAGE), evidence(LAUNCH, "launch_stage")]
    ctx = make_ctx()
    medium_only = design(rec("r1", "api_gateway", evidence=[*base, blog]))
    got = await run_critic(grounding_critic, ctx, store, design=medium_only)
    assert texts(got) == [
        "r1: quota rests only on community sources; confirm it on an official page"
    ]
    assert got[0].record_id == "r1" and got[0].raised_by == "grounding_critic"
    corroborated = design(
        rec("r1", "api_gateway", evidence=[*base, blog, evidence(QUOTA, "quota")])
    )
    assert await run_critic(grounding_critic, ctx, store, design=corroborated) == []


async def test_research_completeness_critic_needs_both_model_pages(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    def model(*surfaces: str) -> Any:
        ev = [evidence(RUN_PAGE), evidence(LAUNCH, "launch_stage")]
        ev += [evidence(MODEL_PAGE, "model", surface=x) for x in surfaces]
        return rec("m1", "models", chosen="gemini-2.5-pro", model_surface="vertex_ai", evidence=ev)

    ctx = make_ctx()
    got = await run_critic(
        research_completeness_critic, ctx, store, design=design(model("vertex_ai"))
    )
    assert texts(got) == ["m1: Google model needs gemini_api model-page evidence"]
    both = design(model("vertex_ai", "gemini_api"))
    assert await run_critic(research_completeness_critic, ctx, store, design=both) == []
    bare = design(rec("r1", "compute_model", evidence=[evidence(RUN_PAGE)]))
    got = await run_critic(research_completeness_critic, ctx, store, design=bare)
    assert texts(got) == ["r1: missing launch_stage evidence"]


class FakeCatalogTools:
    def __init__(self, services: set[str] | None, models: list[PublisherModel] | None) -> None:
        self.services = services
        self.models = models

    async def service_names(self, wanted: Collection[str] = ()) -> set[str] | None:
        return self.services

    async def catalog_models(self, model: str | None = None) -> list[PublisherModel] | None:
        return self.models


def catalog_model(model_id: str, stage: str = "GA") -> PublisherModel:
    return PublisherModel(model_id=model_id, publisher="google", launch_stage=stage,
                          source_url=MODEL_PAGE)  # fmt: skip


async def test_catalog_critic(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    tools = FakeCatalogTools({"cloud run"}, [catalog_model("gemini-1.0-pro", "DEPRECATED"),
                                             catalog_model("gemini-2.5-pro")])  # fmt: skip
    ctx = make_ctx(tools={"gcp": tools})
    ok = design(
        rec("r1", catalog_ids=["Cloud Run"]),
        rec("m1", "models", chosen="gemini-2.5-pro", model_surface="vertex_ai"),
    )
    assert await run_critic(catalog_critic, ctx, store, design=ok) == []
    bad = design(
        rec("r1", catalog_ids=["Cloud Funky"]),
        rec("m1", "models", chosen="gemini-1.0-pro", model_surface="vertex_ai"),
        rec("m2", "models", chosen="gemini-9-ultra", model_surface="vertex_ai"),
    )
    assert texts(await run_critic(catalog_critic, ctx, store, design=bad)) == [
        "r1: catalog id 'Cloud Funky' is not in the GCP billing catalog",
        "m1: model gemini-1.0-pro is DEPRECATED",
        "m2: model 'gemini-9-ultra' is not in the Vertex AI model catalog",
    ]
    unreadable = make_ctx(tools={"gcp": FakeCatalogTools(None, None)})
    assert texts(await run_critic(catalog_critic, unreadable, store, design=bad)) == [
        "r1: the GCP billing catalog could not be read to confirm 'Cloud Funky'",
        "m1: model lifecycle could not be read from the catalog",
        "m2: model lifecycle could not be read from the catalog",
    ]
    assert await run_critic(catalog_critic, make_ctx(), store, design=bad) == []


async def test_gcp_model_rules_unchanged(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    models = [catalog_model("claude-3-opus", "DEPRECATED"), catalog_model("gemini-2.5-pro")]
    third_party = design(
        rec("m1", "models", chosen="claude-3-opus", provider="third_party", vendor="Anthropic",
            model_surface="vertex_ai"),
        rec("m2", "models", chosen="claude-unlisted", provider="third_party", vendor="Anthropic",
            model_surface="vertex_ai"),
    )  # fmt: skip
    ctx = make_ctx(tools={"gcp": FakeCatalogTools(set(), models)})
    assert texts(await run_critic(catalog_critic, ctx, store, design=third_party)) == [
        "m1: model claude-3-opus is DEPRECATED"
    ]
    unreadable = make_ctx(tools={"gcp": FakeCatalogTools(None, None)})
    assert texts(await run_critic(catalog_critic, unreadable, store, design=third_party)) == [
        "m1: model lifecycle could not be read from the catalog",
        "m2: model lifecycle could not be read from the catalog",
    ]


BEDROCK_PAGE = "https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html"


def aws_ctx(make_ctx: MakeCtx, source_maps: dict[str, Any], tools: Any = None) -> RunContext:
    return make_ctx(source_maps=source_maps, tools={"aws": tools} if tools else None)


async def test_aws_model_not_in_bedrock_catalog_is_flagged(
    make_ctx: MakeCtx, store: InMemoryStore, source_maps: dict[str, Any]
) -> None:
    models = [catalog_model("claude-sonnet-4", "ACTIVE"), catalog_model("claude-v2", "LEGACY")]
    ctx = aws_ctx(make_ctx, source_maps, FakeCatalogTools({"amazon s3"}, models))
    records = design(
        rec("s1", catalog_ids=["Amazon S3"], provider="aws"),
        rec("s2", catalog_ids=["Amazon Funky"], provider="aws"),
        rec("m1", "models", chosen="claude-sonnet-4", provider="aws", model_surface="bedrock"),
        rec("m2", "models", chosen="claude-v2", provider="aws", model_surface="bedrock"),
        rec("m3", "models", chosen="nova-ultra", provider="aws", model_surface="bedrock"),
        rec("m4", "models", chosen="gemini-2.5-pro", provider="gcp", model_surface="vertex_ai"),
    ).model_copy(update={"cloud": "aws"})
    got = await run_critic(catalog_critic, ctx, store, design=records, cloud="aws")
    assert texts(got) == [
        "s2: catalog id 'Amazon Funky' is not in the AWS price list",
        "m2: model claude-v2 is LEGACY",
        "m3: model 'nova-ultra' is not in the Bedrock model catalog",
    ]
    unreadable = aws_ctx(make_ctx, source_maps, FakeCatalogTools(None, None))
    got = await run_critic(catalog_critic, unreadable, store, design=records, cloud="aws")
    assert texts(got)[0] == "s1: the AWS price list could not be read to confirm 'Amazon S3'"


FOUNDRY_PAGE = "https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure"


async def test_azure_models_skip_catalog_check_with_note(
    make_ctx: MakeCtx, store: InMemoryStore, source_maps: dict[str, Any]
) -> None:
    ctx = make_ctx(
        source_maps=source_maps, tools={"azure": FakeCatalogTools({"azure functions"}, None)}
    )
    d = design(
        rec("s1", catalog_ids=["Azure Functions"], provider="azure"),
        rec("s2", catalog_ids=["Azure Funky"], provider="azure"),
        rec("m1", "models", chosen="gpt-4.1", provider="azure", model_surface="azure_foundry"),
    ).model_copy(update={"cloud": "azure"})
    got = await run_critic(catalog_critic, ctx, store, design=d, cloud="azure")
    assert texts(got) == ["s2: catalog id 'Azure Funky' is not in the Azure retail price list"]
    notes = await in_graph(store, lambda st: catalog_notes(st, ctx), design=d, cloud="azure")
    assert notes == [CATALOG_SKIPPED_NOTE]
    assert CATALOG_SKIPPED_NOTE == (
        "catalog check skipped: Azure has no model catalog API; "
        "models are checked against the Foundry pages"
    )
    no_models = design(rec("s1", catalog_ids=["Azure Functions"], provider="azure"))
    none = await in_graph(store, lambda st: catalog_notes(st, ctx), design=no_models, cloud="azure")
    assert none == []


class ConfirmingAzureTools:
    """Confirms only the wanted ids it knows; has no model catalog."""

    def __init__(self, known: set[str]) -> None:
        self.known = known
        self.asked: list[Collection[str]] = []

    async def service_names(self, wanted: Collection[str] = ()) -> set[str] | None:
        self.asked.append(list(wanted))
        return {w for w in wanted if w in self.known}

    async def catalog_models(self, model: str | None = None) -> list[PublisherModel] | None:
        raise AssertionError("Azure has no model catalog API")


async def test_azure_catalog_critic_asks_for_its_ids_and_never_reads_a_model_catalog(
    make_ctx: MakeCtx, store: InMemoryStore, source_maps: dict[str, Any]
) -> None:
    azure = ConfirmingAzureTools({"Azure Cosmos DB"})
    ctx = make_ctx(source_maps=source_maps, tools={"azure": azure})
    d = design(
        rec("s1", catalog_ids=["Azure Cosmos DB"], provider="azure"),
        rec("s2", catalog_ids=["Azure Funky"], provider="azure"),
        rec("m1", "models", chosen="gpt-4.1", provider="azure", model_surface="azure_foundry"),
    ).model_copy(update={"cloud": "azure"})
    got = await run_critic(catalog_critic, ctx, store, design=d, cloud="azure")
    assert texts(got) == ["s2: catalog id 'Azure Funky' is not in the Azure retail price list"]
    assert azure.asked == [["Azure Cosmos DB", "Azure Funky"]]


async def test_catalog_notes_are_empty_where_the_cloud_has_a_catalog(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    ctx = make_ctx(tools={"gcp": FakeCatalogTools(set(), [])})
    d = design(rec("m1", "models", chosen="gemini-2.5-pro", model_surface="vertex_ai"))
    assert await in_graph(store, lambda st: catalog_notes(st, ctx), design=d) == []


async def test_research_completeness_critic_needs_the_foundry_page_on_azure(
    make_ctx: MakeCtx, store: InMemoryStore, source_maps: dict[str, Any]
) -> None:
    ctx = make_ctx(source_maps=source_maps)

    def model(url: str) -> Any:
        ev = [evidence(RUN_PAGE), evidence(LAUNCH, "launch_stage"),
              evidence(url, "model", surface="azure_foundry")]  # fmt: skip
        return rec("m1", "models", chosen="gpt-4.1", provider="azure",
                   model_surface="azure_foundry", evidence=ev)  # fmt: skip

    bad = design(model(MODEL_PAGE))
    got = await run_critic(research_completeness_critic, ctx, store, design=bad, cloud="azure")
    assert texts(got) == ["m1: models record must cite the Azure model page (foundry_models)"]
    good = design(model(FOUNDRY_PAGE))
    assert await run_critic(research_completeness_critic, ctx, store, design=good,
                            cloud="azure") == []  # fmt: skip


async def test_aws_critic_uses_the_aws_tools_not_gcp(
    make_ctx: MakeCtx, store: InMemoryStore, source_maps: dict[str, Any]
) -> None:
    ctx = make_ctx(
        source_maps=source_maps,
        tools={"gcp": FakeCatalogTools({"cloud run"}, []), "aws": FakeCatalogTools(set(), [])},
    )
    d = design(rec("s1", catalog_ids=["Cloud Run"], provider="aws"))
    got = await run_critic(catalog_critic, ctx, store, design=d, cloud="aws")
    assert texts(got) == ["s1: catalog id 'Cloud Run' is not in the AWS price list"]


async def test_research_completeness_critic_needs_the_bedrock_page_on_aws(
    make_ctx: MakeCtx, store: InMemoryStore, source_maps: dict[str, Any]
) -> None:
    ctx = aws_ctx(make_ctx, source_maps)

    def model(url: str) -> Any:
        ev = [evidence(RUN_PAGE), evidence(LAUNCH, "launch_stage"),
              evidence(url, "model", surface="bedrock")]  # fmt: skip
        return rec("m1", "models", chosen="claude", provider="aws", model_surface="bedrock",
                   evidence=ev)  # fmt: skip

    bad = design(model(MODEL_PAGE))
    got = await run_critic(research_completeness_critic, ctx, store, design=bad, cloud="aws")
    assert texts(got) == ["m1: models record must cite the AWS model page (bedrock_models)"]
    good = design(model(BEDROCK_PAGE))
    assert await run_critic(research_completeness_critic, ctx, store, design=good,
                            cloud="aws") == []  # fmt: skip


async def test_profile_critic_raises_must_and_respects_exceptions(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    ctx = make_ctx()
    profile = OrgProfile(banned_services=["Cloud SQL"])
    banned = design(rec("r1", "operational_db", chosen="Cloud SQL for PostgreSQL"))
    got = await run_critic(profile_critic, ctx, store, design=banned, profile=profile)
    assert [(o.record_id, o.severity) for o in got] == [("r1", "must")]
    assert got[0].text.startswith("banned_service:Cloud SQL: ")
    exc = ExceptionApproval(id="e", rule="banned_service:Cloud SQL", approver="CTO", reason="ok",
                            at=NOW)  # fmt: skip
    again = await run_critic(
        profile_critic, ctx, store, design=banned, profile=profile, exceptions=[exc]
    )
    assert again == []
    assert await run_critic(profile_critic, ctx, store, design=design(rec("r1"))) == []


def view(vid: str, kind: str, nodes: list[DiagramNode], edges: list[DiagramEdge] = ()) -> Any:  # type: ignore[assignment]
    return DiagramView(id=vid, title=vid, kind=kind, nodes=nodes, edges=list(edges))


def node(nid: str, *record_ids: str, **kw: Any) -> DiagramNode:
    return DiagramNode(id=nid, label=nid, record_ids=list(record_ids), **kw)


def good_views() -> list[DiagramView]:
    return [
        view("ov", "overview", [node("user", external=True), node("api", "r1", expands_to="d1")],
             [DiagramEdge(src="user", dst="api", label="https")]),
        view("d1", "flow", [node("api", "r1"), node("db", "r2")],
             [DiagramEdge(src="api", dst="db", label="sql")]),
    ]  # fmt: skip


async def test_diagram_critic(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    ctx = make_ctx()
    records = (rec("r1"), rec("r2", "operational_db"), rec("r3", "cdn", not_needed=True,
               alternatives=[]))  # fmt: skip
    good = design(*records, views=good_views())
    assert await run_critic(diagram_critic, ctx, store, design=good) == []
    bad_views = [
        view("ov", "overview", [node("api", "r1", expands_to="nowhere"), node("ghost")]),
        view(
            "lost",
            "flow",
            [node("x", "r1"), node("y", "r1")],
            [DiagramEdge(src="x", dst="zz", label="?")],
        ),  # fmt: skip
    ]
    got = texts(
        await run_critic(diagram_critic, ctx, store, design=design(*records, views=bad_views))
    )
    assert got == [
        "r2: record appears in no diagram view",
        "ov/ghost: node maps to no decision record",
        "ov/api: expands_to names unknown view 'nowhere'",
        "ov/api: orphan node (no connection)",
        "ov/ghost: orphan node (no connection)",
        "lost/x->zz: edge names unknown node",
        "lost/y: orphan node (no connection)",
        "lost: view is not reachable from the overview",
    ]
    none = texts(await run_critic(diagram_critic, ctx, store, design=design(rec("r1"))))
    assert none == ["diagram: exactly one overview view is required (found 0)",
                    "r1: record appears in no diagram view"]  # fmt: skip


def fm(fid: str, target: str, kind: str = "component", **kw: Any) -> FailureMode:
    fields: dict[str, Any] = {
        "id": fid, "requirement_ids": ["REQ-1"], "target": target, "target_kind": kind,
        "category": "dependency_outage", "trigger": "t", "likelihood": "low",
        "blast_radius": "b", "detection": "alert", "mitigation": "retry", "recovery": "failover",
        "test": "chaos", "evidence": [],
    }  # fmt: skip
    return FailureMode(**{**fields, **kw})


def all_categories_na(*except_: FailureCategory) -> list[NotApplicable]:
    return [NotApplicable(category=c, reason="n/a") for c in FailureCategory if c not in except_]


async def test_failure_mode_critic(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    ctx = make_ctx()
    complete = design(
        rec("r1"), rec("r2", "operational_db"),
        views=good_views(),
        failure_modes=[fm("F1", "api"), fm("F2", "r2"), fm("F3", "api->db", "connection"),
                       fm("F4", "https", "connection")],
        not_applicable=all_categories_na(FailureCategory.dependency_outage),
    )  # fmt: skip
    assert await run_critic(failure_mode_critic, ctx, store, design=complete) == []
    weak = design(
        rec("r1"), rec("r2", "operational_db"),
        views=good_views(),
        failure_modes=[fm("F1", "api", detection=" ")],
        not_applicable=all_categories_na(FailureCategory.dependency_outage,
                                         FailureCategory.data_loss),
    )  # fmt: skip
    assert texts(await run_critic(failure_mode_critic, ctx, store, design=weak)) == [
        "db: component has no failure mode",
        "user->api: connection has no failure mode",
        "api->db: connection has no failure mode",
        "fmea: category data_loss is neither covered nor marked not applicable",
        "F1: failure mode needs detection",
    ]


async def test_traceability_critic(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    ctx = make_ctx()
    assert await run_critic(traceability_critic, ctx, store, design=design(rec("r1"))) == []
    orphan = design(rec("r1"), rec("r9", requirement_ids=["REQ-404"]))
    got = await run_critic(traceability_critic, ctx, store, design=orphan, requirements=[req()])
    assert texts(got) == ["r9: serves no live requirement"]
    assert got[0].record_id == "r9"


def pack(*controls: Control) -> StandardsPack:
    return StandardsPack(id="ent", name="Enterprise", version="1", pack_build="seed",
                         scope="enterprise", owner_role="ciso", stages=[], controls=list(controls),
                         sources=[])  # fmt: skip


def control(cid: str, severity: str = "should") -> Control:
    return Control(id=cid, title=cid, summary="s", applies_to=[], severity=severity,
                   source_url="https://example.com")  # fmt: skip


async def test_standards_critic(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    library = [pack(control("C1"), control("C2", "must"))]
    ctx = make_ctx(library_for=lambda *_: library)
    met = [
        ControlAssessment(pack_id="ent", control_id="C1", status="met", linked_ids=["r1"]),
        ControlAssessment(pack_id="ent", control_id="C2", status="met", linked_ids=["r1"]),
    ]
    assert await run_critic(standards_critic, ctx, store, assessments=met) == []
    weak = [
        ControlAssessment(pack_id="ent", control_id="C1", status="met"),
        ControlAssessment(pack_id="ent", control_id="C2", status="gap", mitigation="later"),
    ]
    got = await run_critic(standards_critic, ctx, store, assessments=weak)
    assert [(o.text, o.severity) for o in got] == [
        ("ent/C1: met needs the ids of the records, components or tests that satisfy it",
         "should"),
        ("C2: must control assessed as a gap (Enterprise 1)", "must"),
    ]  # fmt: skip
    got = await run_critic(standards_critic, ctx, store, assessments=[])
    assert texts(got) == ["ent/C1: control not assessed", "ent/C2: control not assessed"]
    exc = ExceptionApproval(id="e", rule="C2", approver="CTO", reason="ok", at=NOW)
    got = await run_critic(standards_critic, ctx, store, assessments=weak, exceptions=[exc])
    assert [o.severity for o in got] == ["should"]


async def test_standards_critic_skips_packs_whose_owner_is_inactive(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    ai = StandardsPack(id="ai", name="AI", version="1", pack_build="seed", scope="global",
                       owner_role="ai_ml_lead", stages=[], controls=[control("A1")],
                       sources=[])  # fmt: skip
    ctx = make_ctx(library_for=lambda *_: [pack(control("C1")), ai])
    got = await run_critic(standards_critic, ctx, store, design=design(rec("r1")), assessments=[])
    assert texts(got) == ["ent/C1: control not assessed"]
    model = rec("m1", "agent_framework")
    got = await run_critic(standards_critic, ctx, store, design=design(model), assessments=[])
    assert texts(got) == ["ent/C1: control not assessed", "ai/A1: control not assessed"]


async def test_right_sizing_critic(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    ctx = make_ctx()
    many = design(*(rec(f"r{i}", catalog_ids=[f"Service {i}"]) for i in range(12)))
    got = await run_critic(right_sizing_critic, ctx, store, design=many, complexity="simple")
    assert texts(got) == ["design: 12 services exceed 8 for a simple design"]
    cost = CostEstimate(list_price_monthly_usd={"expected": 5000.0}, by_record={}, evidence=[])
    got = await run_critic(
        right_sizing_critic, ctx, store, design=design(rec("r1")), complexity="simple", cost=cost
    )
    assert texts(got) == ["cost: expected $5,000.00/month exceeds $2,000.00 for a simple design"]
    assert (
        await run_critic(right_sizing_critic, ctx, store, design=many, complexity="complex") == []
    )
    assert await run_critic(right_sizing_critic, ctx, store, design=many) == []


def test_right_sizing_counts_billed_and_third_party_services_not_decisions() -> None:
    one_service = [
        rec(f"cfg{i}", chosen=f"Setting {i} of the web app", catalog_ids=["Azure App Service"])
        for i in range(10)
    ]
    configuration = [rec(f"pol{i}", chosen=f"Policy {i}", catalog_ids=[]) for i in range(10)]
    vendor = rec("v1", chosen="Auth0", provider="third_party", vendor="Okta", catalog_ids=[])
    limits = {"max_services": 2}
    mixed = design(*one_service, *configuration, vendor)
    assert right_sizing_defects(mixed, "simple", limits, None) == []
    third = rec("v2", chosen="Datadog", provider="third_party", vendor="Datadog", catalog_ids=[])
    got = right_sizing_defects(design(*one_service, vendor, third), "simple", limits, None)
    assert got == ["design: 3 services exceed 2 for a simple design"]


def test_one_service_named_with_and_without_its_brand_counts_once() -> None:
    named = [
        rec("a", catalog_ids=["Azure SQL Database"]),
        rec("b", catalog_ids=["SQL Database"]),
        rec("c", catalog_ids=["Amazon S3"]),
        rec("d", catalog_ids=["S3"]),
    ]
    assert len(design_services(design(*named))) == 2


def test_default_critic_panel_lists_every_process_critic() -> None:
    assert [c.__name__ for c in CRITICS] == [
        "coverage_critic", "grounding_critic", "catalog_critic", "research_completeness_critic",
        "profile_critic", "diagram_critic", "failure_mode_critic", "traceability_critic",
        "standards_critic", "right_sizing_critic", "program_consistency_critic",
        "implementation_critic", "consistency_critic", "fact_check_critic",
    ]  # fmt: skip


async def test_implementation_critic_flags_missing_views_contracts_and_tests(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    ctx = make_ctx()
    d = design(
        rec("r-api", "api_gateway"),
        rec("r-q", "messaging_eventing"),
        rec("r-db", "operational_db"),
        rec("r-iam", "authentication"),
        rec("r-slo", "availability_slo"),
        views=good_views(),
    )
    missing = await run_critic(implementation_critic, ctx, store, design=d, requirements=[req()])
    got = texts(missing)
    assert all(o.severity == "must" for o in missing)
    assert "diagram: missing required context view" in got
    assert "diagram: missing required sequence view" in got
    assert "diagram: missing required deployment view" in got
    assert "diagram: missing required security view" in got
    assert "contracts: missing API endpoint specifications (/contracts/apis.json)" in got
    assert "contracts: missing event/queue contracts (/contracts/events.json)" in got
    assert "contracts: missing data store specifications (/contracts/data_models.json)" in got
    assert "contracts: missing IAM permission matrix (/contracts/iam_matrix.json)" in got
    assert "operations: missing SLI/SLO and alert targets (/operations/slos.json)" in got
    assert "quality: missing requirement verification test plan (/quality/test_plan.json)" in got

    complete = d.model_copy(
        update={
            "views": [
                *good_views(),
                view("ctx", "context", [node("u", external=True)]),
                view("seq", "sequence", [node("u", external=True), node("api", "r-api")]),
                view("dep", "deployment", [node("api", "r-api")]),
                view("sec", "security", [node("api", "r-api")]),
            ],
            "api_endpoints": [
                ApiEndpoint(
                    id="ep-1",
                    method="POST",
                    path="/jobs",
                    auth="IAP",
                    request_schema="{}",
                    response_schema="{}",
                )
            ],
            "event_contracts": [
                EventContract(
                    id="ev-1",
                    channel="jobs",
                    producer="api",
                    consumer="worker",
                    payload_schema="{}",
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
                IamBinding(principal="sa-api", resource="jobs", roles=["roles/pubsub.publisher"])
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
    got_complete = await run_critic(
        implementation_critic, ctx, store, design=complete, requirements=[req()]
    )
    assert got_complete == []


async def test_consistency_critic_detects_budget_ga_and_missing_facts_contradictions(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    ctx = make_ctx()
    unverified_ga = rec(
        "m1",
        "compute_model",
        launch_stage="ga",
        evidence=[evidence("UNVERIFIED", "launch_stage", claim="unverified GA")],
    )
    over_budget = CostEstimate(
        list_price_monthly_usd={"expected": 5000.0},
        by_record={},
        evidence=[],
        within_budget=False,
    )
    unpriced = CostEstimate(
        list_price_monthly_usd={"expected": 100.0},
        by_record={},
        evidence=[],
        within_budget=None,
    )
    brief_missing = RequirementBrief(
        goal="g",
        functional=[],
        non_functional={},
        assumptions=[Assumption(text="a", critical=False)],
        missing_critical=["Hard ceiling?"],
        named_clouds=[],
        named_products=[],
        usage_volumes={},
    )
    got = texts(
        await run_critic(
            consistency_critic,
            ctx,
            store,
            design=design(unverified_ga),
            cost=over_budget,
            brief=brief_missing,
        )
    )
    assert len(got) == 3
    assert any("exceeds budget without an accepted overrun" in d for d in got)
    assert any("launch_stage='ga' while launch_stage evidence is unverified" in d for d in got)
    assert any("critical missing facts remain unresolved: Hard ceiling?" in d for d in got)

    unpriced_got = texts(
        await run_critic(consistency_critic, ctx, store, design=design(), cost=unpriced)
    )
    assert unpriced_got == [
        "cost: budget compliance is UNVERIFIED because one or more services lack verified pricing"
    ]
    accepted = AcceptedRisk(
        id="risk:budget", text="accepted", owner="cfo", source="budget", record_ids=[]
    )
    assert (
        await run_critic(
            consistency_critic,
            ctx,
            store,
            design=design(),
            cost=over_budget,
            accepted_risks=[accepted],
        )
        == []
    )


async def test_catalog_critic_does_not_match_model_id_prefix_substring(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    models = [catalog_model("gpt-4o", "DEPRECATED"), catalog_model("gpt-4o-mini", "ACTIVE")]
    ctx = make_ctx(tools={"gcp": FakeCatalogTools(set(), models)})
    ok = design(rec("m1", "models", chosen="gpt-4o-mini", model_surface="vertex_ai"))
    assert await run_critic(catalog_critic, ctx, store, design=ok) == []
    deprecated = design(rec("m1", "models", chosen="gpt-4o", model_surface="vertex_ai"))
    assert texts(await run_critic(catalog_critic, ctx, store, design=deprecated)) == [
        "m1: model gpt-4o is DEPRECATED"
    ]
