from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore

from csa.grounding.fetch import FetchedPage, html_to_text
from csa.review.fact_check import (
    QUOTE_MAX_CHARS,
    ClaimVerdict,
    FactCheckOutput,
    claim_numbers,
    fact_check_critic,
    fact_check_md,
    fact_check_review,
    is_factual,
    known_figures,
    prose_defects,
    quote_defects,
)
from csa.schemas.design import CostEstimate
from tests.grounding.conftest import RUN_PAGE, evidence
from tests.review.conftest import MakeCtx, ReviewRunner, design, in_graph, rec

QUOTAS = "https://cloud.google.com/run/quotas"
BILLING = "https://cloudbilling.googleapis.com/v1/services/abc/skus"
PAGE = (
    "Cloud Run quotas\n\nMaximum   concurrent requests per instance: 1,000.\n"
    "Requests time out after 60 minutes. The SLA is 99.95%."
)
QUOTE = "Maximum concurrent requests per instance: 1,000"


def page(text: str = PAGE, url: str = QUOTAS) -> FetchedPage:
    return FetchedPage(url=url, text=text, sha256="x", retrieved_at=datetime.now(UTC))


class FakePages:
    def __init__(self, pages: dict[str, FetchedPage | None], hosts: frozenset[str] = frozenset()):
        self.pages = pages
        self.reads: list[str] = []
        self.credentialed_hosts = hosts

    async def refetch(self, url: str) -> FetchedPage | None:
        self.reads.append(url)
        return self.pages.get(url)


def ev(claim: str, quote: str | None = None, url: str = QUOTAS, **kw: Any) -> Any:
    return evidence(url, kw.pop("kind", "quota"), claim=claim, quote=quote, **kw)


@pytest.mark.parametrize(
    ("claim", "factual"),
    [
        ("Cloud Run allows 1000 concurrent requests", True),
        ("Cloud Run is generally available", True),
        ("AlloyDB is in preview", True),
        ("the SLA covers the service", True),
        ("retires on June 30, 2026", True),
        ("Cloud Run is a managed container service", False),
        ("uses the Cloud Run v2 API in us-central1 with gpt-4o", False),
    ],
)
def test_is_factual(claim: str, factual: bool) -> None:
    assert is_factual(claim) is factual


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("1,000 requests, 99.95% SLA, $0.40 per million", {"1000", "99.95", "0.4"}),
        ("10GB and 500ms", {"10", "500"}),
        ("Python 3.11.4", {"3.11.4"}),
        ("gpt-4o in us-central1 on Standard_D4s_v5", set()),
        ("retires 2026-06-30", {"date:2026-06-30"}),
        ("retires June 30, 2026", {"date:2026-06-30"}),
        ("retires 30 Jun 2026", {"date:2026-06-30"}),
        ("from March 2027", {"date:2027-03"}),
    ],
)
def test_claim_numbers_are_canonical(text: str, numbers: set[str]) -> None:
    assert claim_numbers(text) == numbers


def test_a_quote_on_the_page_holding_the_claims_numbers_passes() -> None:
    assert quote_defects("r1", ev("max 1,000 concurrent requests", QUOTE), PAGE) == []
    assert quote_defects("r1", ev("Python 3.11", "Supports Python 3.11.4"), None) == []
    assert quote_defects("r1", ev("costs $0.40", "costs $0.4 per hour"), None) == []
    dated = ev("retires 2026-06-30", "Retirement date: June 30, 2026", kind="model")
    assert quote_defects("r1", dated, None) == []


def test_quote_defects_name_every_failure() -> None:
    assert quote_defects("r1", ev("max 1000 requests"), PAGE) == [
        f"r1: factual claim 'max 1000 requests' cites {QUOTAS} without a verbatim quote"
    ]
    planted = ev("max 5,000 requests", QUOTE)
    assert quote_defects("r1", planted, PAGE) == [
        f"r1: numbers 5000 in claim 'max 5,000 requests' are not in the quote from {QUOTAS}"
    ]
    assert quote_defects("r1", ev("SLA is 99.99%", "The SLA is 99.99%."), PAGE) == [
        f"r1: quote not found on {QUOTAS}: 'The SLA is 99.99%.'"
    ]
    long = ev("max 1000", "1000 " + "x" * QUOTE_MAX_CHARS)
    assert "over 500 characters" in quote_defects("r1", long, None)[0]


def test_a_quote_matches_page_text_split_around_inline_markup() -> None:
    text = html_to_text("<p>Use the <code>quota</code>. Max is <b>1,000</b>.</p>")
    assert quote_defects("r1", ev("max 1,000", "Max is 1,000."), text) == []


def test_kind_and_api_hosts_decide_what_needs_a_quote() -> None:
    assert quote_defects("r1", ev("a managed container service", kind="docs"), None) == []
    assert quote_defects("r1", evidence("UNVERIFIED", claim="max 1000"), None) == []
    assert quote_defects("r1", ev("vCPU $0.000024", url=BILLING, kind="price"), None) == []
    assert quote_defects("r1", ev("regions list", kind="region"), None) != []


def test_prose_defects_flag_unsourced_prices_and_percentages() -> None:
    r = rec("r1", why="Costs $350/month and gives a 99.99% SLA", how="p95 under 200 ms",
            evidence=[ev("SLA 99.95%", "The SLA is 99.95%.")])  # fmt: skip
    assert prose_defects(r, set()) == [
        "r1: '$350' in why has no evidence",
        "r1: '99.99%' in why has no evidence",
    ]
    assert prose_defects(r, {"350", "99.99"}) == []


def test_prose_matches_cost_floats_within_rounding() -> None:
    state: Any = {"cost": CostEstimate.model_validate(
        {"list_price_monthly_usd": {"total": 1239.87}, "by_record": {"r1": {"compute": 350.5}},
         "evidence": []}
    )}  # fmt: skip
    known = known_figures(state)
    r = rec("r1", why="about $1,240/month, of which $350.50 is compute; 5% headroom")
    assert prose_defects(r, known) == ["r1: '5%' in why has no evidence"]


async def run(ctx: Any, store: InMemoryStore, d: Any) -> Any:
    return await in_graph(store, lambda st: fact_check_critic(st, ctx), design=d)


async def test_critic_catches_a_planted_wrong_number(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    ctx = make_ctx(tools={"gcp": FakePages({QUOTAS: page()})})
    got = await run(ctx, store, design(rec("r1", evidence=[ev("max 5000", QUOTE)])))
    assert [(o.severity, o.raised_by) for o in got] == [("must", "fact_checker")]
    assert "5000" in got[0].text


async def test_critic_catches_a_quote_the_page_does_not_hold(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    ctx = make_ctx(tools={"gcp": FakePages({QUOTAS: page()})})
    invented = design(rec("r1", evidence=[ev("SLA 99.99%", "The SLA is 99.99%.")]))
    got = await run(ctx, store, invented)
    assert [o.text for o in got] == [f"r1: quote not found on {QUOTAS}: 'The SLA is 99.99%.'"]


async def test_critic_reads_each_page_once_across_records_and_rounds(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    tools = FakePages({QUOTAS: page()})
    ctx = make_ctx(tools={"gcp": tools})
    d = design(
        rec("r1", evidence=[ev("1000 max", QUOTE)]), rec("r2", evidence=[ev("1000 max", QUOTE)])
    )
    assert await run(ctx, store, d) == []
    assert await run(ctx, store, d) == []
    assert tools.reads == [QUOTAS]


async def test_an_unreadable_page_is_a_should_and_retried(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    tools = FakePages({})
    ctx = make_ctx(tools={"gcp": tools})
    d = design(rec("r1", evidence=[ev("1000 max", QUOTE)]))
    got = await run(ctx, store, d)
    assert [(o.severity, o.text) for o in got] == [
        ("should", f"r1: {QUOTAS} could not be re-read to confirm '1000 max'")
    ]
    await run(ctx, store, d)
    assert tools.reads == [QUOTAS, QUOTAS]


async def test_critic_skips_credentialed_api_evidence(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    tools = FakePages({}, hosts=frozenset({"pricing.example.com"}))
    api = ev("vCPU $0.000024", url="https://pricing.example.com/skus", kind="price")
    got = await run(make_ctx(tools={"gcp": tools}), store, design(rec("r1", evidence=[api])))
    assert got == [] and tools.reads == []


async def test_critic_without_page_tools_reports_the_skipped_reads(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    got = await run(make_ctx(), store, design(rec("r1", evidence=[ev("1000 max", QUOTE)])))
    assert [(o.severity, o.target, o.text) for o in got] == [
        ("should", "fact_checker", "cited pages were not re-read: no page tools")
    ]


async def test_critic_and_review_tolerate_a_missing_design(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    ctx = make_ctx()
    assert await in_graph(store, lambda st: fact_check_critic(st, ctx), design=None) == []
    assert fact_check_md({}).startswith("# Fact check")  # type: ignore[typeddict-item]


async def review(make_ctx: MakeCtx, store: InMemoryStore, *outputs: FactCheckOutput) -> Any:
    runner = ReviewRunner({"fact_checker": list(outputs)})
    ctx = make_ctx(runner)
    d = design(rec("r1", evidence=[ev("1000 max", QUOTE), evidence(RUN_PAGE, claim="managed")]))
    got = await in_graph(store, lambda st: fact_check_review(st, ctx), design=d)
    return got, runner


def verdict(kind: str, reason: str = "") -> FactCheckOutput:
    return FactCheckOutput(verdicts=[ClaimVerdict(id="r1#0", verdict=kind, reason=reason)])  # type: ignore[arg-type]


async def test_review_objects_to_anything_but_supported(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    got, runner = await review(make_ctx, store, verdict("contradicted", "page says 1,000"))
    assert [(o.severity, o.record_id) for o in got] == [("must", "r1")]
    assert "contradicted" in got[0].text and got[0].text.endswith("page says 1,000")
    assert "1000 max" in runner.calls[0][2] and "managed" not in runner.calls[0][2]


async def test_review_ids_stay_stable_when_only_the_reason_changes(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    first, _ = await review(make_ctx, store, verdict("partial", "one wording"))
    second, _ = await review(make_ctx, InMemoryStore(), verdict("partial", "another wording"))
    assert first[0].id == second[0].id and first[0].text != second[0].text


async def test_review_keeps_the_worst_verdict(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    both = FactCheckOutput(verdicts=[
        ClaimVerdict(id="r1#0", verdict="contradicted", reason="x"),
        ClaimVerdict(id="r1#0", verdict="supported", reason=""),
    ])  # fmt: skip
    got, _ = await review(make_ctx, store, both)
    assert "contradicted" in got[0].text


async def test_review_passes_supported_and_flags_missing_verdicts(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    ok, _ = await review(make_ctx, store, verdict("supported"))
    assert ok == []
    missing, _ = await review(make_ctx, InMemoryStore(), FactCheckOutput())
    assert [o.text for o in missing] == ["r1: the fact checker gave no verdict on '1000 max'"]


async def test_review_batches_claims(make_ctx: MakeCtx, store: InMemoryStore) -> None:
    runner = ReviewRunner()
    ctx = make_ctx(runner)
    many = [ev(f"{n} max", f"Maximum {n}") for n in range(30)]
    d = design(rec("r1", evidence=many))
    await in_graph(store, lambda st: fact_check_review(st, ctx), design=d)
    assert len(runner.calls) == 2


async def test_review_skips_the_model_when_nothing_qualifies(
    make_ctx: MakeCtx, store: InMemoryStore
) -> None:
    runner = ReviewRunner()
    ctx = make_ctx(runner)
    d = design(rec("r1", evidence=[ev("1000 max"), ev("max 5000", QUOTE)]))
    assert await in_graph(store, lambda st: fact_check_review(st, ctx), design=d) == []
    assert runner.calls == []


def test_fact_check_md_lists_every_factual_claim_and_its_finding() -> None:
    from csa.review.critics import make_objection

    state: Any = {
        "design": design(rec("r1", evidence=[ev("1000 max", QUOTE), ev("5000 max")])),
        "objections": [make_objection("fact_checker", "r1: bad", record_id="r1", severity="must")],
    }
    md = fact_check_md(state)
    assert "| r1 | 1000 max |" in md and QUOTE in md and "5000 max" in md
    assert "- r1: bad" in md
    clean: Any = {"design": design(rec("r1", evidence=[ev("1000 max", QUOTE)]))}
    assert "No fact-check findings." in fact_check_md(clean)
