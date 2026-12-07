"""Cost review: tiered monthly cost of the design with discounts, a six-pillar review and, when
the expected cost exceeds the budget, the budget conflict the budget gate pauses on."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, get_args

from pydantic import Field

from csa.context import RunContext
from csa.graph.state import DesignState, effective_profile
from csa.schemas.base import Frozen
from csa.schemas.decision import UNVERIFIED, CoverageArea, Evidence
from csa.schemas.design import CloudDesign, CostEstimate, PillarFinding
from csa.stages.grounded import as_notes, run_grounded

COST_ROLE = "finops"
PILLAR_ROLE = "solution_architect"
STAGE = "cost_review"
EXPECTED = "expected"
WILDCARD = "*"
DRIVER_SHARE = 0.8
PILLARS: tuple[str, ...] = get_args(PillarFinding.model_fields["pillar"].annotation)


class CostLine(Frozen):
    """One record's monthly USD by tier at list price; `monthly_usd=None` means no price could
    be verified."""

    record_id: str
    service: str
    monthly_usd: dict[str, float] | None
    assumption: str
    evidence: list[Evidence] = []


class CostOutput(Frozen):
    lines: list[CostLine]


class PillarOutput(Frozen):
    findings: list[PillarFinding] = Field(min_length=1)


class CheapestOption(Frozen):
    description: str
    expected_monthly_usd: float | None = None


def apply_discounts(
    list_prices: Mapping[str, float], discounts: Mapping[str, float]
) -> dict[str, float]:
    """Each service's price less its discount rate (a fraction); a service key beats `"*"`."""
    rates = {key.casefold(): rate for key, rate in discounts.items()}
    if bad := [k for k, r in rates.items() if not 0 <= r <= 1]:
        raise ValueError(f"discount rate for {bad} must be between 0 and 1")
    fallback = rates.get(WILDCARD, 0.0)
    return {
        service: price * (1 - rates.get(service.casefold(), fallback))
        for service, price in list_prices.items()
    }


def _line_defects(out: CostOutput, design: CloudDesign, tiers: tuple[str, ...]) -> list[str]:
    known = {r.id for r in design.records}
    ids = [ln.record_id for ln in out.lines]
    found = [f"{i}: not a design record" for i in dict.fromkeys(ids) if i not in known]
    found += [f"{i}: more than one cost line" for i in dict.fromkeys(ids) if ids.count(i) > 1]
    found += [
        f"{r.id}: no cost line (use 0 for every tier when it costs nothing)"
        for r in design.records
        if not r.not_needed and r.id not in ids
    ]
    for ln in out.lines:
        if ln.monthly_usd is None:
            continue
        if set(ln.monthly_usd) != set(tiers):
            found.append(f"{ln.record_id}: tiers must be exactly {list(tiers)}")
        if any(v < 0 for v in ln.monthly_usd.values()):
            found.append(f"{ln.record_id}: negative cost")
        if all(e.kind != "price" for e in ln.evidence):
            found.append(f"{ln.record_id}: priced without price evidence")
    return found


def _pillar_defects(out: PillarOutput, design: CloudDesign) -> list[str]:
    known = {r.id for r in design.records}
    found = [
        f"{p}: pillar has no finding" for p in PILLARS if all(f.pillar != p for f in out.findings)
    ]
    found += [
        f"{i}: not a design record (pillar finding)"
        for i in dict.fromkeys(i for f in out.findings for i in f.record_ids)
        if i not in known
    ]
    return found


def _unverified(line: CostLine, now: datetime) -> Evidence:
    return Evidence(
        claim=f"price of {line.service} for {line.record_id}: {UNVERIFIED}",
        source_url=UNVERIFIED,
        retrieved_at=now,
        kind="price",
    )


def build_estimate(
    lines: list[CostLine],
    tiers: tuple[str, ...],
    discounts: Mapping[str, float],
    budget: float | None,
) -> CostEstimate:
    """Tier totals at list and discounted prices, per record per tier, and the budget verdict.
    Lines without a verified price are left out of the totals and carry `UNVERIFIED` evidence."""
    priced = [(ln, ln.monthly_usd) for ln in lines if ln.monthly_usd is not None]
    unpriced = [ln for ln in lines if ln.monthly_usd is None]
    listed = {t: round(sum(usd[t] for _, usd in priced), 2) for t in tiers}
    discounted: dict[str, float] | None = None
    if discounts:
        discounted = {}
        for t in tiers:
            by_service: dict[str, float] = defaultdict(float)
            for ln, usd in priced:
                by_service[ln.service] += usd[t]
            discounted[t] = round(sum(apply_discounts(by_service, discounts).values()), 2)
    expected = (discounted or listed)[EXPECTED]
    within: bool | None = None
    if budget is not None and (expected > budget or not unpriced):
        within = expected <= budget
    now = datetime.now(UTC)
    return CostEstimate(
        list_price_monthly_usd=listed,
        discounted_monthly_usd=discounted,
        by_record={ln.record_id: {t: usd[t] for t in tiers} for ln, usd in priced},
        evidence=[e for ln, _ in priced for e in ln.evidence]
        + [_unverified(ln, now) for ln in unpriced],
        within_budget=within,
    )


def expected_monthly_usd(cost: CostEstimate) -> float:
    return (cost.discounted_monthly_usd or cost.list_price_monthly_usd)[EXPECTED]


def cost_driving_areas(cost: CostEstimate, design: CloudDesign) -> list[CoverageArea]:
    """Layers of the records whose expected-tier cost, highest first, adds up to at least
    `DRIVER_SHARE` of the total."""
    layer_of = {r.id: r.layer for r in design.records}
    ranked = sorted(
        (
            (rid, tiers[EXPECTED])
            for rid, tiers in cost.by_record.items()
            if rid in layer_of and EXPECTED in tiers
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    target = DRIVER_SHARE * sum(amount for _, amount in ranked)
    areas: list[CoverageArea] = []
    running = 0.0
    for rid, amount in ranked:
        if running + 1e-9 >= target:
            break
        running += amount
        if (layer := layer_of[rid]) is not None and layer not in areas:
            areas.append(layer)
    return areas


def _records_json(design: CloudDesign) -> list[dict[str, Any]]:
    keys = (
        "id",
        "layer",
        "chosen",
        "provider",
        "vendor",
        "launch_stage",
        "cost_impact",
        "not_needed",
    )
    return [r.model_dump(mode="json", include=set(keys)) for r in design.records]


def _cost_prompt(state: DesignState, tiers: tuple[str, ...]) -> str:
    profile = effective_profile(state)
    request = {
        "tiers": list(tiers),
        "usage_volumes": state["brief"].usage_volumes,
        "non_functional": state["brief"].non_functional,
        "approved_regions": profile.approved_regions,
    }
    return (
        f"## Pricing request\n{json.dumps(request, separators=(',', ':'))}\n\n"
        f"## Design records\n{json.dumps(_records_json(state['design']), separators=(',', ':'))}"
    )


def _pillar_prompt(state: DesignState, cost: CostEstimate, budget: float | None) -> str:
    summary = {
        "list_price_monthly_usd": cost.list_price_monthly_usd,
        "discounted_monthly_usd": cost.discounted_monthly_usd,
        "by_record": cost.by_record,
        "unverified_prices": [e.claim for e in cost.evidence if e.source_url == UNVERIFIED],
        "budget_monthly_usd": budget,
        "within_budget": cost.within_budget,
    }
    records = json.dumps(_records_json(state["design"]), separators=(",", ":"))
    estimate = json.dumps(summary, separators=(",", ":"))
    return f"## Design records\n{records}\n\n## Cost estimate\n{estimate}"


def _cheapest_prompt(cost: CostEstimate, budget: float, gap: float) -> str:
    by_rec = json.dumps(cost.by_record, separators=(",", ":"))
    return (
        f"The expected monthly cost is ${expected_monthly_usd(cost):,.2f} against a budget of "
        f"${budget:,.2f}, a gap of ${gap:,.2f}.\n\n"
        "Give the cheapest viable variant of this design.\n\n"
        f"## Cost by record (list price, USD per month)\n{by_rec}"
    )


def _accepts_overrun(decision: dict[str, Any] | None, gap: float) -> bool:
    return (
        decision is not None
        and decision.get("action") == "accept_overrun"
        and decision.get("accepted_gap_usd", 0.0) >= gap
    )


async def cost_review_node(state: DesignState, *, ctx: RunContext) -> dict[str, Any]:
    design = state["design"]
    tiers = ctx.settings.cost.tiers
    profile = effective_profile(state)
    budget = profile.budget_monthly_usd

    priced, cost_left = await run_grounded(
        ctx, state, role=COST_ROLE, user=_cost_prompt(state, tiers), schema=CostOutput,
        records_of=lambda _: [], extra_defects=lambda o: _line_defects(o, design, tiers),
    )  # fmt: skip
    cost = build_estimate(priced.lines, tiers, profile.discounts, budget)
    reviewed, pillar_left = await run_grounded(
        ctx, state, role=PILLAR_ROLE, user=_pillar_prompt(state, cost, budget), schema=PillarOutput,
        records_of=lambda _: [], extra_defects=lambda o: _pillar_defects(o, design),
    )  # fmt: skip

    update: dict[str, Any] = {
        "cost": cost,
        "pillar_review": reviewed.findings,
        "budget_conflict": None,
    }
    if budget is not None:
        gap = round(expected_monthly_usd(cost) - budget, 2)
        if gap > 0 and not _accepts_overrun(state.get("budget_decision"), gap):
            cheapest, _ = await run_grounded(
                ctx, state, role=COST_ROLE, user=_cheapest_prompt(cost, budget, gap),
                schema=CheapestOption, records_of=lambda _: [], extra_defects=lambda _: [],
            )  # fmt: skip
            update["budget_conflict"] = {
                "gap_usd": gap,
                "cheapest_option": cheapest.model_dump(),
            }
    notes = as_notes(STAGE, [*cost_left, *pillar_left])
    notes += [
        f"{STAGE}: price UNVERIFIED for {ln.record_id} ({ln.service}): {ln.assumption}"
        for ln in priced.lines
        if ln.monthly_usd is None
    ]
    if fresh := [n for n in notes if n not in state.get("stage_notes", [])]:
        update["stage_notes"] = fresh
    return update
