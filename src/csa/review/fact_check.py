"""The strict fact checker. Every factual claim (a number, date, price, limit, SLA, version,
region or launch stage) cited to a fetched page must carry a verbatim quote; the critic requires
the claim's numbers and dates in the quote and re-reads each cited page to find the quote on it,
and a separate model pass rules whether each quote entails its claim. A finding the design can
fix is a `must` objection, which the arbiter cannot overrule; a page that cannot be re-read is a
`should`, since revising the design cannot cure a network failure. API results (billing and
model catalogs) are exempt: they are tool output, ledgered by hash, not prose to quote."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from langgraph.config import get_store

from csa.context import RunContext
from csa.graph.state import DesignState, design_cloud
from csa.grounding.fetch import FetchedPage
from csa.grounding.gcp_backend import GcpBackend
from csa.hooks.policy import host_allowed
from csa.runtime.stage_cache import cached_run
from csa.schemas.base import Frozen
from csa.schemas.decision import UNVERIFIED, DecisionRecord, Evidence
from csa.schemas.manifest import Objection

FACT_CHECKER = "fact_checker"
QUOTE_MAX_CHARS = 500
FACT_KINDS = frozenset(
    {"price", "quota", "sla", "launch_stage", "region", "model", "release_notes"}
)
KNOWN_API_HOSTS = GcpBackend.credentialed_hosts
PROSE_FIELDS = ("why", "how", "cost_impact", "flips_when")
PAGE_READS = 8
VERDICT_BATCH = 25
PROSE_TOLERANCE = Decimal("0.01")
Severity = Literal["must", "should"]
VERDICT_RANK = {"supported": 0, "partial": 1, "unsupported": 2, "contradicted": 3}

_STAGE_WORDS = re.compile(
    r"\b(?:ga|generally available|preview|beta|deprecated|retire[ds]?|retirement"
    r"|end[- ]of[- ](?:life|support)|eol|sla)\b",
    re.IGNORECASE,
)
# A number not glued to a preceding identifier: "1,000", "99.95", "3.11.4", "10" in "10GB";
# never the digits of "gpt-4o", "us-central1", "v2" or "Standard_D4s_v5".
_NUMBER = re.compile(r"(?<![\w.\-])\d+(?:[.,]\d+)*")
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MDY_DATE = re.compile(rf"\b{_MONTH}\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.IGNORECASE)
_DMY_DATE = re.compile(rf"\b(\d{{1,2}})\s+{_MONTH},?\s+(\d{{4}})\b", re.IGNORECASE)
_MY_DATE = re.compile(rf"\b{_MONTH}\s+(\d{{4}})\b", re.IGNORECASE)
_CURRENCY = r"(?:USD|EUR|GBP)"
_AMOUNT = r"\d(?:[\d,]*\d)?(?:\.\d+)?"
_PROSE_FACT = re.compile(rf"(?:[$€£]\s?|\b{_CURRENCY}\s?){_AMOUNT}|{_AMOUNT}\s?(?:%|{_CURRENCY}\b)")
_FOLD = str.maketrans({" ": " ", "​": "", "­": "", "…": "...",
                       "’": "'", "‘": "'", "“": '"', "”": '"',
                       "–": "-", "—": "-"})  # fmt: skip


class ClaimVerdict(Frozen):
    id: str
    verdict: Literal["supported", "partial", "unsupported", "contradicted"]
    reason: str


class FactCheckOutput(Frozen):
    verdicts: list[ClaimVerdict] = []


def _month(name: str) -> int:
    return _MONTHS.index(name[:3].lower()) + 1


def _dates(text: str) -> tuple[set[str], str]:
    """Dates in `text` as `date:YYYY-MM[-DD]` tokens, and the text with them removed, so a date
    written "2026-06-30" and one written "June 30, 2026" compare equal."""
    found: set[str] = set()

    def take(token: str) -> str:
        found.add(token)
        return " "

    text = _ISO_DATE.sub(lambda m: take(f"date:{m[1]}-{m[2]}-{m[3]}"), text)
    text = _MDY_DATE.sub(lambda m: take(f"date:{m[3]}-{_month(m[1]):02}-{int(m[2]):02}"), text)
    text = _DMY_DATE.sub(lambda m: take(f"date:{m[3]}-{_month(m[2]):02}-{int(m[1]):02}"), text)
    text = _MY_DATE.sub(lambda m: take(f"date:{m[2]}-{_month(m[1]):02}"), text)
    return found, text


def _canonical(token: str) -> str:
    """A number with thousand separators and trailing zeros removed ("1,200.0" -> "1200");
    a dotted version ("3.11.4") is kept as written."""
    plain = re.sub(r",(?=\d{3}(?!\d))", "", token)
    try:
        return format(Decimal(plain).normalize(), "f")
    except InvalidOperation:
        return plain


def claim_numbers(text: str) -> set[str]:
    """The dates and numbers in `text`, canonicalised."""
    dates, rest = _dates(text)
    return dates | {_canonical(n) for n in _NUMBER.findall(rest)}


def _covered(token: str, pool: set[str]) -> bool:
    """`token` is in `pool`, or is a version prefix of one ("3.11" of "3.11.4"), or a month of
    one of its dates."""
    return token in pool or any(
        p.startswith(f"{token}.") or p.startswith(f"{token}-") for p in pool
    )


def is_factual(claim: str) -> bool:
    """True when the claim states a number, date or launch stage a page must confirm."""
    return bool(_NUMBER.search(claim) or _STAGE_WORDS.search(claim) or _dates(claim)[0])


def squash(text: str) -> str:
    """Lower case, typographic characters folded, and every whitespace removed: page text
    extracted from HTML puts line breaks around inline tags, which a copied quote does not."""
    return "".join(text.translate(_FOLD).lower().split())


def needs_quote(evidence: Evidence, api_hosts: frozenset[str] = KNOWN_API_HOSTS) -> bool:
    url = str(evidence.source_url)
    return (
        url != UNVERIFIED
        and not host_allowed(url, api_hosts)
        and (evidence.kind in FACT_KINDS or is_factual(evidence.claim))
    )


def quote_defects(
    rid: str,
    evidence: Evidence,
    page_text: str | None = None,
    *,
    api_hosts: frozenset[str] = KNOWN_API_HOSTS,
) -> list[str]:
    """Why `evidence` does not stand: no quote, an over-long quote, a claim number or date the
    quote does not state, or (given `page_text`) a quote not on the page. Empty when it stands
    or needs no quote."""
    if not needs_quote(evidence, api_hosts):
        return []
    url, claim, quote = str(evidence.source_url), evidence.claim, evidence.quote
    if not quote:
        return [f"{rid}: factual claim '{claim}' cites {url} without a verbatim quote"]
    if len(quote) > QUOTE_MAX_CHARS:
        return [f"{rid}: the quote for '{claim}' is over {QUOTE_MAX_CHARS} characters"]
    stated = claim_numbers(quote)
    missing = sorted(n for n in claim_numbers(claim) if not _covered(n, stated))
    if missing:
        return [
            f"{rid}: numbers {', '.join(missing)} in claim '{claim}' are not in the quote "
            f"from {url}"
        ]
    if page_text is not None and squash(quote) not in squash(page_text):
        return [f"{rid}: quote not found on {url}: '{quote}'"]
    return []


def _near(token: str, sourced: Iterable[str], tolerance: Decimal) -> bool:
    if token in sourced:
        return True
    try:
        value = Decimal(token)
    except InvalidOperation:
        return False
    for s in sourced:
        try:
            other = Decimal(s)
        except InvalidOperation:
            continue
        if other and abs(value - other) <= abs(other) * tolerance:
            return True
    return False


def prose_defects(record: DecisionRecord, known: set[str]) -> list[str]:
    """Prices and percentages in the record's prose that neither its evidence nor `known` (the
    figures of the brief and cost estimate) states. A money amount may be rounded within 1%; a
    percentage, usually an SLA or a discount, must match exactly."""
    sourced = known | {
        n for e in record.evidence for n in claim_numbers(f"{e.claim} {e.quote or ''}")
    }
    return [
        f"{record.id}: '{token.strip()}' in {field} has no evidence"
        for field in PROSE_FIELDS
        for token in _PROSE_FACT.findall(getattr(record, field) or "")
        if not all(
            _near(n, sourced, Decimal(0) if "%" in token else PROSE_TOLERANCE)
            for n in claim_numbers(token)
        )
    ]


def _figures(value: Any) -> Iterator[str]:
    """Canonical figures of a dumped model: numeric values, and the prices and percentages in
    its strings. Identifiers such as "REQ-1" contribute nothing."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int | float):
        yield _canonical(str(value))
    elif isinstance(value, str):
        for token in _PROSE_FACT.findall(value):
            yield from claim_numbers(token)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _figures(v)
    elif isinstance(value, list):
        for v in value:
            yield from _figures(v)


def known_figures(state: DesignState) -> set[str]:
    found = (state.get("brief"), state.get("cost"))
    return {f for part in found if part is not None for f in _figures(part.model_dump(mode="json"))}


def _active(state: DesignState) -> list[DecisionRecord]:
    design = state.get("design")
    return [r for r in design.records if not r.not_needed] if design else []


def _objection(
    text: str, *, record_id: str | None = None, severity: Severity = "must", detail: str = ""
) -> Objection:
    """An objection whose id hashes `text` alone, so a free-form `detail` (a model's reason)
    does not give the same concern a new id each round."""
    from csa.review.critics import make_objection

    target = None if record_id else FACT_CHECKER
    base = make_objection(FACT_CHECKER, text, record_id=record_id, target=target, severity=severity)
    return base.model_copy(update={"text": f"{text}: {detail}"}) if detail else base


def _api_hosts(tools: Any) -> frozenset[str]:
    return frozenset(getattr(tools, "credentialed_hosts", None) or ()) | KNOWN_API_HOSTS


def _check_key(url: str, quote: str) -> str:
    return hashlib.sha256(f"{url}\n{squash(quote)}".encode()).hexdigest()


async def _read_pages(urls: Iterable[str], refetch: Any) -> dict[str, FetchedPage | None]:
    gate = asyncio.Semaphore(PAGE_READS)

    async def one(url: str) -> tuple[str, FetchedPage | None]:
        async with gate:
            return url, await refetch(url)

    return dict(await asyncio.gather(*(one(u) for u in dict.fromkeys(urls))))


async def _page_findings(
    state: DesignState, quoted: list[tuple[DecisionRecord, Evidence]], refetch: Any
) -> list[Objection]:
    """Find each quote on its re-read page. A verified (url, quote) pair is remembered for the
    project, so later debate rounds only read pages for new quotes."""
    store, ns = get_store(), (FACT_CHECKER, state["org_id"], state["project_id"])
    todo = []
    for r, e in quoted:
        key = _check_key(str(e.source_url), e.quote or "")
        if await store.aget(ns, key) is None:
            todo.append((r, e, key))
    pages = await _read_pages((str(e.source_url) for _, e, _ in todo), refetch)
    found: list[Objection] = []
    for r, e, key in todo:
        url = str(e.source_url)
        page = pages[url]
        if page is None:
            text = f"{r.id}: {url} could not be re-read to confirm '{e.claim}'"
            found.append(_objection(text, record_id=r.id, severity="should"))
            continue
        defects = quote_defects(r.id, e, page.text, api_hosts=frozenset())
        found += [_objection(d, record_id=r.id) for d in defects]
        if not defects:
            await store.aput(ns, key, {"url": url}, index=False)
    return found


async def fact_check_critic(state: DesignState, ctx: RunContext) -> list[Objection]:
    """Mechanical checks: quotes present, short, holding the claim's numbers and dates, and found
    on the re-read page; no unsourced price or percentage in record prose. Without page tools
    the page reads are skipped and that is itself reported."""
    tools = ctx.tools.get(design_cloud(state)) if ctx.tools else None
    refetch = getattr(tools, "refetch", None)
    api_hosts = _api_hosts(tools)
    known = known_figures(state)
    found: list[Objection] = []
    quoted: list[tuple[DecisionRecord, Evidence]] = []
    for r in _active(state):
        for e in r.evidence:
            defects = quote_defects(r.id, e, api_hosts=api_hosts)
            found += [_objection(d, record_id=r.id) for d in defects]
            if not defects and e.quote and needs_quote(e, api_hosts):
                quoted.append((r, e))
        found += [_objection(d, record_id=r.id) for d in prose_defects(r, known)]
    if quoted and refetch is None:
        found.append(_objection("cited pages were not re-read: no page tools", severity="should"))
    elif quoted:
        found += await _page_findings(state, quoted, refetch)
    return list({o.id: o for o in found}.values())


def _pairs(
    state: DesignState, api_hosts: frozenset[str]
) -> list[tuple[str, DecisionRecord, Evidence]]:
    """Quoted factual claims that pass the mechanical checks, with stable ids."""
    return [
        (f"{r.id}#{i}", r, e)
        for r in _active(state)
        for i, e in enumerate(r.evidence)
        if e.quote and needs_quote(e, api_hosts) and not quote_defects(r.id, e, api_hosts=api_hosts)
    ]


async def _verdicts(
    state: DesignState, ctx: RunContext, batch: int, items: list[dict[str, Any]]
) -> list[ClaimVerdict]:
    user = f"## Claims to check\n{json.dumps(items, separators=(',', ':'))}"
    system = str(ctx.prompts.get(FACT_CHECKER).text)
    out: FactCheckOutput = await cached_run(
        ctx,
        FACT_CHECKER,
        unit_key=f"fact_check:r{state.get('debate_round', 0)}:b{batch}",
        project_id=state["project_id"],
        org_id=state["org_id"],
        system=system,
        user=user,
        schema=FactCheckOutput,
        run_fn=lambda: ctx.runner.run(FACT_CHECKER, system=system, user=user,
                                      schema=FactCheckOutput),
    )  # fmt: skip
    return list(out.verdicts)


Pair = tuple[str, DecisionRecord, Evidence]


def claim_items(state: DesignState, ctx: RunContext) -> tuple[list[Pair], list[dict[str, str]]]:
    """The quoted claims the model must judge, and the same as prompt items."""
    tools = ctx.tools.get(design_cloud(state)) if ctx.tools else None
    pairs = _pairs(state, _api_hosts(tools))
    items = [{"id": pid, "claim": e.claim, "quote": e.quote or "", "url": str(e.source_url)}
             for pid, _, e in pairs]  # fmt: skip
    return pairs, items


def verdict_objections(pairs: Sequence[Pair], verdicts: Iterable[ClaimVerdict]) -> list[Objection]:
    """Any verdict but `supported`, and any claim left without a verdict, is a `must`
    objection; when a claim gets several verdicts the worst stands."""
    worst: dict[str, ClaimVerdict] = {}
    for v in verdicts:
        held = worst.get(v.id)
        if held is None or VERDICT_RANK[v.verdict] > VERDICT_RANK[held.verdict]:
            worst[v.id] = v
    found: list[Objection] = []
    for pid, r, e in pairs:
        ruled = worst.get(pid)
        if ruled is None:
            found.append(_objection(f"{r.id}: the fact checker gave no verdict on '{e.claim}'",
                                    record_id=r.id))  # fmt: skip
        elif ruled.verdict != "supported":
            text = f"{r.id}: claim '{e.claim}' is {ruled.verdict} by its quote from {e.source_url}"
            found.append(_objection(text, record_id=r.id, detail=ruled.reason))
    return found


async def fact_check_review(state: DesignState, ctx: RunContext) -> list[Objection]:
    """The model pass, in batches: does each quote entail its claim exactly (see
    `verdict_objections`). No model call when nothing qualifies."""
    pairs, items = claim_items(state, ctx)
    batches = await asyncio.gather(
        *(
            _verdicts(state, ctx, start // VERDICT_BATCH, items[start : start + VERDICT_BATCH])
            for start in range(0, len(items), VERDICT_BATCH)
        )
    )
    return verdict_objections(pairs, [v for batch in batches for v in batch])


def _cell(text: str) -> str:
    return " ".join(text.replace("|", "\\|").split())


def fact_check_md(state: DesignState) -> str:
    """Every factual claim with its source, quote and retrieval date, then the fact checker's
    findings."""
    rows = [
        f"| {r.id} | {_cell(e.claim)} | {_cell(str(e.source_url))} | "
        f"{_cell(e.quote or '(none)')} | {e.retrieved_at.date().isoformat()} |"
        for r in _active(state)
        for e in r.evidence
        if needs_quote(e)
    ]
    findings = [o.text for o in state.get("objections") or [] if o.raised_by == FACT_CHECKER]
    lines = ["# Fact check", "", "| Record | Claim | Source | Quote | Retrieved |",
             "|---|---|---|---|---|", *rows, "", "## Findings", ""]  # fmt: skip
    lines += [f"- {f}" for f in findings] or ["No fact-check findings."]
    return "\n".join(lines) + "\n"
