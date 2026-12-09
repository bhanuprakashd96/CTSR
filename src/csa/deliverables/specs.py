"""Implementation specifications of the design package (APIs, events, data, IAM, SLOs, tests,
failure modes). Each list is a short summary table followed by one labelled block per entry, so
no table is wider than a page can show; implementation syntax is written as code."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

from csa.deliverables.markdown import NONE, Md, anchor, code, fields, link, lit, table
from csa.schemas.design import CloudDesign
from csa.schemas.failure import ResilienceTest

Entry = tuple[str, Sequence[tuple[str, object]]]


def record_links(record_ids: Iterable[str]) -> Md:
    """Links to the ADRs of `record_ids`."""
    return Md(", ".join(link(rid, anchor("adr", rid)) for rid in record_ids))


def entries(
    summary_headers: Sequence[str],
    summary: Iterable[Sequence[object]],
    details: Iterable[Entry],
) -> str:
    """A summary table, then each entry's details as labelled lines under its id."""
    rows = list(summary)
    if not rows:
        return NONE
    blocks = [f"**{lit(ident)}**\n\n{fields(pairs)}" for ident, pairs in details]
    return "\n\n".join([table(summary_headers, rows), *blocks])


def api_spec(design: CloudDesign) -> str:
    eps = design.api_endpoints
    return entries(
        ["Id", "Method", "Path", "Auth"],
        ([e.id, e.method, code(e.path), e.auth] for e in eps),
        (
            (
                e.id,
                [
                    ("Request", code(e.request_schema)),
                    ("Response", code(e.response_schema)),
                    ("Errors", ", ".join(e.error_codes)),
                    ("Idempotency", e.idempotency),
                    ("Rate limit", e.rate_limit),
                    ("Request path", record_links(e.record_ids)),
                ],
            )
            for e in eps
        ),
    )


def events_spec(design: CloudDesign) -> str:
    evs = design.event_contracts
    return entries(
        ["Id", "Channel", "Producer", "Consumer"],
        ([e.id, code(e.channel), e.producer, e.consumer] for e in evs),
        (
            (
                e.id,
                [
                    ("Payload", code(e.payload_schema)),
                    ("Ordering key", code(e.ordering_key)),
                    ("Retry", e.retry_policy),
                    ("Dead-letter", code(e.dlq)),
                    ("Channel record", record_links(e.record_ids)),
                ],
            )
            for e in evs
        ),
    )


def state_machine_spec(design: CloudDesign) -> str:
    return table(
        ["Entity", "From", "Trigger", "To", "Guard"],
        (
            [s.entity, s.from_state, s.trigger, s.to_state, s.guard]
            for s in design.state_transitions
        ),
    )


def data_stores_spec(design: CloudDesign) -> str:
    stores = design.data_stores
    return entries(
        ["Id", "Store", "Entity / prefix"],
        ([d.id, d.store, code(d.entity_or_prefix)] for d in stores),
        (
            (
                d.id,
                [
                    ("Keys and indexes", code(d.keys_and_indexes)),
                    ("Encryption", d.encryption),
                    ("Retention and deletion", d.retention_and_deletion),
                ],
            )
            for d in stores
        ),
    )


def iam_spec(design: CloudDesign) -> str:
    bindings = design.iam_bindings
    return entries(
        ["#", "Principal", "Resource"],
        ([i, code(b.principal), code(b.resource)] for i, b in enumerate(bindings, 1)),
        (
            (
                f"Binding {i}",
                [
                    ("Roles", code(", ".join(b.roles))),
                    ("Condition", code(b.condition)),
                    ("Trust boundary", b.trust_boundary),
                    ("Records", record_links(b.record_ids)),
                ],
            )
            for i, b in enumerate(bindings, 1)
        ),
    )


def slo_spec(design: CloudDesign) -> str:
    slos = design.slo_targets
    return entries(
        ["Id", "Service", "SLO"],
        ([s.id, s.service, s.slo] for s in slos),
        (
            (
                s.id,
                [
                    ("SLI", s.sli),
                    ("Alert threshold", s.alert_threshold),
                    ("Severity", s.severity),
                    ("Runbook", s.runbook_ref),
                    ("Owner", s.owner_role),
                ],
            )
            for s in slos
        ),
    )


def verification_spec(design: CloudDesign) -> str:
    cases = design.verification_cases
    return entries(
        ["Id", "Kind", "Target"],
        ([v.id, v.kind, v.target] for v in cases),
        (
            (
                v.id,
                [
                    ("Scenario", v.scenario),
                    ("Expected result", v.expected_result),
                    ("Acceptance criteria", v.acceptance_criteria),
                    ("Requirements", ", ".join(v.requirement_ids)),
                ],
            )
            for v in cases
        ),
    )


def threats_spec(design: CloudDesign) -> str:
    threats = design.threats
    return entries(
        ["Id", "Target", "STRIDE"],
        ([t.id, t.target, t.stride] for t in threats),
        ((t.id, [("Threat", t.description), ("Mitigation", t.mitigation)]) for t in threats),
    )


def edge_cases_spec(design: CloudDesign) -> str:
    cases = design.edge_cases
    return entries(
        ["Id", "Input class"],
        ([e.id, e.input_class] for e in cases),
        (
            (
                e.id,
                [
                    ("Scenario", e.scenario),
                    ("Expected behaviour", e.expected_behaviour),
                    ("Test", e.test),
                ],
            )
            for e in cases
        ),
    )


def fmea_spec(design: CloudDesign) -> str:
    modes = design.failure_modes
    return entries(
        ["Id", "Target", "Category", "Likelihood"],
        ([f.id, f.target, f.category.value, f.likelihood] for f in modes),
        (
            (
                f.id,
                [
                    ("Trigger", f.trigger),
                    ("Blast radius", f.blast_radius),
                    ("Detection", f.detection),
                    ("Mitigation", f.mitigation),
                    ("Recovery", f.recovery),
                    ("Test", f.test),
                    ("Requirements", ", ".join(f.requirement_ids)),
                ],
            )
            for f in modes
        ),
    )


def _resilience_kind(tests: Sequence[ResilienceTest]) -> str:
    return entries(
        ["Id", "Target", "Proves"],
        ([t.id, t.target, ", ".join(t.failure_mode_ids)] for t in tests),
        (
            (
                t.id,
                [
                    ("Hypothesis", t.hypothesis),
                    ("Method", t.method),
                    ("Success criteria", t.success_criteria),
                ],
            )
            for t in tests
        ),
    )


def resilience_spec(design: CloudDesign) -> str:
    by_kind: dict[str, list[ResilienceTest]] = defaultdict(list)
    for t in design.resilience_tests:
        by_kind[t.kind].append(t)
    parts = [f"**{lit(kind)}**\n\n{_resilience_kind(tests)}" for kind, tests in by_kind.items()]
    return "\n\n".join(parts) or NONE
