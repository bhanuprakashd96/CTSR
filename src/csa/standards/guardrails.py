"""Design-time guardrails: the controls injected before design, and the mechanical checks run on
each draft decision record."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from csa.schemas.decision import CoverageArea, DecisionRecord
from csa.schemas.design import ExceptionApproval
from csa.schemas.profile import OrgProfile
from csa.standards.model import Control, StandardsPack

RULE_SEPARATOR = ": "
_AZURE_REGIONS = (
    r"(?:east|west|central|northcentral|southcentral|westcentral)us\d*"
    r"|(?:north|west)europe|(?:east|southeast)asia|japan(?:east|west)"
    r"|australia(?:east|southeast|central2?)|(?:central|south|west)india"
    r"|brazil(?:south|southeast)|canada(?:central|east)|uk(?:south|west)"
    r"|france(?:central|south)|germany(?:westcentral|north)|norway(?:east|west)"
    r"|sweden(?:central|south)|switzerland(?:north|west)|uae(?:north|central)"
    r"|southafrica(?:north|west)|korea(?:central|south)"
    r"|(?:qatar|poland|israel|mexico)central|(?:italy|newzealand)north|spaincentral"
)
REGION = re.compile(
    rf"\b(?:(?:us|europe|asia|australia|northamerica|southamerica|me|africa)-[a-z]+\d+"
    rf"|(?:us-gov|us|eu|ap|ca|sa|me|af|il|cn)-(?:northeast|northwest|southeast|southwest|north|south|east|west|central)-\d+"
    rf"|{_AZURE_REGIONS})\b",
    re.IGNORECASE,
)
THIRD_PARTY = ("oss", "third_party")


def violation_rule(violation: str) -> str:
    """The rule a violation breaks: the text before the first `: `. It is what an
    `ExceptionApproval.rule` must equal to suppress it."""
    return violation.split(RULE_SEPARATOR, 1)[0]


def _word(name: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(name.strip())}(?!\w)", re.IGNORECASE)


def _applies(control: Control, record: DecisionRecord) -> bool:
    return not control.applies_to or record.layer in control.applies_to


def _names_in(names: Iterable[str], text: str) -> list[str]:
    return [n for n in names if n.strip() and _word(n).search(text)]


def _banned_services(record: DecisionRecord, names: Iterable[str]) -> list[str]:
    text = " ".join([record.chosen, record.vendor or "", *record.catalog_ids])
    return _names_in(names, text)


def _banned_licenses(record: DecisionRecord, names: Iterable[str]) -> list[str]:
    if record.provider not in THIRD_PARTY:
        return []
    text = " ".join([record.chosen, record.vendor or "", *(e.claim for e in record.evidence)])
    return _names_in(names, text)


def _region_allowed(region: str, allowed: Iterable[str]) -> bool:
    region = region.lower()
    return any(region == a.lower() or region.startswith(f"{a.lower()}-") for a in allowed)


def _regions_outside(record: DecisionRecord, allowed: Sequence[str]) -> list[str]:
    found = REGION.findall(f"{record.chosen} {record.how}")
    return sorted({r.lower() for r in found if not _region_allowed(r, allowed)})


def _control_violations(record: DecisionRecord, control: Control, profile: OrgProfile) -> list[str]:
    check = control.check or {}
    kind = check.get("type")
    rule = control.id
    if kind == "required_area":
        if record.not_needed and record.layer == CoverageArea(check["area"]):
            return [f"{rule}: area {check['area']} is required and cannot be marked not_needed"]
        return []
    if record.not_needed or not _applies(control, record):
        return []
    if kind == "banned_service":
        return [
            f"{rule}: {n} is a banned service" for n in _banned_services(record, check["services"])
        ]
    if kind == "banned_license":
        return [
            f"{rule}: {n} is a banned license" for n in _banned_licenses(record, check["licenses"])
        ]
    if kind == "region_in":
        allowed = check.get("regions") or profile.approved_regions
        return (
            [f"{rule}: region {r} is not approved" for r in _regions_outside(record, allowed)]
            if allowed
            else []
        )
    if kind == "launch_stage_ga" and record.launch_stage == "preview":
        return [f"{rule}: preview-stage service where general availability is required"]
    return []


def _profile_violations(
    record: DecisionRecord, profile: OrgProfile, *, check_regions: bool = True
) -> list[str]:
    if record.not_needed:
        return []
    out = [
        f"banned_service:{n}: {n} is banned by the organisation profile"
        for n in _banned_services(record, profile.banned_services)
    ]
    out += [
        f"banned_license:{n}: {n} is banned by the organisation profile"
        for n in _banned_licenses(record, profile.banned_licenses)
    ]
    if check_regions and profile.approved_regions:
        out += [
            f"approved_region:{r}: region {r} is not approved by the organisation profile"
            for r in _regions_outside(record, profile.approved_regions)
        ]
    return out


def _deviation_violations(record: DecisionRecord, must: dict[str, Control]) -> list[str]:
    return [
        f"{d.control_id}: deviates from must control {d.control_id} ({must[d.control_id].title})"
        for d in record.controls_deviated
        if d.control_id in must
    ]


def check_hard_guardrails(
    record: DecisionRecord,
    library: Sequence[StandardsPack],
    profile: OrgProfile,
    exceptions: Sequence[ExceptionApproval] = (),
) -> list[str]:
    """Violations of the profile's bans and approved regions, plus every `must` control with a
    machine check and each deviation from a `must` control. Each is `"<rule>: <message>"`. A
    control an enterprise pack overrides is already absent from `library`, so departing from it
    is allowed. A violation whose rule an `ExceptionApproval` covers is suppressed."""
    must = {c.id: c for p in library for c in p.controls if c.severity == "must"}
    has_region_check = any(
        not record.not_needed and (c.check or {}).get("type") == "region_in" and _applies(c, record)
        for c in must.values()
    )
    found = _profile_violations(record, profile, check_regions=not has_region_check)
    for control in must.values():
        if control.check:
            found += _control_violations(record, control, profile)
    found += _deviation_violations(record, must)
    approved = {e.rule for e in exceptions}
    return [v for v in dict.fromkeys(found) if violation_rule(v) not in approved]


def _relevant(pack: StandardsPack, stage: str, wanted: frozenset[str]) -> list[Control]:
    if pack.stages and stage not in pack.stages:
        return []
    return [
        c for c in pack.controls if not c.applies_to or wanted & {a.value for a in c.applies_to}
    ]


def guardrails_for(
    library: Sequence[StandardsPack], *, stage: str, areas: Iterable[CoverageArea | str]
) -> str:
    """The rules an agent designs within: controls of packs that apply to `stage` and that are
    general or cover one of `areas`; enterprise packs first, `must` before `should`."""
    wanted = frozenset(CoverageArea(a).value for a in areas)
    rows = [(pack, control) for pack in library for control in _relevant(pack, stage, wanted)]
    rows.sort(key=lambda r: (r[0].scope != "enterprise", r[1].severity != "must"))
    if not rows:
        return ""
    lines = [
        f"## Standards guardrails ({stage})",
        "Design within these rules. List each control a decision satisfies in "
        "`controls_satisfied`. A MUST control is met, never in `controls_deviated`: departing "
        "from one is a hard violation that blocks the design, so choose an option that meets "
        "it at the smallest sufficient scale. Record a deliberate departure from a SHOULD "
        "control in `controls_deviated` with the reason and a compensating measure.",
    ]
    for pack, c in rows:
        tags = f"[{pack.scope.upper()}][{c.severity.upper()}]" + ("[CHECKED]" if c.check else "")
        lines.append(f"- {tags} {c.id} ({pack.name} {pack.version}): {c.title}. {c.summary}")
    return "\n".join(lines)
