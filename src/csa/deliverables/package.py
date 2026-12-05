"""The design package: an arc42 `design.md` plus its diagrams, decisions, traceability,
conformance, plan, minutes and run manifest, all written deterministically from the state."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from csa.deliverables.drawio import to_drawio
from csa.deliverables.mermaid import to_mermaid, view_stem
from csa.deliverables.minutes import write_minutes
from csa.deliverables.render import NOTE_FILE, render_views
from csa.graph.routing import cloud_note
from csa.graph.state import DesignState, design_cloud, effective_profile
from csa.memory.versions import DECISIONS_FILE
from csa.requirements.trace import TraceIndex
from csa.schemas.cloud import Cloud
from csa.schemas.decision import COVERAGE_GROUPS, UNVERIFIED, DecisionRecord, Evidence
from csa.schemas.design import CloudDesign
from csa.schemas.diagram import DiagramView
from csa.schemas.manifest import RunManifest
from csa.schemas.profile import OrgProfile

DIAGRAMS_DIR = "diagrams"
DRAWIO_FILE = "diagrams.drawio"
NONE = "_None._"
GLOSSARY = {
    "ADR": "Architecture decision record: one decision, its alternatives and its evidence.",
    "C4": "Context, containers, components and code: a hierarchy of architecture diagrams.",
    "FMEA": "Failure mode and effects analysis: how each component or connection can fail.",
    "RTO / RPO": "Recovery time objective and recovery point objective after an outage.",
    "SLO": "Service level objective: the availability or latency target for a service.",
    "STRIDE": "Spoofing, tampering, repudiation, information disclosure, denial of service, "
    "elevation of privilege.",
    "TCO": "Total cost of ownership: build cost plus the run cost over the planning horizon.",
    "UNVERIFIED": "A fact no official source confirmed; it is kept visible, never dropped.",
}


@dataclass(frozen=True)
class _Doc:
    state: DesignState
    design: CloudDesign
    manifest: RunManifest | None
    rendered: frozenset[str]  # view stems with a PNG

    @property
    def records(self) -> list[DecisionRecord]:
        return all_records(self.state)


def all_records(state: DesignState) -> list[DecisionRecord]:
    """Every decision record of the run: approach, feasibility, then the design's."""
    approach = state.get("approach_record")
    design = state.get("design")
    return [
        *([approach] if approach else []),
        *state.get("feasibility_records", []),
        *(design.records if design else []),
    ]


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def _table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    body = [f"| {' | '.join(_cell(c) for c in row)} |" for row in rows]
    if not body:
        return NONE
    head = [f"| {' | '.join(headers)} |", f"|{'---|' * len(headers)}"]
    return "\n".join([*head, *body])


def _bullets(items: Iterable[object]) -> str:
    lines = [f"- {str(i).strip()}" for i in items]
    return "\n".join(lines) if lines else NONE


def _section(title: str, *parts: str, level: int = 2) -> str:
    return "\n\n".join([f"{'#' * level} {title}", *[p for p in parts if p]])


def _sub(title: str, body: str) -> str:
    return _section(title, body, level=3)


def _diagram(view: DiagramView, rendered: frozenset[str]) -> str:
    stem = view_stem(view.id)
    if stem in rendered:
        return f"**{view.title}**\n\n![{view.title}]({DIAGRAMS_DIR}/{stem}.png)"
    return f"**{view.title}**\n\n```mermaid\n{to_mermaid(view).strip()}\n```"


def _views_of(doc: _Doc, *kinds: str) -> str:
    views = [v for v in doc.design.views if v.kind in kinds]
    return "\n\n".join(_diagram(v, doc.rendered) for v in views) or NONE


def _evidence_rows(evidence: Iterable[Evidence]) -> list[list[object]]:
    return [
        [e.kind, e.claim, e.source_url, e.tier, e.verification, e.retrieved_at.date()]
        for e in evidence
    ]


def _brief_section(doc: _Doc) -> str:
    state, brief = doc.state, doc.state.get("brief")
    parts = [f"**Requirement:** {state.get('requirement', NONE)}"]
    if brief:
        parts += [
            f"**Goal:** {brief.goal}",
            _sub("Functional requirements", _bullets(brief.functional)),
            _sub(
                "Non-functional requirements",
                _table(["Attribute", "Target"], brief.non_functional.items()),
            ),
            _sub("Usage volumes", _table(["Measure", "Value"], brief.usage_volumes.items())),
            _sub(
                "Assumptions",
                _bullets(
                    f"{a.text}{' (critical)' if a.critical else ''}" for a in brief.assumptions
                ),
            ),
            _sub("Missing critical facts", _bullets(brief.missing_critical)),
        ]
    reqs = [r for r in state.get("requirements", []) if hasattr(r, "id")]
    parts.append(
        _sub(
            "Registered requirements",
            _table(
                ["Id", "Kind", "Status", "Text"], [[r.id, r.kind, r.status, r.text] for r in reqs]
            ),
        )
    )
    return _section("1. Introduction and goals", *parts)


def _constraints_section(doc: _Doc) -> str:
    profile = effective_profile(doc.state) if "profile" in doc.state else OrgProfile()
    rules = [
        [name, ", ".join(map(str, value)) if isinstance(value, list) else value]
        for name, value in profile.model_dump().items()
        if value not in (None, [], {}, "")
    ]
    brief = doc.state.get("brief")
    note = cloud_note(brief.named_clouds) if brief else None
    standards = doc.manifest.standards if doc.manifest else {}
    return _section(
        "2. Constraints and standards",
        note or "",
        _sub("Organisation profile", _table(["Rule", "Value"], rules)),
        _sub("Standards packs applied", _table(["Pack", "Version"], standards.items())),
    )


def _context_section(doc: _Doc) -> str:
    views = doc.design.views
    pick = next(
        (v for v in views if v.kind == "context" or v.c4_level == "L1"),
        next((v for v in views if v.kind == "overview"), None),
    )
    return _section("3. Context and scope (C4 L1)", _diagram(pick, doc.rendered) if pick else NONE)


def _alternatives(record: DecisionRecord) -> str:
    return "; ".join(f"{a.name}: {a.why_rejected}" for a in record.alternatives)


def _strategy_section(doc: _Doc) -> str:
    state = doc.state
    approaches = [[a.name, a.kind, a.summary] for a in state.get("approaches", [])]
    chosen = state.get("approach_record")
    feasibility = state.get("feasibility_records", [])
    comparison = _table(
        ["Record", "Chosen", "Provider", "Alternatives considered"],
        [[r.id, r.chosen, r.vendor or r.provider, _alternatives(r)] for r in feasibility],
    )
    return _section(
        "4. Solution strategy",
        _sub("Approaches considered", _table(["Approach", "Kind", "Summary"], approaches)),
        _sub(
            "Ideation outcome",
            f"{chosen.chosen} ({chosen.id}): {chosen.why}" if chosen else NONE,
        ),
        _sub("Complexity class", str(state.get("complexity", "not assessed"))),
        _sub(
            "Feasibility study",
            _table(["Record", "Chosen", "Why"], [[r.id, r.chosen, r.why] for r in feasibility]),
        ),
        _sub("Managed vs OSS comparison", comparison),
    )


def _stack_rows(doc: _Doc) -> list[list[object]]:
    by_layer = doc.design.records_by_layer()
    rows: list[list[object]] = []
    for group, areas in COVERAGE_GROUPS.items():
        for area in areas:
            records = by_layer.get(area, [])
            if not records:
                rows.append([group, area.value, "MISSING: no decision record", "", "", ""])
            for r in records:
                chosen = (
                    f"not needed: {r.why} (flips when: {r.flips_when})"
                    if r.not_needed
                    else r.chosen
                )
                link = f"[{r.id}](#adr-{r.id.lower()})"
                rows.append(
                    [group, area.value, chosen, r.vendor or r.provider, r.launch_stage, link]
                )
    return rows


def _component_index(design: CloudDesign) -> str:
    nodes: dict[str, dict[str, Any]] = {}
    for view in design.views:
        for n in view.nodes:
            entry = nodes.setdefault(n.id, {"label": n.label, "views": [], "records": set()})
            entry["views"].append(view.id)
            entry["records"].update(n.record_ids)
    rows = [
        [nid, e["label"], ", ".join(e["views"]), ", ".join(sorted(e["records"]))]
        for nid, e in nodes.items()
    ]
    return _table(["Component", "Label", "Views", "Decision records"], rows)


def _building_blocks_section(doc: _Doc) -> str:
    return _section(
        "5. Building block view",
        _sub("Overview", _views_of(doc, "overview")),
        _sub(
            "Layered stack",
            _table(
                ["Group", "Area", "Decision", "Provider", "Launch stage", "Record"],
                _stack_rows(doc),
            ),
        ),
        _sub("Component index", _component_index(doc.design)),
    )


def _security_section(doc: _Doc) -> str:
    d = doc.design
    threats = [[t.id, t.target, t.stride, t.description, t.mitigation] for t in d.threats]
    classes = [
        [c.name, c.classification, ", ".join(c.stores), ", ".join(c.flows)] for c in d.data_classes
    ]
    return _section(
        "8. Security, resilience and quality concepts",
        _sub("Security views", _views_of(doc, "security")),
        _sub(
            "Threat model (STRIDE)",
            _table(["Id", "Target", "STRIDE", "Threat", "Mitigation"], threats),
        ),
        _sub("Data classification", _table(["Data", "Class", "Stored in", "Flows"], classes)),
        _sub("Failure mode analysis (FMEA)", _fmea_table(d)),
        _sub(
            "Failure categories not applicable",
            _table(
                ["Category", "Reason"], [[n.category.value, n.reason] for n in d.not_applicable]
            ),
        ),
        _sub(
            "Edge-case catalog",
            _table(
                ["Id", "Scenario", "Input class", "Expected behaviour", "Test"],
                [
                    [e.id, e.scenario, e.input_class, e.expected_behaviour, e.test]
                    for e in d.edge_cases
                ],
            ),
        ),
        _sub("Resilience test plan", _resilience_tests(d)),
    )


def _fmea_table(design: CloudDesign) -> str:
    return _table(
        [
            "Id",
            "Target",
            "Category",
            "Trigger",
            "Likelihood",
            "Blast radius",
            "Detection",
            "Mitigation",
            "Recovery",
            "Test",
        ],
        [
            [
                f.id,
                f.target,
                f.category.value,
                f.trigger,
                f.likelihood,
                f.blast_radius,
                f.detection,
                f.mitigation,
                f.recovery,
                f.test,
            ]
            for f in design.failure_modes
        ],
    )


def _resilience_tests(design: CloudDesign) -> str:
    by_kind: dict[str, list[list[object]]] = defaultdict(list)
    for t in design.resilience_tests:
        by_kind[t.kind].append(
            [
                t.id,
                t.target,
                t.hypothesis,
                t.method,
                t.success_criteria,
                ", ".join(t.failure_mode_ids),
            ]
        )
    headers = ["Id", "Target", "Hypothesis", "Method", "Success criteria", "Proves"]
    return (
        "\n\n".join(f"**{kind}**\n\n{_table(headers, rows)}" for kind, rows in by_kind.items())
        or NONE
    )


def _adr(r: DecisionRecord) -> str:
    deviations = [
        f"{d.control_id}: {d.reason} (compensating: {d.compensating_measure})"
        for d in r.controls_deviated
    ]
    lines = [
        f"**Question:** {r.question}",
        f"**Decision:** {r.chosen} ({r.vendor or r.provider}, launch stage {r.launch_stage})"
        + (" - not needed" if r.not_needed else ""),
        f"**Why:** {r.why}",
        f"**Alternatives:** {_alternatives(r) or NONE}",
        f"**Flips when:** {r.flips_when}",
        f"**How:** {r.how}",
        f"**Who operates:** {r.who}",
        f"**Cost impact:** {r.cost_impact or 'not stated'}",
        f"**Requirements:** {', '.join(r.requirement_ids)}",
        f"**Controls satisfied:** {', '.join(r.controls_satisfied) or 'none'}",
        f"**Controls deviated:** {'; '.join(deviations) or 'none'}",
        f"**Review status:** {r.review_status}",
        f"**Dissent:** {'; '.join(r.dissent) or 'none'}",
    ]
    return _section(f"ADR {r.id}", "\n\n".join(lines), level=3)


def _decisions_section(doc: _Doc) -> str:
    return _section("9. Architecture decisions (ADRs)", *[_adr(r) for r in doc.records])


def _conformance_summary(state: DesignState) -> str:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for a in state.get("assessments") or []:
        counts[(a.pack_id, a.status)] += 1
    return _table(
        ["Pack", "Status", "Controls"], [[p, s, n] for (p, s), n in sorted(counts.items())]
    )


def _quality_section(doc: _Doc) -> str:
    pillars = [
        [p.pillar, p.severity, p.finding, ", ".join(p.record_ids)]
        for p in doc.state.get("pillar_review", [])
    ]
    return _section(
        "10. Quality: pillar review and conformance",
        _sub("Pillar review", _table(["Pillar", "Severity", "Finding", "Records"], pillars)),
        _sub("Standards conformance (details in conformance.md)", _conformance_summary(doc.state)),
    )


def _cost_table(doc: _Doc) -> str:
    cost = doc.state.get("cost")
    if cost is None:
        return NONE
    rows = [["list", tier, usd] for tier, usd in cost.list_price_monthly_usd.items()]
    rows += [["discounted", tier, usd] for tier, usd in (cost.discounted_monthly_usd or {}).items()]
    return _table(["Price basis", "Tier", "Monthly USD"], rows)


def _plan_lines(plan: Any) -> str:
    team = _table(["Role", "Count"], [[t.role, t.count] for t in plan.team])
    milestones = _table(
        ["Milestone", "Week", "Exit criteria"],
        [[m.name, m.week, m.exit_criteria] for m in plan.milestones],
    )
    phases = _table(
        ["Phase", "Scope", "Entry", "Exit", "Rollback"],
        [
            [p.name, p.scope, p.entry_criteria, p.exit_criteria, p.rollback]
            for p in plan.rollout_phases
        ],
    )
    return "\n\n".join(
        [
            f"Effort: {plan.effort_person_weeks} person-weeks over {plan.schedule_weeks} weeks.",
            _sub("Team", team),
            _sub("Milestones", milestones),
            _sub("Rollout phases", phases),
            _sub("Total cost of ownership (USD)", _table(["Item", "Value"], plan.tco.items())),
            _sub("Assumptions", _bullets(plan.assumptions)),
        ]
    )


def _risk_rows(state: DesignState) -> list[list[object]]:
    plan = state.get("plan")
    if plan is not None:
        return [[r.id, r.source, r.owner, r.text, r.mitigation or ""] for r in plan.risks]
    return [[r.id, r.source, r.owner, r.text, ""] for r in state.get("accepted_risks", [])]


def _risks_plan_section(doc: _Doc) -> str:
    plan = doc.state.get("plan")
    return _section(
        "11. Risks, plan and TCO",
        _sub(
            "Risk register",
            _table(["Id", "Source", "Owner", "Risk", "Mitigation"], _risk_rows(doc.state)),
        ),
        _sub("Monthly cost by tier", _cost_table(doc)),
        _sub("Delivery plan", _plan_lines(plan) if plan else "Planning did not run."),
    )


def _sources_section(doc: _Doc) -> str:
    headers = ["Kind", "Claim", "Source", "Tier", "Verification", "Retrieved"]
    cost = doc.state.get("cost")
    owned = [(r.id, r.evidence) for r in doc.records]
    owned.append(("Cost estimate", cost.evidence if cost else []))
    return _section(
        "12. Sources consulted",
        *[_sub(owner, _table(headers, _evidence_rows(items))) for owner, items in owned],
    )


def _unverified(doc: _Doc) -> list[str]:
    cost = doc.state.get("cost")
    pairs = [(r.id, e) for r in doc.records for e in r.evidence]
    pairs += [(f.id, e) for f in doc.design.failure_modes for e in f.evidence]
    pairs += [("cost estimate", e) for e in (cost.evidence if cost else [])]
    return [
        f"{UNVERIFIED}: {owner}: {e.claim} ({e.verification})"
        for owner, e in pairs
        if e.source_url == UNVERIFIED or e.verification != "verified"
    ]


def _notes_section(doc: _Doc, extra: Sequence[str]) -> str:
    state = doc.state
    items = [*state.get("stage_notes", []), *extra, *_unverified(doc)]
    if error := state.get("error"):
        items.insert(0, f"The run ended early: {error}")
    return _section(
        "14. Notes",
        _bullets(items),
        _sub("Open questions", _bullets(state.get("open_questions", []))),
    )


def _design_md(doc: _Doc, notes: Sequence[str]) -> str:
    state, version = doc.state, doc.state.get("version")
    brief = state.get("brief")
    status = state.get("status", "draft")
    header = [
        f"# Design: {brief.goal if brief else state.get('requirement', 'untitled')}",
        f"**Status:** {status}"
        + (f" | **Version:** v{version.version}" if version is not None else ""),
    ]
    if status == "incomplete":
        header.append(f"> **INCOMPLETE:** {state.get('error') or 'the run did not finish'}")
    sections = [
        _brief_section(doc),
        _constraints_section(doc),
        _context_section(doc),
        _strategy_section(doc),
        _building_blocks_section(doc),
        _section("6. Runtime view", _views_of(doc, "flow", "sequence", "program")),
        _section("7. Deployment view", _views_of(doc, "deployment")),
        _security_section(doc),
        _decisions_section(doc),
        _quality_section(doc),
        _risks_plan_section(doc),
        _sources_section(doc),
        _section("13. Glossary", _table(["Term", "Meaning"], GLOSSARY.items())),
        _notes_section(doc, notes),
    ]
    return "\n\n".join([*header, *sections]) + "\n"


def _traceability_md(state: DesignState, design: CloudDesign) -> str:
    reqs = [r for r in state.get("requirements", []) if hasattr(r, "history")]
    trace = TraceIndex.build(design, reqs)
    rows = []
    for r in reqs:
        t = trace.touches(r.id)
        rows.append(
            [
                r.id,
                r.status,
                *(", ".join(t[k]) for k in ("records", "views", "failure_modes", "tests")),
            ]
        )
    return (
        "\n\n".join(
            [
                "# Traceability",
                _table(
                    ["Requirement", "Status", "Records", "Views", "Failure modes", "Tests"], rows
                ),
                _sub("Elements serving no live requirement", _bullets(trace.orphans())),
            ]
        )
        + "\n"
    )


def _conformance_md(state: DesignState, manifest: RunManifest | None) -> str:
    packs = manifest.standards if manifest else {}
    rows = [
        [
            a.pack_id,
            a.control_id,
            a.status,
            ", ".join(a.linked_ids),
            a.mitigation or a.reason or "",
            a.accepted_risk_owner or "",
        ]
        for a in state.get("assessments") or []
    ]
    return (
        "\n\n".join(
            [
                "# Standards conformance",
                _sub("Pack versions", _table(["Pack", "Version"], packs.items())),
                _sub(
                    "Control assessments",
                    _table(
                        [
                            "Pack",
                            "Control",
                            "Status",
                            "Linked",
                            "Mitigation or reason",
                            "Accepted-risk owner",
                        ],
                        rows,
                    ),
                ),
                _sub("Summary", _conformance_summary(state)),
            ]
        )
        + "\n"
    )


def _requirement_changes_md(state: DesignState) -> str:
    rows = [
        [r.id, h.version, h.at.date(), h.source, h.reason, h.text]
        for r in state.get("requirements", [])
        if hasattr(r, "history")
        for h in r.history
    ]
    return (
        "# Requirement changes\n\n"
        + _table(["Requirement", "Version", "Date", "Source", "Reason", "Text"], rows)
        + "\n"
    )


def _project_plan_md(state: DesignState) -> str:
    plan = state.get("plan")
    return "# Project plan\n\n" + (_plan_lines(plan) if plan else "Planning did not run.") + "\n"


def _minutes_md(state: DesignState) -> str:
    minutes = state.get("minutes")
    if isinstance(minutes, str):
        return minutes
    if state.get("design"):
        return write_minutes(state)
    return "# Architecture review minutes\n\nNo review board met: no design was produced.\n"


def _drop_dangling_edges(
    views: Sequence[DiagramView],
) -> tuple[list[DiagramView], list[str]]:
    """The views without edges whose ends are not nodes of the view, and a note per dropped edge."""
    kept: list[DiagramView] = []
    notes: list[str] = []
    for view in views:
        known = {n.id for n in view.nodes}
        bad = [e for e in view.edges if e.src not in known or e.dst not in known]
        notes += [f"{view.id}: edge {e.src!r} -> {e.dst!r} dropped (unknown node)" for e in bad]
        kept.append(
            view.model_copy(update={"edges": [e for e in view.edges if e not in bad]})
            if bad
            else view
        )
    return kept, notes


def _write_diagrams(
    views: Sequence[DiagramView], out: Path, cloud: Cloud
) -> tuple[frozenset[str], list[str]]:
    """Mermaid and draw.io sources plus the renders for views already cleaned of dangling
    edges; returns the stems that have a PNG and the notes the renderer left."""
    folder = out / DIAGRAMS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for view in views:
        (folder / f"{view_stem(view.id)}.mmd").write_text(to_mermaid(view), encoding="utf-8")
    if views:
        (folder / DRAWIO_FILE).write_text(to_drawio(views), encoding="utf-8")
    produced = render_views(views, folder, cloud) if views else []
    stems = frozenset(p.stem for p in produced if p.suffix == ".png")
    notes = [
        line
        for p in produced
        if p.name == NOTE_FILE
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return stems, notes


def write_package(state: DesignState, out_dir: str | Path) -> Path:
    """Write the whole package into `out_dir` (overwriting files in place) and return it. Missing
    state sections are written as empty ones, so a run that stopped early still yields a
    package that carries its error. `state["manifest"]` is required."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    design = state.get("design") or CloudDesign(cloud=design_cloud(state), records=[])
    manifest: RunManifest = state["manifest"]
    views, dropped = _drop_dangling_edges(design.views)
    design = design.model_copy(update={"views": views})
    rendered, render_notes = _write_diagrams(views, out, design.cloud)
    notes = [*dropped, *render_notes]
    doc = _Doc(state, design, manifest, rendered)
    files = {
        "design.md": _design_md(doc, notes),
        "traceability.md": _traceability_md(state, design),
        "conformance.md": _conformance_md(state, manifest),
        "project_plan.md": _project_plan_md(state),
        "minutes.md": _minutes_md(state),
        "requirement_changes.md": _requirement_changes_md(state),
        DECISIONS_FILE: json.dumps([r.model_dump(mode="json") for r in doc.records], indent=2),
        "manifest.json": manifest.model_dump_json(indent=2),
    }
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    return out
