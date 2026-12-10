"""The review board's stakeholders (spec §10c): the 17 agent seats, the human seat built at run
time, the RACI, who is in scope for a design, and one stakeholder's review."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.tools import BaseTool

from csa.cloud.profiles import role_skill_paths, tools_for
from csa.context import RunContext
from csa.graph.state import DesignState, design_cloud, effective_profile
from csa.review.critics import library_of, make_objection
from csa.runtime.stage_cache import cached_run, payload_hash
from csa.schemas.base import Frozen
from csa.schemas.brief import RequirementBrief
from csa.schemas.decision import COVERAGE_GROUPS, DecisionRecord, Evidence
from csa.schemas.design import CloudDesign
from csa.schemas.manifest import Objection
from csa.schemas.profile import OrgProfile
from csa.skills.registry import load_skill_tool, skills_prompt_section
from csa.standards.conformance import ControlAssessment
from csa.standards.model import StandardsPack

PROMPT = "stakeholder"
HUMAN_KEY = "external_human"
THIRD_PARTY_SCOPE = "third_party"
BRIEF_FIELDS = {"id", "layer", "chosen"}


@dataclass(frozen=True)
class Stakeholder:
    key: str
    title: str
    responsibilities: str
    signs_off: tuple[str, ...]
    relevant_groups: tuple[str, ...]
    owned_packs: tuple[str, ...]
    is_human: bool = False

    def owns(self, pack: StandardsPack) -> bool:
        return pack.id in self.owned_packs or pack.owner_role == self.key


def _s(key: str, title: str, responsibilities: str, signs_off: tuple[str, ...],
       groups: tuple[str, ...] = (), packs: tuple[str, ...] = ()) -> Stakeholder:  # fmt: skip
    return Stakeholder(key, title, responsibilities, signs_off, groups, packs)


AGENT_STAKEHOLDERS: tuple[Stakeholder, ...] = (
    _s("business_sponsor", "Business sponsor / product owner",
       "Business goal, value, success metrics and scope; argues against features with no "
       "business value.", ("requirement_brief", "approach")),
    _s("enterprise_architect", "Enterprise architect",
       "Fit with enterprise standards and SOPs, reuse, long-term strategy, lock-in.",
       ("approach", "final_design")),
    _s("solution_architect", "Solution architect (lead)",
       "Owns the end-to-end design, integrates the specialists' work and answers objections.",
       ("final_design",), packs=("twelve-factor",)),
    _s("arbiter", "Architecture Review Board chair (arbiter)",
       "Runs the debate, rules on disputes and records dissent.", ("disputed_decisions",)),
    _s("ciso", "CISO / security architect",
       "Threat model, identity, data protection, DLP, zero trust.",
       ("security_identity_layers", "threat_model"), packs=("nist-csf-2", "owasp-top10")),
    _s("compliance_dpo", "Compliance / legal / DPO",
       "Regulatory regimes, data residency, privacy, licenses (e.g. AGPL).",
       ("compliance_mapping",), packs=("gdpr", "hipaa", "pci-dss", "soc2")),
    _s("finops", "FinOps / finance controller",
       "Cost model, budget fit, pricing commitments, right-sizing on cost.", ("cost_estimate",)),
    _s("sre", "SRE / operations lead",
       "Availability, SLOs, observability, incident management, DR, rollback; the FMEA.",
       ("operations_reliability", "fmea")),
    _s("platform_devops", "Platform / DevOps lead",
       "CI/CD, environments, versioning, release strategy.", ("delivery_layer",),
       ("delivery", "foundation")),
    _s("data_architect", "Data architect / data governance",
       "Data model, pipelines, quality, lineage, retention.", ("data_layer",), ("data",)),
    _s("ai_ml_lead", "AI/ML lead",
       "Model choice, evaluation, guardrails, AI cost and latency.", ("ai_platform_layer",),
       ("ai_platform",)),
    _s("responsible_ai", "Responsible AI / AI governance officer",
       "AI risk tier and prohibited uses, human oversight, fairness and bias, transparency and "
       "explainability, model inventory and cards, AI monitoring and incident response.",
       ("ai_governance_layer",), ("ai_governance",),
       ("eu-ai-act", "eu-ai-act-high-risk", "nist-ai-rmf", "iso-42001")),
    _s("engineering_lead", "Engineering / dev lead",
       "Buildability, team skills, delivery effort, open-source vs managed realism.",
       ("feasibility",)),
    _s("qa_lead", "QA / test lead", "Testability, test strategy, acceptance criteria.",
       ("quality_layer",), ("quality",)),
    _s("procurement", "Procurement / vendor management",
       "Third-party vendors, contracts, licensing, vendor risk.", ("third_party_picks",),
       (THIRD_PARTY_SCOPE,)),
    _s("ux_advocate", "End-user / UX advocate",
       "User experience, latency as felt by users, accessibility of the output.",
       ("output_delivery",), ("output",)),
    _s("project_manager", "Project / delivery manager",
       "Phasing, dependencies, risks, rollout plan.", ("rollout_outline", "risk_register")),
)  # fmt: skip

DEVILS_ADVOCATE = _s(
    "devils_advocate",
    "Devil's advocate",
    "For every decision, argue the strongest rejected alternative; object only where it would "
    "serve the requirements better than the chosen option.",
    (),
)

_BY_KEY = {s.key: s for s in (*AGENT_STAKEHOLDERS, DEVILS_ADVOCATE)}


def stakeholder(key: str) -> Stakeholder:
    return _BY_KEY[key]


def human_stakeholder(profile: OrgProfile) -> Stakeholder:
    """The real person reviewing the settled design, titled per the profile."""
    return Stakeholder(
        key=HUMAN_KEY,
        title=profile.external_stakeholder_title,
        responsibilities="Represents the client; reviews the settled design and raises "
        "objections the arbiter cannot overrule.",
        signs_off=("final",),
        relevant_groups=(),
        owned_packs=(),
        is_human=True,
    )


@dataclass(frozen=True)
class Raci:
    r: tuple[str, ...]
    a: tuple[str, ...]
    c: tuple[str, ...]


RACI: dict[str, Raci] = {
    "framing": Raci(("solution_architect",), ("business_sponsor",),
                    ("compliance_dpo", "finops", "ux_advocate")),
    "ideation": Raci(("solution_architect",), ("enterprise_architect", "business_sponsor"),
                     ("engineering_lead", "procurement")),
    "feasibility": Raci(("engineering_lead", "solution_architect"), ("enterprise_architect",),
                        ("finops", "ai_ml_lead", "data_architect")),
    "cloud_design": Raci((), ("solution_architect",),
                       ("ciso", "sre", "data_architect", "ai_ml_lead", "platform_devops",
                        "qa_lead")),
    "cost_review": Raci(("finops",), ("finops",), ("sre", "solution_architect")),
    "fmea": Raci(("solution_architect",), ("sre",), ("platform_devops",)),
    "threat_model": Raci(("solution_architect",), ("ciso",), ("compliance_dpo",)),
    "review_board": Raci(("business_sponsor",), ("arbiter",), ()),
}  # fmt: skip


def _owns_record(s: Stakeholder, record: DecisionRecord) -> bool:
    """Whether the record falls in the seat's groups; a seat with no groups owns every record."""
    if THIRD_PARTY_SCOPE in s.relevant_groups:
        return record.provider in ("third_party", "oss")
    areas = {a for g in s.relevant_groups for a in COVERAGE_GROUPS[g]}
    return not areas or record.layer in areas


def _in_scope(s: Stakeholder, design: CloudDesign) -> bool:
    if not s.relevant_groups:
        return True
    return any(_owns_record(s, r) for r in design.records if not r.not_needed)


def active_stakeholders(
    design: CloudDesign, brief: RequirementBrief | None
) -> tuple[list[Stakeholder], list[str]]:
    """The agent stakeholders whose concern is in scope for this design, and a "not applicable,
    because…" note for each one left out."""
    goal = f" for {brief.goal!r}" if brief else ""
    active, notes = [], []
    for s in AGENT_STAKEHOLDERS:
        if _in_scope(s, design):
            active.append(s)
        else:
            scope = ", ".join(s.relevant_groups)
            notes.append(f"{s.key}: not applicable, because no {scope} decision is in scope{goal}")
    return active, notes


class RaisedObjection(Frozen):
    record_id: str | None = None
    target: str | None = None
    text: str
    evidence: list[Evidence] = []


class StakeholderOutput(Frozen):
    objections: list[RaisedObjection] = []
    assessments: list[ControlAssessment] = []


def role_tools(ctx: RunContext, state: DesignState, role: str) -> list[BaseTool]:
    box = tools_for(ctx, design_cloud(state)) if ctx.tools else None
    tools: list[BaseTool] = list(box.as_langchain_tools(role)) if box else []
    paths = role_skill_paths(ctx, role, design_cloud(state))
    return [*tools, load_skill_tool(paths)] if paths else tools


def _system(ctx: RunContext, state: DesignState, s: Stakeholder) -> str:
    role = (
        f"## Your seat\nYou are the {s.title}.\nResponsibilities: {s.responsibilities}\n"
        f"You sign off: {', '.join(s.signs_off) or 'nothing'}."
    )
    sections = [
        ctx.prompts.get(PROMPT).text,
        role,
        skills_prompt_section(role_skill_paths(ctx, s.key, design_cloud(state))),
    ]
    return "\n\n".join(x for x in sections if x)


def records_json(design: CloudDesign, seat: Stakeholder | None = None) -> str:
    """The decision records for a prompt. For a `seat` with coverage groups, records outside
    them are cut to id, layer and choice, enough to reference them in an objection."""
    fields = {"id", "layer", "chosen", "provider", "vendor", "launch_stage", "why",
              "alternatives", "flips_when", "how", "requirement_ids", "controls_satisfied",
              "controls_deviated", "not_needed"}  # fmt: skip
    return json.dumps(
        [
            r.model_dump(
                mode="json",
                include=fields if seat is None or _owns_record(seat, r) else BRIEF_FIELDS,
                exclude_none=True,
            )
            for r in design.records
        ],
        separators=(",", ":"),
    )


def _controls(packs: Sequence[StandardsPack]) -> str:
    return "\n".join(
        f"- {p.id}/{c.id} [{c.severity}] ({p.name} {p.version}): {c.title}. {c.summary}"
        for p in packs
        for c in p.controls
    )


def _user(s: Stakeholder, state: DesignState, packs: Sequence[StandardsPack]) -> str:
    design = state["design"]
    profile = effective_profile(state).model_dump_json(exclude_defaults=True)
    parts = [
        f"## Organisation profile\n{profile}",
        f"## Decision records\n{records_json(design, s)}",
    ]
    if cost := state.get("cost"):
        parts.append(
            f"## Cost estimate (monthly USD)\n{cost.model_dump_json(exclude={'evidence'})}"
        )
    if human := state.get("human_objections"):
        parts.append(
            "## Open objections from the external stakeholder and from stakeholders quoted in "
            "imported documents (cannot be overruled)\n"
            + "\n".join(
                f"- {o.id} ({o.raised_by}) on {o.record_id or o.target or 'the design'}: {o.text}"
                for o in human
            )
        )
    if packs:
        parts.append(
            "## Standards you own: assess every control (met with linked ids; partial or gap "
            "with a mitigation or an accepted-risk owner; not_applicable with a reason)\n"
            + _controls(packs)
        )
    parts.append(
        f"Review the design as the {s.title}. Raise an objection only for a concern in your "
        "responsibilities, against a record id or a design element, with evidence."
    )
    return "\n\n".join(parts)


async def stakeholder_review(
    s: Stakeholder, state: DesignState, ctx: RunContext
) -> tuple[list[Objection], list[ControlAssessment]]:
    """One stakeholder's objections (always `should`; only critics raise `must`) and its control
    assessments, kept only for the packs it owns."""
    owned = [p for p in await library_of(ctx, state) if s.owns(p)]
    system = _system(ctx, state, s)
    user = _user(s, state, owned)
    tools = role_tools(ctx, state, s.key)
    debate_round = state.get("debate_round", 0)
    out: StakeholderOutput = await cached_run(
        ctx,
        s.key,
        unit_key=f"stakeholder:{s.key}:r{debate_round}",
        project_id=state["project_id"],
        org_id=state["org_id"],
        system=system,
        user=user,
        schema=StakeholderOutput,
        extra_fingerprint=payload_hash(
            {
                "round": debate_round,
                "tools": [t.name for t in tools],
                "packs": [p.id for p in owned],
            }
        ),
        run_fn=lambda: ctx.runner.run(
            s.key, system=system, user=user, schema=StakeholderOutput, tools=tools
        ),
    )
    owned_ids = {p.id for p in owned}
    objections = [
        make_objection(s.key, o.text, record_id=o.record_id, target=o.target, evidence=o.evidence)
        for o in out.objections
    ]
    return objections, [a for a in out.assessments if a.pack_id in owned_ids]
