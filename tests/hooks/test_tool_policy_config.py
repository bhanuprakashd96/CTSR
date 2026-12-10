from pathlib import Path

import pytest
import yaml

from csa.config import Settings, load_settings

BUILTINS = {"write_todos", "ls", "read_file", "write_file", "edit_file", "glob", "grep"}
WRITE_TOOLS = {"write_file", "edit_file", "task"}
GROUPS = {
    "non_functional_targets", "identity_access", "edge", "foundation", "compute_infra",
    "ai_platform", "ai_governance", "data", "integration", "security_compliance", "delivery",
    "operations", "quality", "output", "resilience",
}  # fmt: skip
PROCESS_ROLES = {
    "framing", "ideation", "feasibility", "gcp_lead", "aws_lead", "azure_lead", "devils_advocate",
    "refine",
    "document_extractor", "requirements_analyst",
}  # fmt: skip
STAKEHOLDERS = {
    "business_sponsor", "enterprise_architect", "solution_architect", "arbiter", "ciso",
    "compliance_dpo", "finops", "sre", "platform_devops", "data_architect", "ai_ml_lead",
    "responsible_ai", "engineering_lead", "qa_lead", "procurement", "ux_advocate",
    "project_manager",
}  # fmt: skip


def test_every_declared_role_has_a_tool_policy_including_deepagents_builtins(s: Settings) -> None:
    policy = s.hooks.tool_policy
    assert len(set(s.roles)) == len(s.roles)
    assert set(policy) == set(s.roles)
    assert PROCESS_ROLES <= set(s.roles)
    assert GROUPS <= set(s.roles) and STAKEHOLDERS <= set(s.roles)
    for role in {"gcp_lead", "aws_lead", "azure_lead", *GROUPS}:
        assert BUILTINS <= set(policy[role]), role
    assert all("task" in policy[r] for r in ("gcp_lead", "aws_lead", "azure_lead"))
    assert not any("task" in policy[r] for r in GROUPS)


def test_tools_are_deny_by_default_so_each_role_sees_only_its_own(s: Settings) -> None:
    policy = s.hooks.tool_policy
    for role in set(s.roles) - {"gcp_lead", "aws_lead", "azure_lead", *GROUPS}:
        assert "load_skill" in policy[role], role
        assert not WRITE_TOOLS & set(policy[role]), role
    assert "gcp_price_lookup" not in policy["ciso"]
    assert (
        "gcp_model_catalog" in policy["ai_platform"] and "gcp_model_catalog" not in policy["edge"]
    )
    assert policy["document_extractor"] == ("load_skill",)


def test_csa_yaml_policy_overrides_a_shipped_role(
    default_yaml: Path, full_env: dict[str, str], tmp_path: Path
) -> None:
    cfg = yaml.safe_load(default_yaml.read_text())
    cfg["hooks"]["tool_policy"] = {"ciso": ["load_skill"]}
    path = tmp_path / "csa.yaml"
    path.write_text(yaml.safe_dump(cfg))
    (tmp_path / "tool_policy.yaml").write_text(
        (default_yaml.parent / "tool_policy.yaml").read_text()
    )
    got = load_settings(path, full_env)
    assert got.hooks.tool_policy["ciso"] == ("load_skill",)
    assert "write_file" in got.hooks.tool_policy["gcp_lead"]


def test_env_overrides_a_role_policy(default_yaml: Path, full_env: dict[str, str]) -> None:
    got = load_settings(default_yaml, {**full_env, "CSA__HOOKS__TOOL_POLICY__CISO": "[load_skill]"})
    assert got.hooks.tool_policy["ciso"] == ("load_skill",)


def test_no_policy_file_means_no_tools(
    default_yaml: Path, full_env: dict[str, str], tmp_path: Path
) -> None:
    path = tmp_path / "csa.yaml"
    path.write_text(default_yaml.read_text())
    assert load_settings(path, full_env).hooks.tool_policy == {}


@pytest.mark.parametrize("cloud", ["aws", "azure"])
def test_tool_policy_mirrors_gcp_for_each_cloud(s: Settings, cloud: str) -> None:
    for role, tools in s.hooks.tool_policy.items():
        for tool in tools:
            if "gcp" in tool:
                assert tool.replace("gcp", cloud) in tools, (role, tool)
    lead = set(s.hooks.tool_policy[f"{cloud}_lead"])
    gcp_as_cloud = {
        t.replace("gcp", cloud)
        for t in s.hooks.tool_policy["gcp_lead"]
        if "aws" not in t and "azure" not in t
    }
    assert lead == gcp_as_cloud
