from pathlib import Path

import pytest

from csa.config import ConfigError, Settings, Skills
from csa.skills.registry import SkillRegistry, load_skill_tool, skills_prompt_section
from tests.conftest import REPO_ROOT

LIBRARY = (
    "requirement-elicitation",
    "official-source-research",
    "decision-record-writing",
    "right-sizing",
    "oss-evaluation",
    "c4-diagramming",
    "arc42-document",
    "togaf-adm",
    "stride-threat-modelling",
    "fmea",
    "slo-error-budgets",
    "gcp-cost-estimation",
    "aws-cost-estimation",
    "azure-cost-estimation",
    "tco-model",
    "pmbok-planning",
    "meeting-minutes",
    "evidence-based-objection",
    "arbitration",
)


def write_skill(
    root: Path, name: str, description: str = "does a thing", body: str = "BODY"
) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}\n")
    return d


def registry(
    s: Settings, base: Path, enterprise: Path, assignments: dict[str, tuple[str, ...]]
) -> SkillRegistry:
    skills = Skills(dir=str(base), enterprise_dir=str(enterprise), assignments=assignments)
    return SkillRegistry(s.model_copy(update={"skills": skills}))


def test_shipped_library_is_complete_and_every_skill_parses(s: Settings, tmp_path: Path) -> None:
    reg = registry(s, REPO_ROOT / "skills", tmp_path / "none", {"all": LIBRARY})
    paths = reg.skills_for("all")
    assert [p.name for p in paths] == list(LIBRARY)
    for p in paths:
        assert reg.hash(p.name)


def test_research_skill_encodes_the_required_procedure() -> None:
    text = (REPO_ROOT / "skills/official-source-research/SKILL.md").read_text()
    needles = ("verify_claim", "release notes", "Vertex AI", "AI Studio", "community_unverified")
    for needle in needles:
        assert needle in text


def test_enterprise_skill_with_same_name_wins(s: Settings, tmp_path: Path) -> None:
    base, ent = tmp_path / "base", tmp_path / "ent"
    write_skill(base, "alpha", "base version")
    write_skill(ent, "alpha", "enterprise version")
    paths = registry(s, base, ent, {"r": ("alpha",)}).skills_for("r")
    assert paths == [ent / "alpha"]


def test_enterprise_only_skills_are_appended_after_assigned_ones(
    s: Settings, tmp_path: Path
) -> None:
    base, ent = tmp_path / "base", tmp_path / "ent"
    write_skill(base, "alpha")
    write_skill(ent, "corp-rules")
    reg = registry(s, base, ent, {"r": ("alpha",)})
    assert reg.skills_for("r") == [base / "alpha", ent / "corp-rules"]
    assert reg.skills_for("unassigned") == [ent / "corp-rules"]


def test_missing_assigned_skill_raises_config_error(s: Settings, tmp_path: Path) -> None:
    write_skill(tmp_path / "base", "alpha")
    with pytest.raises(ConfigError, match="ghost"):
        registry(s, tmp_path / "base", tmp_path / "ent", {"r": ("alpha", "ghost")})


@pytest.mark.parametrize(
    "content",
    ["no front matter", "---\nname: wrong\ndescription: d\n---\nbody", "---\nname: alpha\n---\nb"],
)
def test_unparseable_skill_raises_config_error(s: Settings, tmp_path: Path, content: str) -> None:
    d = tmp_path / "base" / "alpha"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(content)
    with pytest.raises(ConfigError, match="alpha"):
        registry(s, tmp_path / "base", tmp_path / "ent", {"r": ("alpha",)})


def test_hash_tracks_every_file_in_the_skill(s: Settings, tmp_path: Path) -> None:
    base = tmp_path / "base"
    d = write_skill(base, "alpha")
    reg = registry(s, base, tmp_path / "ent", {"r": ("alpha",)})
    first = reg.hash("alpha")
    assert first == reg.hash("alpha")
    (d / "references").mkdir()
    (d / "references" / "note.md").write_text("more")
    assert reg.hash("alpha") != first


def test_hash_of_unknown_skill_raises(s: Settings, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="ghost"):
        registry(s, tmp_path / "base", tmp_path / "ent", {}).hash("ghost")


def test_prompt_section_lists_names_and_descriptions_but_not_bodies(tmp_path: Path) -> None:
    write_skill(tmp_path, "alpha", "first skill", body="SECRET-BODY-A")
    write_skill(tmp_path, "beta", "second skill", body="SECRET-BODY-B")
    section = skills_prompt_section([tmp_path / "alpha", tmp_path / "beta"])
    assert "alpha" in section and "first skill" in section and "beta" in section
    assert "load_skill" in section
    assert "SECRET-BODY" not in section


def test_prompt_section_is_empty_without_skills() -> None:
    assert skills_prompt_section([]) == ""


def test_load_skill_returns_body_only_when_asked(tmp_path: Path) -> None:
    write_skill(tmp_path, "alpha", "first skill", body="STEP ONE")
    write_skill(tmp_path, "beta", "second skill", body="STEP TWO")
    tool = load_skill_tool([tmp_path / "alpha", tmp_path / "beta"])
    assert tool.name == "load_skill"
    out = tool.invoke({"name": "alpha"})
    assert "STEP ONE" in out and "STEP TWO" not in out and "description:" not in out


def test_load_skill_rejects_names_outside_the_role(tmp_path: Path) -> None:
    write_skill(tmp_path, "alpha")
    write_skill(tmp_path, "beta")
    out = load_skill_tool([tmp_path / "alpha"]).invoke({"name": "beta"})
    assert "unknown skill" in out and "alpha" in out and "BODY" not in out
