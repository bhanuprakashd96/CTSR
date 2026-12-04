"""Skills in Agent Skills format: role assignment, enterprise override, hashing, and the
prompt section plus ``load_skill`` tool for roles that are not Deep Agents."""

from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_core.tools import BaseTool, StructuredTool

from csa.config import ConfigError, Settings
from csa.frontmatter import parse_front_matter

SKILL_FILE = "SKILL.md"


class _Skill:
    def __init__(self, path: Path) -> None:
        self.path = path
        meta, self.body = parse_front_matter((path / SKILL_FILE).read_text(), f"skill {path.name}")
        self.name = str(meta.get("name", "")).strip()
        self.description = str(meta.get("description", "")).strip()
        if self.name != path.name:
            raise ConfigError(f"skill {path.name}: front-matter name {self.name!r} must match")
        if not self.description:
            raise ConfigError(f"skill {path.name}: front-matter has no description")


def _read(path: Path) -> _Skill:
    if not (path / SKILL_FILE).is_file():
        raise ConfigError(f"skill {path.name}: {path / SKILL_FILE} not found")
    return _Skill(path)


class SkillRegistry:
    """Resolves each role's skills; validated eagerly so a bad assignment fails at startup."""

    def __init__(self, settings: Settings) -> None:
        cfg = settings.skills
        self._base, self._enterprise = Path(cfg.dir), Path(cfg.enterprise_dir)
        self._extras = [
            _read(d).path for d in sorted(self._enterprise.glob("*")) if (d / SKILL_FILE).is_file()
        ]
        self._assignments = {
            role: [self._resolve(name) for name in names] for role, names in cfg.assignments.items()
        }

    def _resolve(self, name: str) -> Path:
        """Enterprise skill of the same name wins over the shipped one."""
        for root in (self._enterprise, self._base):
            if (root / name / SKILL_FILE).is_file():
                return _read(root / name).path
        raise ConfigError(f"skill {name}: not found in {self._enterprise} or {self._base}")

    def path(self, name: str) -> Path:
        """Directory of one skill by name (enterprise first)."""
        return self._resolve(name)

    def skills_for(self, role: str) -> list[Path]:
        """Assigned skill directories, then enterprise skills not already included."""
        assigned = self._assignments.get(role, [])
        return assigned + [p for p in self._extras if p not in assigned]

    def hash(self, skill: str) -> str:
        """sha256 over every file in the skill directory (path and content)."""
        root = self._resolve(skill)
        digest = hashlib.sha256()
        for f in sorted(p for p in root.rglob("*") if p.is_file()):
            digest.update(f.relative_to(root).as_posix().encode())
            digest.update(f.read_bytes())
        return digest.hexdigest()


def skills_prompt_section(paths: list[Path]) -> str:
    """Names and descriptions only; bodies stay out of the prompt until ``load_skill``."""
    if not paths:
        return ""
    lines = [f"- {s.name}: {s.description}" for s in map(_read, paths)]
    return (
        "## Skills\nCall the load_skill tool with a skill name to read its full instructions "
        "before doing that kind of work.\n" + "\n".join(lines)
    )


def load_skill_tool(paths: list[Path]) -> BaseTool:
    """A ``load_skill(name)`` tool scoped to the given skills (progressive disclosure)."""
    skills = {s.name: s for s in map(_read, paths)}

    def load_skill(name: str) -> str:
        """Return the full instructions of one skill by name."""
        skill = skills.get(name)
        if skill is None:
            return f"unknown skill {name!r}; available: {', '.join(sorted(skills))}"
        return skill.body

    return StructuredTool.from_function(load_skill)
