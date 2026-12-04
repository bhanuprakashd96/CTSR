"""Versioned prompt files: ``<name>.md`` with ``version:`` front-matter."""

from __future__ import annotations

import hashlib
from pathlib import Path

from csa.config import ConfigError
from csa.frontmatter import parse_front_matter
from csa.schemas.base import Frozen

DEFAULT_PROMPTS_DIR = Path(__file__).parent / "prompts"


class Prompt(Frozen):
    text: str
    version: str
    sha256: str


class PromptRegistry:
    """Loads every prompt in ``dir`` eagerly so an unversioned file fails at startup."""

    def __init__(self, dir: Path = DEFAULT_PROMPTS_DIR) -> None:
        self._prompts = {p.stem: self._load(p) for p in sorted(dir.glob("*.md"))}

    @staticmethod
    def _load(path: Path) -> Prompt:
        raw = path.read_text()
        meta, body = parse_front_matter(raw, f"prompt {path.stem}")
        version = meta.get("version")
        if version is None or str(version).strip() == "":
            raise ConfigError(f"prompt {path.stem}: front-matter has no version")
        return Prompt(
            text=body, version=str(version), sha256=hashlib.sha256(raw.encode()).hexdigest()
        )

    def get(self, name: str) -> Prompt:
        try:
            return self._prompts[name]
        except KeyError:
            raise ConfigError(f"unknown prompt: {name}") from None

    def versions(self) -> dict[str, str]:
        return {name: p.version for name, p in self._prompts.items()}
