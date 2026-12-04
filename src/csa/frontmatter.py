"""Split a markdown file into its YAML front-matter mapping and body."""

from __future__ import annotations

import re
from typing import Any

import yaml

from csa.config import ConfigError

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---[ \t]*\n?(.*)\Z", re.DOTALL)


def parse_front_matter(text: str, source: str) -> tuple[dict[str, Any], str]:
    """Return ``(metadata, body)``; raise ConfigError naming ``source`` if malformed."""
    match = _FRONT_MATTER.match(text)
    if not match:
        raise ConfigError(f"{source}: missing YAML front-matter")
    try:
        meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError as e:
        raise ConfigError(f"{source}: invalid YAML front-matter: {e}") from e
    if not isinstance(meta, dict):
        raise ConfigError(f"{source}: front-matter must be a mapping")
    return meta, match.group(2)
