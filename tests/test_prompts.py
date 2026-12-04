import hashlib
from pathlib import Path

import pytest

from csa.config import ConfigError
from csa.prompts import DEFAULT_PROMPTS_DIR, PromptRegistry


def put(d: Path, name: str, content: str) -> None:
    (d / f"{name}.md").write_text(content)


def test_get_returns_body_version_and_file_hash(tmp_path: Path) -> None:
    raw = "---\nversion: 1.2.0\n---\nYou are the lead.\n"
    put(tmp_path, "lead", raw)
    p = PromptRegistry(tmp_path).get("lead")
    assert p.text == "You are the lead.\n"
    assert p.version == "1.2.0"
    assert p.sha256 == hashlib.sha256(raw.encode()).hexdigest()


def test_versions_maps_every_prompt(tmp_path: Path) -> None:
    put(tmp_path, "a", "---\nversion: 1\n---\nx")
    put(tmp_path, "b", "---\nversion: 2.0\n---\ny")
    assert PromptRegistry(tmp_path).versions() == {"a": "1", "b": "2.0"}


@pytest.mark.parametrize(
    "content", ["no front matter", "---\nother: 1\n---\nbody", "---\nversion:\n---\nb"]
)
def test_prompt_without_a_version_is_rejected(tmp_path: Path, content: str) -> None:
    put(tmp_path, "bad", content)
    with pytest.raises(ConfigError, match="bad"):
        PromptRegistry(tmp_path)


def test_unknown_prompt_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="nope"):
        PromptRegistry(tmp_path).get("nope")


def test_every_shipped_prompt_has_a_version() -> None:
    versions = PromptRegistry(DEFAULT_PROMPTS_DIR).versions()
    assert versions and all(versions.values())
