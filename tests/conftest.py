import os
from pathlib import Path

import pytest

from csa.config import Settings, load_settings

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def default_yaml() -> Path:
    return REPO_ROOT / "config" / "csa.yaml"


@pytest.fixture
def full_env() -> dict[str, str]:
    return {
        "GOOGLE_API_KEY": "test-key",
        "GOOGLE_CLOUD_PROJECT": "test-project",
        "CSA__MODELS__REASONING": "google_genai:reasoning-x",
        "CSA__MODELS__FAST": "google_genai:fast-x",
        "CSA__MODELS__EMBEDDING_MODEL": "google_genai:embed-x",
        "CSA__MODELS__EMBEDDING_DIMS": "768",
        # the shipped config runs on Claude Code; tests pin the scripted model ids above
        "CSA__MODELS__CLAUDE_CODE": "false",
        "CSA__RESILIENCE__RETRY_BACKOFF_S": "0",
    }


@pytest.fixture
def s(default_yaml: Path, full_env: dict[str, str], tmp_path: Path) -> Settings:
    env = {
        **full_env,
        "CSA__PATHS__DOCS_MAP": str(tmp_path / "docs_map.sqlite"),
        # tests that script the outline call turn it on themselves
        "CSA__DESIGN__OUTLINE_FIRST": "false",
        # the agent-loop tests script agents; synthesis tests turn the pipeline on themselves
        "CSA__DESIGN__PIPELINE": "agents",
    }
    return load_settings(default_yaml, env)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """`live` tests reach real services: they run only with CSA_LIVE=1."""
    if os.environ.get("CSA_LIVE") == "1":
        return
    skip = pytest.mark.skip(reason="live test: set CSA_LIVE=1")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
