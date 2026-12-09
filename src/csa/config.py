"""Global configuration: one YAML file, env overrides, secrets from env only."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from sitemapper.models import MapConfig

ENV_PREFIX = "CSA__"
DEFAULT_CONFIG_PATH = Path("config/csa.yaml")
TOOL_POLICY_FILE = "tool_policy.yaml"
TIERS = ("reasoning", "fast")
REQUIRED_PARAMS = ("models.reasoning", "models.fast")
WEB_SEARCH_KEY = "CSA_WEB_SEARCH_API_KEY"


class ConfigError(Exception):
    """Configuration is incomplete or invalid; the message names every problem."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Models(_Frozen):
    reasoning: str
    fast: str
    overrides: dict[str, str]
    fallbacks: dict[str, tuple[str, ...]]
    embedding_model: str | None = None
    embedding_dims: int | None = None
    # tool: the answer is a tool call (any tool-calling model); provider: the provider enforces
    # the JSON schema, for models whose long tool-call JSON comes back malformed
    structured_output: Literal["tool", "provider"] = "tool"


class Review(_Frozen):
    max_debate_rounds: int
    max_clarification_rounds: int
    max_external_rounds: int
    external_review_default: bool
    review_gates_default: tuple[str, ...]
    independent_review: bool = False


class WebSearch(_Frozen):
    provider: str | None
    max_results: int


class Community(_Frozen):
    max_age_days: int
    block_hosts: tuple[str, ...]


class Grounding(_Frozen):
    official_first: bool
    max_evidence_age_days: dict[str, int]
    retry_attempts: int = Field(ge=0)
    backoff_base_s: float = Field(ge=0)
    max_page_chars: int = Field(ge=1)
    page_passage_chars: int = Field(default=3000, ge=1)
    verify_max_pages: int = Field(ge=1)
    verify_subject_match: float
    strip_query_params: tuple[str, ...]
    web_search: WebSearch
    community: Community
    docs_map: MapConfig = MapConfig()


class Resilience(_Frozen):
    model_timeout_s: float = Field(gt=0)
    tool_timeout_s: float = Field(gt=0)
    max_tool_turns: int = Field(ge=1)
    run_model_call_ceiling: int = Field(ge=1)
    run_spend_limit_usd: float | None = Field(default=None, ge=0)
    model_usd_per_mtok: dict[str, float]
    role_timeouts: dict[str, float] = {}
    retry_backoff_s: float = Field(default=0.25, ge=0)
    max_concurrent_model_calls: int = Field(default=4, ge=0)
    lead_extra_tool_turns: int = Field(default=40, ge=0)
    max_model_retries: int | None = Field(default=None, ge=0)
    rate_limit_retries: int = Field(default=4, ge=0)
    max_schema_revisions: int = Field(default=1, ge=0)


class Cache(_Frozen):
    tool_ttl_s: dict[str, int]
    stage_ttl_s: int = Field(default=86400, ge=0)
    tool_output_max_chars: int = Field(default=6000, ge=0)
    save_intermediate: bool = True
    compact_keep_recent_tools: int = Field(default=4, ge=1)
    compact_message_chars: int = Field(default=1200, ge=0)
    compact_batch: int = Field(default=4, ge=1)
    # Design agents: None keeps the deepagents summarizer (85% of the window, or 170k tokens)
    summarize_trigger_tokens: int | None = Field(default=None, ge=1)
    summarize_keep_messages: int = Field(default=6, ge=1)


class Diagramming(_Frozen):
    enabled: bool = True
    use_mcp: bool = True
    mcp_command: str = "npx"
    mcp_args: tuple[str, ...] = ("-y", "@drawio/mcp")
    max_views: int = Field(default=6, ge=2, le=10)
    tier: Literal["reasoning", "fast"] = "fast"


class Hooks(_Frozen):
    tool_policy: dict[str, tuple[str, ...]]


class Skills(_Frozen):
    dir: str
    enterprise_dir: str
    assignments: dict[str, tuple[str, ...]]


class Standards(_Frozen):
    packs_dir: str
    enabled: tuple[str, ...]
    enterprise_packs_dir: str


class Memory(_Frozen):
    search_limit: int


class Documents(_Frozen):
    allowed_types: tuple[str, ...]
    max_file_mb: int
    chunk_tokens: int
    chunk_overlap_tokens: int


class Retention(_Frozen):
    imported_docs_days: int


class Refinement(_Frozen):
    summarize_trigger_tokens: int
    summarize_keep_messages: int


class Planning(_Frozen):
    tco_years: int


class ProgramConfig(_Frozen):
    shared_areas: tuple[str, ...]


class Cost(_Frozen):
    tiers: tuple[str, ...]


class Export(_Frozen):
    pdf_engine: str | None
    reference_docx: str | None = None


class Paths(_Frozen):
    thresholds: str
    vendors: str
    sources_dir: str
    docs_map: str = ".csa/docs_map.sqlite"


class Secrets(_Frozen):
    google_api_key: SecretStr | None = None
    google_cloud_project: str | None = None
    google_application_credentials: str | None = None
    anthropic_api_key: SecretStr | None = None
    deeprelay_api_key: SecretStr | None = None
    deeprelay_base_url: str | None = None
    opencode_api_key: SecretStr | None = None
    opencode_base_url: str | None = None
    opencode_session_id: str | None = None
    web_search_api_key: SecretStr | None = None
    postgres_uri: SecretStr | None = None
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str | None = None


class Settings(_Frozen):
    models: Models
    review: Review
    grounding: Grounding
    resilience: Resilience
    cache: Cache
    diagramming: Diagramming = Diagramming()
    org_id: str
    roles: tuple[str, ...]
    hooks: Hooks
    skills: Skills
    standards: Standards
    memory: Memory
    documents: Documents
    retention: Retention
    refinement: Refinement
    planning: Planning
    program: ProgramConfig
    cost: Cost
    export: Export
    output_dir: str
    paths: Paths
    secrets: Secrets


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ConfigError(f"config file must be a mapping at the top level: {path}")
    return data


def _with_default_tool_policy(data: dict[str, Any], config_path: Path) -> dict[str, Any]:
    """Merge `tool_policy.yaml` (beside the config file) under `hooks.tool_policy`; roles set
    in the config file win. Without the file no role has any tool (deny by default)."""
    policy_path = config_path.with_name(TOOL_POLICY_FILE)
    if not policy_path.is_file():
        return data
    hooks = dict(data.get("hooks") or {})
    hooks["tool_policy"] = {**_read_yaml(policy_path), **(hooks.get("tool_policy") or {})}
    return {**data, "hooks": hooks}


def _apply_env_overrides(data: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(json.dumps(data))
    for name, raw in env.items():
        if not name.startswith(ENV_PREFIX) or raw == "":
            continue
        *parents, leaf = name[len(ENV_PREFIX) :].lower().split("__")
        node = out
        for part in parents:
            child = node.get(part)
            if not isinstance(child, dict):
                child = node[part] = {}
            node = child
        node[leaf] = yaml.safe_load(raw)
    return out


def _lookup(data: Mapping[str, Any], dotted: str) -> Any:
    node: Any = data
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


def _secrets_from_env(env: Mapping[str, str]) -> dict[str, str | None]:
    def get(name: str) -> str | None:
        return env.get(name) or None

    return {
        "google_api_key": get("GOOGLE_API_KEY"),
        "google_cloud_project": get("GOOGLE_CLOUD_PROJECT"),
        "google_application_credentials": get("GOOGLE_APPLICATION_CREDENTIALS"),
        "anthropic_api_key": get("ANTHROPIC_API_KEY"),
        "deeprelay_api_key": get("DEEPRELAY_API_KEY"),
        "deeprelay_base_url": get("DEEPRELAY_BASE_URL"),
        "opencode_api_key": get("OPENCODE_API_KEY"),
        "opencode_base_url": get("OPENCODE_BASE_URL"),
        "opencode_session_id": get("OPENCODE_SESSION_ID"),
        "web_search_api_key": get(WEB_SEARCH_KEY),
        "postgres_uri": get("CSA_POSTGRES_URI"),
        "langfuse_public_key": get("LANGFUSE_PUBLIC_KEY"),
        "langfuse_secret_key": get("LANGFUSE_SECRET_KEY"),
        "langfuse_host": get("LANGFUSE_HOST"),
    }


def load_settings(
    config_path: Path = DEFAULT_CONFIG_PATH, env: Mapping[str, str] = os.environ
) -> Settings:
    """Load YAML, apply CSA__ env overrides, attach env secrets; raise ConfigError naming
    every missing secret and unset required parameter."""
    data = _apply_env_overrides(
        _with_default_tool_policy(_read_yaml(config_path), config_path), env
    )
    secrets = _secrets_from_env(env)

    problems = [
        f"unset required parameter: {p}" for p in REQUIRED_PARAMS if _lookup(data, p) in (None, "")
    ]
    if _lookup(data, "models.embedding_model") and not _lookup(data, "models.embedding_dims"):
        problems.append("unset required parameter: models.embedding_dims (embedding_model is set)")
    if _lookup(data, "grounding.web_search.provider") and not secrets["web_search_api_key"]:
        problems.append(f"missing secret: {WEB_SEARCH_KEY} (web search provider is configured)")
    if problems:
        raise ConfigError("; ".join(problems))

    try:
        return Settings.model_validate({**data, "secrets": secrets})
    except ValidationError as e:
        details = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()
        )
        raise ConfigError(f"invalid configuration: {details}") from e


def model_for(settings: Settings, role: str, tier: str) -> str:
    """Model id for a role: its explicit override, else the tier's model."""
    if tier not in TIERS:
        raise ValueError(f"unknown model tier {tier!r}; expected one of {TIERS}")
    return settings.models.overrides.get(role) or str(getattr(settings.models, tier))


def config_hash(settings: Settings) -> str:
    """sha256 of the effective non-secret configuration."""
    effective = settings.model_dump(mode="json", exclude={"secrets"})
    return hashlib.sha256(json.dumps(effective, sort_keys=True).encode()).hexdigest()


def load_thresholds(settings: Settings) -> dict[str, Any]:
    """The `thresholds` mapping of the thresholds file named by `settings.paths.thresholds`."""
    data = _read_yaml(Path(settings.paths.thresholds)).get("thresholds") or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{settings.paths.thresholds}: `thresholds` must be a mapping")
    return data
