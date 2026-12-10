"""Global configuration: one YAML file, env overrides, secrets from env only."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

from csa.schemas.decision import COVERAGE_GROUPS
from sitemapper.models import MapConfig

ENV_PREFIX = "CSA__"
DEFAULT_CONFIG_PATH = Path("config/csa.yaml")
TOOL_POLICY_FILE = "tool_policy.yaml"
RUN_MODE_ENV = "CSA_RUN_MODE"
RUN_MODES = ("smart", "deep")
MODES_DIR = "modes"
RunMode = Literal["smart", "deep"]
TIERS = ("reasoning", "fast")
REQUIRED_PARAMS = ("models.reasoning", "models.fast")
CLAUDE_CODE_MODELS = {
    "reasoning": "claude-code:claude-sonnet-5-5",
    "fast": "claude-code:claude-haiku-5-5",
}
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
    # per tier: how much hidden reasoning a relay model may spend (none, low, medium, high);
    # a tier not listed uses the model's default
    reasoning_effort: dict[str, Literal["none", "low", "medium", "high"]] = {}
    embedding_model: str | None = None
    embedding_dims: int | None = None
    # tool: the answer is a tool call (any tool-calling model); provider: the provider enforces
    # the JSON schema, for models whose long tool-call JSON comes back malformed
    structured_output: Literal["tool", "provider"] = "tool"
    # true: every role runs on the Claude Code CLI with `claude_code_models` per tier; role
    # overrides and fallbacks (other providers) are ignored
    claude_code: bool = False
    claude_code_models: dict[str, str] = CLAUDE_CODE_MODELS

    @model_validator(mode="before")
    @classmethod
    def _use_claude_code(cls, data: Any) -> Any:
        if not (isinstance(data, dict) and data.get("claude_code")):
            return data
        chosen = {**CLAUDE_CODE_MODELS, **(data.get("claude_code_models") or {})}
        return {**data, **{t: chosen[t] for t in TIERS}, "overrides": {}, "fallbacks": {}}


class Review(_Frozen):
    max_debate_rounds: int
    max_clarification_rounds: int
    max_external_rounds: int
    external_review_default: bool
    review_gates_default: tuple[str, ...]
    independent_review: bool = False
    # Off: board objections that map to no decision record no longer re-run every coverage
    # area; the lead revises the design-wide artefacts on its own.
    rerun_all_for_unmapped: bool = True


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


PositiveSeconds = Annotated[float, Field(gt=0)]


class Resilience(_Frozen):
    model_timeout_s: float = Field(gt=0)
    tool_timeout_s: float = Field(gt=0)
    max_tool_turns: int = Field(ge=1)
    role_tool_turns: dict[str, Annotated[int, Field(ge=1)]] = {}
    revision_tools: tuple[str, ...] | None = None
    run_model_call_ceiling: int = Field(ge=1)
    run_spend_limit_usd: float | None = Field(default=None, ge=0)
    model_usd_per_mtok: dict[str, float]
    role_timeouts: dict[str, PositiveSeconds] = {}
    timeout_escalation: float = Field(default=2.0, ge=1)
    max_model_timeout_s: float = Field(default=300.0, gt=0)
    max_attempts_per_request: int = Field(default=3, ge=1)
    stage_timeout_s: float = Field(default=900.0, gt=0)
    stage_timeouts_s: dict[str, PositiveSeconds] = {}
    # Soft limit on a design revision: past it the earlier design is kept and the run goes on.
    design_revision_timeout_s: PositiveSeconds | None = None
    # first design pass: past this, the finished records form the design and gaps are noted
    design_salvage_s: PositiveSeconds | None = None
    # A provider's spent usage quota ends the run at once instead of being retried as a 429.
    fail_fast_on_quota: bool = False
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
    compact_tool_args: bool = False  # also shorten bulky arguments of older tool calls
    hidden_tools: tuple[str, ...] = ()  # tools never offered to an agent
    # Design agents: None keeps the deepagents summarizer (85% of the window, or 170k tokens)
    summarize_trigger_tokens: int | None = Field(default=None, ge=1)
    summarize_keep_messages: int = Field(default=6, ge=1)


class Diagramming(_Frozen):
    enabled: bool = True
    use_mcp: bool = True
    mcp_command: str = "npx"
    mcp_args: tuple[str, ...] = ("-y", "@drawio/mcp@1.14.0")
    # The five mandatory view kinds (overview, context, deployment, security, sequence) need
    # at least five views.
    max_views: int = Field(default=6, ge=5, le=10)
    tier: Literal["reasoning", "fast"] = "fast"
    # Off: plan and draw the views deterministically from the design, with no model calls.
    use_agent: bool = True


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


class Design(_Frozen):
    # absorbing group -> groups whose areas its specialist also designs (one agent, not several)
    specialist_merges: dict[str, tuple[str, ...]] = {}
    # list only each area's official pages; source_map_lookup gives their tools and holdings
    compact_sources: bool = False
    # the lead fixes an architecture outline, checked in code, before any specialist starts
    outline_first: bool = False
    # agents: research-and-write agent loops; synthesis: evidence fetched in code, then one
    # structured call per batch of areas, tool-free grounded stages and a single board call
    pipeline: Literal["agents", "synthesis"] = "agents"
    # synthesis batch -> coverage groups it designs in one call; unlisted groups form one more
    synthesis_batches: dict[str, tuple[str, ...]] = {}
    pack_max_pages: int = Field(default=40, ge=1)  # pages fetched into the evidence pack

    @field_validator("specialist_merges")
    @classmethod
    def _known_groups(cls, merges: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
        named = [g for absorber, absorbed in merges.items() for g in (absorber, *absorbed)]
        _check_groups(named, "merge")
        return merges

    @field_validator("synthesis_batches")
    @classmethod
    def _batch_groups(cls, batches: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
        _check_groups([g for groups in batches.values() for g in groups], "batch")
        return batches


def _check_groups(named: list[str], what: str) -> None:
    unknown = sorted(set(named) - set(COVERAGE_GROUPS))
    if unknown:
        raise ValueError(f"unknown coverage groups: {unknown}")
    if len(named) != len(set(named)):
        raise ValueError(f"a coverage group may appear in only one {what}, once")


class Settings(_Frozen):
    run_mode: RunMode = "smart"
    models: Models
    review: Review
    grounding: Grounding
    resilience: Resilience
    cache: Cache
    diagramming: Diagramming = Diagramming()
    design: Design = Design()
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


def _merged(base: dict[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """`base` with `overlay` laid over it: mappings merge key by key, other values replace."""
    out = dict(base)
    for key, value in overlay.items():
        both = isinstance(value, Mapping) and isinstance(out.get(key), dict)
        out[key] = _merged(out[key], value) if both else value
    return out


def _with_run_mode(
    data: dict[str, Any], config_path: Path, env: Mapping[str, str]
) -> dict[str, Any]:
    """Lay `modes/<mode>.yaml` (beside the config file) over the config. The mode comes from
    CSA_RUN_MODE, else the config's `run_mode`, else smart. A chosen mode must have its file;
    the default mode without one runs the config as it is."""
    if f"{ENV_PREFIX}RUN_MODE" in env:
        raise ConfigError(f"set the run mode with {RUN_MODE_ENV}, not {ENV_PREFIX}RUN_MODE")
    chosen = env.get(RUN_MODE_ENV) or data.get("run_mode")
    mode = chosen or RUN_MODES[0]
    if mode not in RUN_MODES:
        raise ConfigError(f"{RUN_MODE_ENV} must be one of {RUN_MODES}, not {mode!r}")
    overlay_path = config_path.parent / MODES_DIR / f"{mode}.yaml"
    if chosen and not overlay_path.is_file():
        raise ConfigError(f"run mode {mode!r} has no {MODES_DIR}/{mode}.yaml beside {config_path}")
    overlay = _read_yaml(overlay_path) if overlay_path.is_file() else {}
    return {**_merged(data, overlay), "run_mode": mode}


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
    base = _with_default_tool_policy(_read_yaml(config_path), config_path)
    data = _apply_env_overrides(_with_run_mode(base, config_path, env), env)
    secrets = _secrets_from_env(env)

    problems = [
        f"unset required parameter: {p}"
        for p in REQUIRED_PARAMS
        if _lookup(data, p) in (None, "") and not _lookup(data, "models.claude_code")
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
