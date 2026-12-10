from pathlib import Path
from typing import Any

import pytest
import yaml

from csa.config import ConfigError, Settings, config_hash, load_settings, model_for


def test_missing_models_are_all_named(default_yaml: Path, tmp_path: Path) -> None:
    bare = tmp_path / "csa.yaml"  # no modes/ beside it, so no mode supplies the models
    bare.write_text(default_yaml.read_text())
    with pytest.raises(ConfigError) as e:
        load_settings(bare, {"CSA__MODELS__CLAUDE_CODE": "false"})
    assert "models.reasoning" in str(e.value) and "models.fast" in str(e.value)
    assert "GOOGLE_API_KEY" not in str(e.value) and "embedding" not in str(e.value)
    assert load_settings(bare, {}).models.claude_code  # the flag needs no model ids


def test_chat_models_alone_are_enough_to_start(default_yaml: Path) -> None:
    got = load_settings(
        default_yaml, {"CSA__MODELS__REASONING": "openai:m", "CSA__MODELS__FAST": "openai:m"}
    )
    assert got.secrets.google_api_key is None and got.secrets.google_cloud_project is None
    assert got.models.embedding_model is None and got.models.embedding_dims is None


def test_embedding_model_without_dims_is_a_config_error(
    default_yaml: Path, full_env: dict[str, str]
) -> None:
    env = {k: v for k, v in full_env.items() if k != "CSA__MODELS__EMBEDDING_DIMS"}
    with pytest.raises(ConfigError, match="models.embedding_dims"):
        load_settings(default_yaml, env)


def test_env_override_beats_yaml(default_yaml: Path, full_env: dict[str, str]) -> None:
    got = load_settings(default_yaml, {**full_env, "CSA__REVIEW__MAX_DEBATE_ROUNDS": "5"})
    assert got.review.max_debate_rounds == 5


def test_deep_mode_keeps_three_review_rounds_and_no_revision_limit(
    default_yaml: Path, full_env: dict[str, str]
) -> None:
    deep = load_settings(default_yaml, {**full_env, "CSA_RUN_MODE": "deep"})
    assert (deep.review.max_debate_rounds, deep.review.max_external_rounds) == (3, 3)
    assert deep.resilience.design_revision_timeout_s is None
    assert deep.resilience.fail_fast_on_quota is False
    assert deep.design.specialist_merges == {}
    assert deep.design.compact_sources is False
    assert (deep.cache.compact_tool_args, deep.cache.hidden_tools) == (False, ())
    assert deep.cache.summarize_trigger_tokens is None
    assert deep.design.outline_first is True
    assert deep.design.pipeline == "agents"
    assert deep.resilience.run_model_call_ceiling == 20000


def test_smart_mode_keeps_model_requests_small(
    default_yaml: Path, full_env: dict[str, str]
) -> None:
    smart = load_settings(default_yaml, {**full_env, "CSA_RUN_MODE": "smart"})
    assert smart.design.compact_sources is True
    assert smart.cache.compact_tool_args is True
    assert set(smart.cache.hidden_tools) == {"ls", "glob", "grep"}
    assert smart.cache.compact_keep_recent_tools == 2
    assert smart.cache.summarize_trigger_tokens == 24000
    assert smart.design.outline_first is True
    assert smart.design.pipeline == "synthesis"
    assert smart.resilience.run_model_call_ceiling == 30


def test_shipped_defaults(s: Settings) -> None:
    # smart mode: the board rules once, with no revision round
    assert (s.review.max_debate_rounds, s.review.max_external_rounds) == (0, 1)
    assert s.review.max_clarification_rounds == 1  # smart mode
    assert s.grounding.max_evidence_age_days["price"] == 7
    assert s.resilience.run_model_call_ceiling == 30  # smart mode
    assert s.resilience.max_tool_turns == 12
    assert s.resilience.run_spend_limit_usd is None
    assert s.org_id == "default"
    assert s.cost.tiers == ("low", "expected", "peak")
    assert s.documents.allowed_types == ("md", "txt", "pdf", "docx", "pptx")
    assert s.models.fallbacks == {"reasoning": (), "fast": ()}
    assert s.models.structured_output == "tool"
    assert s.secrets.google_api_key.get_secret_value() == "test-key"


def test_nested_and_list_env_overrides_are_yaml_parsed(
    default_yaml: Path, full_env: dict[str, str]
) -> None:
    got = load_settings(
        default_yaml,
        {
            **full_env,
            "CSA__MODELS__OVERRIDES__LEAD": "google_genai:lead-x",
            "CSA__COST__TIERS": "[a, b]",
            "CSA__GROUNDING__MAX_EVIDENCE_AGE_DAYS__PRICE": "1",
        },
    )
    assert got.models.overrides == {"lead": "google_genai:lead-x"}
    assert got.cost.tiers == ("a", "b")
    assert got.grounding.max_evidence_age_days["price"] == 1


def test_unknown_env_key_and_bad_value_are_config_errors(
    default_yaml: Path, full_env: dict[str, str]
) -> None:
    with pytest.raises(ConfigError, match="bogus"):
        load_settings(default_yaml, {**full_env, "CSA__REVIEW__BOGUS": "1"})
    with pytest.raises(ConfigError, match="max_debate_rounds"):
        load_settings(default_yaml, {**full_env, "CSA__REVIEW__MAX_DEBATE_ROUNDS": "many"})


def test_web_search_provider_requires_its_api_key(
    default_yaml: Path, full_env: dict[str, str]
) -> None:
    env = {**full_env, "CSA__GROUNDING__WEB_SEARCH__PROVIDER": "tavily"}
    with pytest.raises(ConfigError, match="CSA_WEB_SEARCH_API_KEY"):
        load_settings(default_yaml, env)
    ok = load_settings(default_yaml, {**env, "CSA_WEB_SEARCH_API_KEY": "k"})
    assert ok.grounding.web_search.provider == "tavily"


def test_model_for_role_override_else_tier(default_yaml: Path, full_env: dict[str, str]) -> None:
    got = load_settings(default_yaml, {**full_env, "CSA__MODELS__OVERRIDES__LEAD": "x:lead"})
    assert model_for(got, "lead", "fast") == "x:lead"
    assert model_for(got, "other", "fast") == "google_genai:fast-x"
    assert model_for(got, "other", "reasoning") == "google_genai:reasoning-x"
    with pytest.raises(ValueError, match="tier"):
        model_for(got, "other", "huge")


def test_config_hash_ignores_secrets_and_changes_with_config(
    default_yaml: Path, full_env: dict[str, str]
) -> None:
    s = load_settings(default_yaml, full_env)
    other_secret = load_settings(default_yaml, {**full_env, "GOOGLE_API_KEY": "different"})
    assert config_hash(s) == config_hash(other_secret)
    changed = load_settings(default_yaml, {**full_env, "CSA__REVIEW__MAX_DEBATE_ROUNDS": "4"})
    assert config_hash(s) != config_hash(changed)
    assert len(config_hash(s)) == 64


def test_settings_are_frozen(s: Settings) -> None:
    with pytest.raises(Exception, match="frozen"):
        s.org_id = "other"  # type: ignore[misc]


def test_secrets_not_in_repr(s: Settings) -> None:
    assert "test-key" not in repr(s)


def test_missing_config_file_is_config_error(tmp_path: Path, full_env: dict[str, str]) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.yaml", full_env)


def test_default_config_path_is_cwd_relative(
    default_yaml: Path, full_env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "csa.yaml").write_text(default_yaml.read_text())
    monkeypatch.chdir(tmp_path)
    assert load_settings(env=full_env).org_id == "default"


def test_non_mapping_yaml_is_config_error(tmp_path: Path, full_env: dict[str, str]) -> None:
    bad = tmp_path / "csa.yaml"
    bad.write_text(yaml.safe_dump(["a"]))
    with pytest.raises(ConfigError, match="mapping"):
        load_settings(bad, full_env)


def test_blank_env_override_keeps_yaml_value(
    default_yaml: Path, full_env: dict[str, str], tmp_path: Path
) -> None:
    cfg = yaml.safe_load(default_yaml.read_text())
    cfg["models"]["reasoning"] = "from-yaml"
    path = tmp_path / "csa.yaml"
    path.write_text(yaml.safe_dump(cfg))
    got = load_settings(path, {**full_env, "CSA__MODELS__REASONING": ""})
    assert got.models.reasoning == "from-yaml"


@pytest.mark.parametrize(
    "key", ["CSA__RESILIENCE__STAGE_TIMEOUTS_S__FRAMING", "CSA__RESILIENCE__ROLE_TIMEOUTS__EDGE"]
)
def test_a_timeout_of_zero_is_a_config_error(
    default_yaml: Any, full_env: dict[str, str], key: str
) -> None:
    with pytest.raises(ConfigError):
        load_settings(default_yaml, {**full_env, key: "0"})


def test_smart_is_the_default_run_mode(default_yaml: Any, full_env: dict[str, str]) -> None:
    s = load_settings(default_yaml, full_env)
    assert s.run_mode == "smart"
    assert s.resilience.role_tool_turns["ideation"] == 5
    assert s.resilience.revision_tools == ("fetch_official_page", "verify_claim")
    assert s.review.max_clarification_rounds == 1


def test_deep_mode_keeps_the_full_research_budget(
    default_yaml: Any, full_env: dict[str, str]
) -> None:
    s = load_settings(default_yaml, {**full_env, "CSA_RUN_MODE": "deep"})
    assert s.run_mode == "deep"
    assert s.resilience.role_tool_turns == {} and s.resilience.revision_tools is None
    assert s.review.max_clarification_rounds == 2
    smart = load_settings(default_yaml, full_env).resilience
    assert s.resilience.model_timeout_s > smart.model_timeout_s
    assert all(s.resilience.stage_timeouts_s[k] >= v for k, v in smart.stage_timeouts_s.items())


def test_env_overrides_beat_the_run_mode(default_yaml: Any, full_env: dict[str, str]) -> None:
    env = {**full_env, "CSA_RUN_MODE": "deep", "CSA__REVIEW__MAX_CLARIFICATION_ROUNDS": "0"}
    assert load_settings(default_yaml, env).review.max_clarification_rounds == 0


def test_an_unknown_run_mode_is_a_config_error(default_yaml: Any, full_env: dict[str, str]) -> None:
    with pytest.raises(ConfigError, match="CSA_RUN_MODE"):
        load_settings(default_yaml, {**full_env, "CSA_RUN_MODE": "turbo"})


def test_run_mode_is_not_an_env_override(default_yaml: Any, full_env: dict[str, str]) -> None:
    with pytest.raises(ConfigError, match="CSA_RUN_MODE"):
        load_settings(default_yaml, {**full_env, "CSA__RUN_MODE": "deep"})


def test_a_missing_mode_file_is_a_config_error(
    default_yaml: Path, full_env: dict[str, str], tmp_path: Path
) -> None:
    bare = tmp_path / "csa.yaml"
    bare.write_text(default_yaml.read_text())
    with pytest.raises(ConfigError, match="modes/deep.yaml"):
        load_settings(bare, {**full_env, "CSA_RUN_MODE": "deep"})


def test_the_claude_code_flag_runs_every_tier_on_claude_code(
    default_yaml: Path, full_env: dict[str, str]
) -> None:
    flag = {"CSA__MODELS__CLAUDE_CODE": "true"}
    on = load_settings(
        default_yaml, {**full_env, **flag, "CSA__MODELS__OVERRIDES": "{ideation: opencode:x}"}
    )
    assert on.models.reasoning == "claude-code:claude-sonnet-5-5"
    assert on.models.fast == "claude-code:claude-haiku-5-5"
    assert on.models.overrides == {} and on.models.fallbacks == {}
    assert model_for(on, "ideation", "reasoning") == "claude-code:claude-sonnet-5-5"
    fast = {"CSA__MODELS__CLAUDE_CODE_MODELS__FAST": "claude-code:claude-sonnet-5-5"}
    picked = load_settings(default_yaml, {**full_env, **flag, **fast})
    assert picked.models.fast == "claude-code:claude-sonnet-5-5"
    off = load_settings(default_yaml, full_env)
    assert not off.models.claude_code and off.models.reasoning == full_env["CSA__MODELS__REASONING"]
    shipped = load_settings(default_yaml, {})
    assert shipped.models.claude_code and shipped.models.reasoning.startswith("claude-code:")
