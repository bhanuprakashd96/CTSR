from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from evals.build_golden import (
    Candidates,
    GoldenCase,
    GoldenSetIncomplete,
    architecture_url,
    build_golden,
    load_golden,
    write_golden,
)
from langgraph.store.memory import InMemoryStore

from csa.config import Settings
from csa.context import build_context
from csa.prompts import PromptRegistry
from csa.runtime.runner import MalformedModelOutput
from evals import build_golden as bg
from tests.fakes import FakeAgentRunner

PAGE = "https://cloud.google.com/architecture/{}"
AWS_PAGE = "https://aws.amazon.com/architecture/{}"
AZURE_PAGE = "https://learn.microsoft.com/azure/architecture/{}"


class Tools:
    def as_langchain_tools(self, role: str) -> list[Any]:
        return []


REQUIREMENT_BODY = (
    "a small team needs a web app with sign-in, a relational store and basic monitoring"
)


def case(
    name: str, complexity: str = "moderate", url: str = "ignored", cloud: str = "gcp"
) -> GoldenCase:
    return GoldenCase(
        cloud=cloud,  # type: ignore[arg-type]
        requirement=f"Requirement {name}: {REQUIREMENT_BODY}",
        complexity=complexity,  # type: ignore[arg-type]
        reference_url=url,
        reference_services=["Cloud Run"],
        reference_failure_modes=["Regional outage"],
    )


def ctx_for(s: Settings, runner: FakeAgentRunner) -> Any:
    return build_context(
        s,
        runner=runner,
        prompts=PromptRegistry(),
        tools={"gcp": Tools(), "aws": Tools(), "azure": Tools()},
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (PAGE.format("big-data/x?utm_source=a#top"), PAGE.format("big-data/x")),
        (PAGE.format("big-data/x/"), PAGE.format("big-data/x")),
        ("https://cloud.google.com/architecture", None),
        ("https://cloud.google.com/run/docs", None),
        ("http://cloud.google.com/architecture/x", None),
        ("https://example.com/architecture/x", None),
    ],
)
def test_architecture_url_keeps_only_architecture_center_pages(
    url: str, expected: str | None
) -> None:
    assert architecture_url(url, "gcp") == expected


@pytest.mark.parametrize(
    ("cloud", "url", "expected"),
    [
        ("aws", AWS_PAGE.format("x?a=1"), AWS_PAGE.format("x")),
        ("aws", PAGE.format("x"), None),
        ("aws", "https://aws.amazon.com/architecture", None),
        (
            "azure",
            "https://learn.microsoft.com/azure/architecture/x/",
            "https://learn.microsoft.com/azure/architecture/x",
        ),
        ("azure", "https://learn.microsoft.com/azure/architecture", None),
        ("gcp", AWS_PAGE.format("x"), None),
    ],
)
def test_architecture_url_accepts_each_cloud_center(
    cloud: str, url: str, expected: str | None
) -> None:
    assert architecture_url(url, cloud) == expected  # type: ignore[arg-type]


async def test_build_golden_derives_one_case_per_distinct_architecture_page(s: Settings) -> None:
    urls = [
        PAGE.format("a?x=1"),
        PAGE.format("a"),
        "https://example.com/other",
        PAGE.format("b"),
        PAGE.format("c"),
        PAGE.format("d"),
    ]
    runner = FakeAgentRunner(
        {
            "eval_builder": [
                Candidates(urls=urls),
                case("a", "simple"),
                MalformedModelOutput("eval_builder", "bad"),
                case("c", "complex"),
                case("d"),
            ]
        }
    )
    cases = await build_golden(ctx_for(s, runner), "gcp", 3)
    assert [c.reference_url for c in cases] == [PAGE.format(x) for x in "acd"]
    assert [c.complexity for c in cases] == ["simple", "complex", "moderate"]
    roles = {call[0] for call in runner.calls}
    assert roles == {"eval_builder"} and PAGE.format("b") in runner.calls[2][2]


async def test_build_golden_for_aws_reads_aws_pages_and_labels_cases(s: Settings) -> None:
    runner = FakeAgentRunner(
        {
            "eval_builder": [
                Candidates(urls=[AWS_PAGE.format("a"), PAGE.format("b"), AWS_PAGE.format("c")]),
                case("a", "simple"),
                case("c", "complex"),
            ]
        }
    )
    cases = await build_golden(ctx_for(s, runner), "aws", 2)
    assert [(c.cloud, c.reference_url) for c in cases] == [
        ("aws", AWS_PAGE.format("a")),
        ("aws", AWS_PAGE.format("c")),
    ]
    assert "AWS" in runner.calls[0][1] and "aws.amazon.com" in runner.calls[0][2]


async def test_build_golden_for_azure_reads_azure_pages_and_labels_cases(s: Settings) -> None:
    runner = FakeAgentRunner(
        {
            "eval_builder": [
                Candidates(
                    urls=[AZURE_PAGE.format("a"), AWS_PAGE.format("b"), AZURE_PAGE.format("c")]
                ),
                case("a", "simple"),
                case("c", "complex"),
            ]
        }
    )
    cases = await build_golden(ctx_for(s, runner), "azure", 2)
    assert [(c.cloud, c.reference_url) for c in cases] == [
        ("azure", AZURE_PAGE.format("a")),
        ("azure", AZURE_PAGE.format("c")),
    ]
    assert "Azure" in runner.calls[0][1]
    assert "learn.microsoft.com/azure/architecture/" in runner.calls[0][2]


def test_main_accepts_the_azure_cloud(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.delenv("CSA_LIVE", raising=False)
    assert bg.main(["--cloud", "azure", "--out", str(tmp_path / "g.json")]) == 0
    assert "SKIPPED" in capsys.readouterr().out


async def test_build_golden_requires_a_simple_and_a_complex_case(s: Settings) -> None:
    runner = FakeAgentRunner(
        {
            "eval_builder": [
                Candidates(urls=[PAGE.format("a"), PAGE.format("b")]),
                case("a"),
                case("b"),
            ]
        }
    )
    with pytest.raises(
        GoldenSetIncomplete, match=r"missing complexity classes: \['simple', 'complex'\]"
    ):
        await build_golden(ctx_for(s, runner), "gcp", 2)


async def test_build_golden_skips_a_case_that_would_leave_no_room_for_the_mix(
    s: Settings,
) -> None:
    urls = [PAGE.format(x) for x in "abc"]
    script = [
        Candidates(urls=urls),
        case("a", "complex"),
        case("b", "complex"),
        case("c", "simple"),
    ]
    runner = FakeAgentRunner({"eval_builder": script})
    cases = await build_golden(ctx_for(s, runner), "gcp", 2)
    assert [(c.reference_url, c.complexity) for c in cases] == [
        (PAGE.format("a"), "complex"),
        (PAGE.format("c"), "simple"),
    ]


async def test_build_golden_names_each_page_label_when_the_mix_is_missing(s: Settings) -> None:
    script = [Candidates(urls=[PAGE.format("a"), PAGE.format("b")]), case("a", "complex")]
    script.append(case("b", "complex"))
    runner = FakeAgentRunner({"eval_builder": script})
    with pytest.raises(GoldenSetIncomplete) as e:
        await build_golden(ctx_for(s, runner), "gcp", 2)
    assert f"complex {PAGE.format('a')}" in str(e.value)
    assert f"complex {PAGE.format('b')}" in str(e.value)


async def test_build_golden_rejects_a_count_too_small_for_the_mix_before_any_call(
    s: Settings,
) -> None:
    runner = FakeAgentRunner({"eval_builder": []})
    with pytest.raises(GoldenSetIncomplete, match="at least 2"):
        await build_golden(ctx_for(s, runner), "gcp", 1)
    assert runner.calls == []


async def test_build_golden_fails_when_the_agent_finds_too_few_pages(s: Settings) -> None:
    script = [Candidates(urls=[PAGE.format("a")]), case("a", "simple")]
    runner = FakeAgentRunner({"eval_builder": script})
    with pytest.raises(GoldenSetIncomplete, match="built 1 of 2"):
        await build_golden(ctx_for(s, runner), "gcp", 2)


def test_golden_set_round_trips_through_json(tmp_path: Path) -> None:
    cases = [case("a", "simple", PAGE.format("a")), case("b", "complex", PAGE.format("b"))]
    write_golden(cases, tmp_path / "golden.json")
    assert load_golden(tmp_path / "golden.json") == cases


async def test_run_in_graph_runs_the_work_under_a_run_identity(
    s: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bg, "make_store", lambda settings: InMemoryStore())
    ctx = ctx_for(s, FakeAgentRunner({}))

    async def work() -> list[GoldenCase]:
        from langgraph.config import get_config

        configurable = get_config()["configurable"]
        assert configurable["org_id"] == s.org_id and configurable["project_id"] == "eval-golden"
        return [case("a", "simple", PAGE.format("a"))]

    assert [c.requirement for c in await bg.run_in_graph(ctx, work)] == [case("a").requirement]


def test_main_skips_without_live_mode(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.delenv("CSA_LIVE", raising=False)
    assert bg.main(["--count", "3", "--out", str(tmp_path / "g.json")]) == 0
    assert "SKIPPED" in capsys.readouterr().out
    assert not (tmp_path / "g.json").exists()


def test_a_case_whose_requirement_is_a_placeholder_is_rejected() -> None:
    fields = {**case("a").model_dump(), "requirement": "placeholder"}
    with pytest.raises(ValueError):
        GoldenCase.model_validate(fields)


def test_the_shipped_golden_set_loads() -> None:
    assert load_golden(bg.DEFAULT_OUT)
