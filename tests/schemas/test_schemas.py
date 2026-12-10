from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from csa.schemas.base import Frozen
from csa.schemas.brief import RequirementBrief
from csa.schemas.decision import (
    COVERAGE_GROUPS,
    Alternative,
    CoverageArea,
    DecisionRecord,
    Evidence,
)
from csa.schemas.design import CloudDesign
from csa.schemas.failure import FailureCategory
from csa.schemas.profile import OrgProfile, load_profile

NOW = datetime(2026, 12, 4, tzinfo=UTC)


def evidence(**kw: Any) -> Evidence:
    base: dict[str, Any] = {
        "claim": "c",
        "source_url": "https://cloud.google.com/run/docs",
        "retrieved_at": NOW,
        "kind": "docs",
    }
    return Evidence(**{**base, **kw})


def record(**kw: Any) -> DecisionRecord:
    base: dict[str, Any] = {
        "id": "D1",
        "stage": "design",
        "layer": CoverageArea.compute_model,
        "question": "q",
        "chosen": "Cloud Run",
        "provider": "gcp",
        "why": "w",
        "alternatives": [Alternative(name="GKE", why_rejected="ops"),
                         Alternative(name="GCE", why_rejected="toil")],
        "flips_when": "f",
        "how": "h",
        "who": "platform",
        "evidence": [evidence()],
        "requirement_ids": ["R1"],
    }  # fmt: skip
    return DecisionRecord(**{**base, **kw})


def test_valid_record_defaults() -> None:
    r = record()
    assert r.review_status == "pending" and r.launch_stage == "n/a"


def test_two_alternatives_required() -> None:
    with pytest.raises(ValidationError, match="2 alternatives"):
        record(alternatives=[Alternative(name="GKE", why_rejected="x")])


def test_not_needed_exempt_from_alternatives() -> None:
    assert record(alternatives=[], not_needed=True).not_needed


@pytest.mark.parametrize("provider", ["third_party", "oss"])
def test_vendor_required_for_non_gcp(provider: str) -> None:
    with pytest.raises(ValidationError, match="vendor"):
        record(provider=provider)
    assert record(provider=provider, vendor="Acme").vendor == "Acme"


def test_requirement_ids_required() -> None:
    with pytest.raises(ValidationError, match="requirement_ids"):
        record(requirement_ids=[])


def test_models_record_needs_surface() -> None:
    with pytest.raises(ValidationError, match="model_surface"):
        record(layer=CoverageArea.models)
    assert record(layer=CoverageArea.models, model_surface="vertex_ai").model_surface
    assert record(layer=CoverageArea.models, alternatives=[], not_needed=True)


def test_coverage_counts() -> None:
    assert len(COVERAGE_GROUPS) == 15
    areas = [a for group in COVERAGE_GROUPS.values() for a in group]
    assert len(areas) == 69 == len(set(areas)) == len(CoverageArea)


def test_failure_category_count() -> None:
    assert len(FailureCategory) == 28


def test_models_are_frozen() -> None:
    r = record()
    with pytest.raises(ValidationError):
        r.chosen = "x"  # type: ignore[misc]
    assert r.model_copy(update={"chosen": "x"}).chosen == "x" and r.chosen == "Cloud Run"


def test_evidence_unverified_literal_and_url_check() -> None:
    assert evidence(source_url="UNVERIFIED").source_url == "UNVERIFIED"
    with pytest.raises(ValidationError):
        evidence(source_url="not a url")


def test_community_evidence_needs_author_and_date() -> None:
    with pytest.raises(ValidationError, match="author"):
        evidence(tier="community")
    assert evidence(tier="community", author="a", published_at=date(2026, 1, 1))


def test_extra_fields_rejected() -> None:
    with pytest.raises(ValidationError):
        Alternative(name="a", why_rejected="b", bogus=1)  # type: ignore[call-arg]


def test_cloud_design_helpers() -> None:
    d = CloudDesign(
        cloud="gcp",
        records=[record(), record(id="D2", layer=CoverageArea.networking)],
    )
    assert d.record("D2").layer == CoverageArea.networking
    with pytest.raises(KeyError):
        d.record("nope")
    assert set(d.records_by_layer()) == {CoverageArea.compute_model, CoverageArea.networking}


def test_brief_roundtrip() -> None:
    b = RequirementBrief(
        goal="g", functional=[], non_functional={}, assumptions=[], missing_critical=[],
        named_clouds=["gcp"], named_products=[], usage_volumes={},
    )  # fmt: skip
    assert RequirementBrief.model_validate_json(b.model_dump_json()) == b


def test_load_profile_inlines_sop_files(tmp_path: Path) -> None:
    (tmp_path / "secrets.md").write_text("Rotate secrets every 90 days.")
    (tmp_path / "p.yaml").write_text(
        "approved_regions: [us-central1]\n"
        "budget_monthly_usd: 5000\n"
        "sops:\n  - secrets.md\n  - Inline SOP text\n"
    )
    p = load_profile(tmp_path / "p.yaml")
    assert p.sops == ["Rotate secrets every 90 days.", "Inline SOP text"]
    assert p.budget_monthly_usd == 5000
    assert p.external_stakeholder_title == "Client stakeholder"


@pytest.mark.parametrize("sop", ["x" * 300, "Rotate keys\x00now"])
def test_load_profile_treats_unpathable_sop_as_inline(tmp_path: Path, sop: str) -> None:
    f = tmp_path / "p.yaml"
    f.write_text(yaml.safe_dump({"sops": [sop]}), encoding="utf-8")
    assert load_profile(f).sops == [sop]


def test_load_profile_json_and_empty(tmp_path: Path) -> None:
    (tmp_path / "p.json").write_text('{"compliance": ["HIPAA"]}')
    assert load_profile(tmp_path / "p.json").compliance == ["HIPAA"]
    (tmp_path / "e.yaml").write_text("")
    assert load_profile(tmp_path / "e.yaml") == OrgProfile()


def test_load_profile_rejects_non_mapping(tmp_path: Path) -> None:
    (tmp_path / "p.yaml").write_text("- a\n- b\n")
    with pytest.raises(ValueError, match="mapping"):
        load_profile(tmp_path / "p.yaml")


def test_manifest_and_review_models() -> None:
    from csa.schemas.manifest import Objection, Ruling, RunManifest

    o = Objection(id="O1", raised_by="security", text="t", evidence=[])
    assert o.severity == "should" and not o.is_human
    assert Ruling(objection_id="O1", outcome="upheld", reasoning="r").dissent == []
    m = RunManifest(
        models={}, prompts={}, skills={}, standards={}, source_maps={},
        config_hash="h", packages={},
    )  # fmt: skip
    assert m.config_hash == "h"


def test_evidence_survives_the_checkpoint_serializer() -> None:
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    original = evidence()
    serde = JsonPlusSerializer(allowed_msgpack_modules=[("csa.schemas.decision", "Evidence")])
    assert serde.loads_typed(serde.dumps_typed(original)) == original


class _Child(Frozen):
    a: str


class _Parent(Frozen):
    child: _Child
    tag: list[str] = []


def test_parent_field_nested_in_a_child_is_hoisted_to_the_parent() -> None:
    got = _Parent.model_validate({"child": {"a": "x", "tag": ["t"]}})
    assert got == _Parent(child=_Child(a="x"), tag=["t"])


def test_nested_parent_field_is_not_hoisted_over_a_value_the_parent_has() -> None:
    with pytest.raises(ValidationError):
        _Parent.model_validate({"child": {"a": "x", "tag": ["t"]}, "tag": ["u"]})


def test_unknown_empty_fields_are_dropped() -> None:
    got = _Parent.model_validate({"child": {"a": "x", "note": None, "extra": []}, "more": {}})
    assert got == _Parent(child=_Child(a="x"))


def test_unknown_field_with_content_is_still_rejected() -> None:
    with pytest.raises(ValidationError):
        _Parent.model_validate({"child": {"a": "x", "note": "kept by mistake"}})
