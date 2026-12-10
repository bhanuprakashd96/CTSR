from __future__ import annotations

from datetime import UTC, datetime

from csa.schemas.design import ExceptionApproval
from csa.schemas.profile import OrgProfile
from csa.standards.guardrails import check_hard_guardrails, guardrails_for, violation_rule
from tests.standards.conftest import control, pack, record

PROFILE = OrgProfile(approved_regions=["europe-west1", "europe-west4"])


def lib_with(*controls: object) -> list:  # type: ignore[type-arg]
    return [pack("p", list(controls))]  # type: ignore[arg-type]


def test_banned_service_from_a_must_control() -> None:
    lib = lib_with(control("sec:1", "must", check={"type": "banned_service", "services": ["GKE"]}))
    out = check_hard_guardrails(record(chosen="GKE Autopilot"), lib, OrgProfile())
    assert [violation_rule(v) for v in out] == ["sec:1"]
    assert check_hard_guardrails(record(), lib, OrgProfile()) == []


def test_profile_banned_service_and_license_are_always_enforced() -> None:
    profile = OrgProfile(banned_services=["Cloud Datastore"], banned_licenses=["AGPL"])
    out = check_hard_guardrails(record(chosen="Cloud Datastore"), [], profile)
    assert [violation_rule(v) for v in out] == ["banned_service:Cloud Datastore"]
    oss = record(
        provider="oss", vendor="grafana", chosen="Grafana",
        evidence=[{
            "claim": "Grafana is licensed AGPL-3.0", "source_url": "https://grafana.com/oss/",
            "retrieved_at": datetime(2026, 12, 4, tzinfo=UTC), "kind": "oss",
        }],
    )  # fmt: skip
    assert [violation_rule(v) for v in check_hard_guardrails(oss, [], profile)] == [
        "banned_license:AGPL"
    ]


def test_banned_license_ignores_substring_matches_and_gcp_services() -> None:
    lib = lib_with(control("lic:1", "must", check={"type": "banned_license", "licenses": ["GPL"]}))
    claim = {
        "claim": "licensed AGPL-3.0", "source_url": "https://x.example/", "kind": "oss",
        "retrieved_at": datetime(2026, 12, 4, tzinfo=UTC),
    }  # fmt: skip
    oss = record(provider="oss", vendor="v", chosen="Thing", evidence=[claim])
    assert check_hard_guardrails(oss, lib, OrgProfile()) == []


def test_region_in_uses_check_regions_then_profile_regions() -> None:
    explicit = lib_with(control("reg:1", "must", check={"type": "region_in", "regions": ["us"]}))
    assert check_hard_guardrails(record(), explicit, PROFILE)[0].startswith("reg:1: ")
    fallback = lib_with(control("reg:2", "must", check={"type": "region_in"}))
    assert check_hard_guardrails(record(), fallback, PROFILE) == []
    bad = record(chosen="Cloud Run in us-central1")
    assert [violation_rule(v) for v in check_hard_guardrails(bad, fallback, PROFILE)] == ["reg:2"]


def test_region_in_accepts_a_region_family_prefix() -> None:
    lib = lib_with(control("reg:1", "must", check={"type": "region_in", "regions": ["europe"]}))
    assert check_hard_guardrails(record(chosen="Spanner in europe-west4"), lib, OrgProfile()) == []


def test_required_area_flags_not_needed() -> None:
    lib = lib_with(control("req:1", "must", check={"type": "required_area", "area": "encryption"}))
    skipped = record(layer="encryption", not_needed=True, alternatives=[])
    assert [violation_rule(v) for v in check_hard_guardrails(skipped, lib, OrgProfile())] == [
        "req:1"
    ]
    assert check_hard_guardrails(record(layer="encryption"), lib, OrgProfile()) == []
    assert check_hard_guardrails(record(layer="cdn", not_needed=True), lib, OrgProfile()) == []


def test_launch_stage_ga_flags_preview() -> None:
    lib = lib_with(control("ga:1", "must", check={"type": "launch_stage_ga"}))
    assert [
        violation_rule(v)
        for v in check_hard_guardrails(record(launch_stage="preview"), lib, OrgProfile())
    ] == ["ga:1"]
    assert check_hard_guardrails(record(), lib, OrgProfile()) == []


def test_should_controls_with_checks_are_not_enforced() -> None:
    lib = lib_with(control("ga:1", "should", check={"type": "launch_stage_ga"}))
    assert check_hard_guardrails(record(launch_stage="preview"), lib, OrgProfile()) == []


def test_applies_to_scopes_a_check() -> None:
    lib = lib_with(
        control("ga:1", "must", applies_to=["encryption"], check={"type": "launch_stage_ga"})
    )
    assert check_hard_guardrails(record(launch_stage="preview"), lib, OrgProfile()) == []


def test_must_deviation_is_a_violation_and_should_deviation_is_not() -> None:
    lib = lib_with(control("m:1", "must"), control("s:1", "should"))
    dev = [
        {"control_id": "m:1", "reason": "r", "compensating_measure": "c"},
        {"control_id": "s:1", "reason": "r", "compensating_measure": "c"},
    ]
    out = check_hard_guardrails(record(controls_deviated=dev), lib, OrgProfile())
    assert [violation_rule(v) for v in out] == ["m:1"]


def test_approved_exception_suppresses_only_its_rule() -> None:
    lib = lib_with(control("m:1", "must"), control("m:2", "must"))
    dev = [
        {"control_id": cid, "reason": "r", "compensating_measure": "c"} for cid in ("m:1", "m:2")
    ]
    ex = ExceptionApproval(
        id="e1", rule="m:1", approver="ciso", reason="ok", at=datetime(2026, 12, 4, tzinfo=UTC)
    )
    out = check_hard_guardrails(record(controls_deviated=dev), lib, OrgProfile(), [ex])
    assert [violation_rule(v) for v in out] == ["m:2"]


def test_guardrails_for_orders_enterprise_then_must_and_filters_by_stage_and_area() -> None:
    glob = pack(
        "g", [control("g:should", "should"), control("g:must", "must", applies_to=["secrets"])],
        stages=["cloud_design"],
    )  # fmt: skip
    ent = pack(
        "e", [control("e:should", "should"), control("e:must", "must")],
        scope="enterprise", stages=["cloud_design"],
    )  # fmt: skip
    other_stage = pack("o", [control("o:1", "must")], stages=["planning"])
    text = guardrails_for([glob, ent, other_stage], stage="cloud_design", areas=["secrets"])
    order = [text.index(i) for i in ("e:must", "e:should", "g:must", "g:should")]
    assert order == sorted(order)
    assert "o:1" not in text
    assert "never in `controls_deviated`" in text  # a must departure is a hard violation
    no_area = guardrails_for([glob, ent], stage="cloud_design", areas=[])
    assert "g:must" not in no_area and "g:should" in no_area


def test_guardrails_for_is_empty_when_nothing_applies() -> None:
    assert (
        guardrails_for(
            [pack("g", [control("g:1")], stages=["planning"])], stage="framing", areas=[]
        )
        == ""
    )


def test_aws_and_azure_regions_matched_by_region_check_and_profile_regions() -> None:
    lib = lib_with(
        control(
            "reg:eu", "must", check={"type": "region_in", "regions": ["eu-west-1", "westeurope"]}
        )
    )
    assert (
        check_hard_guardrails(record(chosen="Lambda", how="Deploy in eu-west-1"), lib, OrgProfile())
        == []
    )
    assert (
        check_hard_guardrails(
            record(chosen="Functions", how="Deploy in westeurope"), lib, OrgProfile()
        )
        == []
    )
    assert [
        violation_rule(v)
        for v in check_hard_guardrails(
            record(chosen="Lambda", how="Deploy in us-east-1"), lib, OrgProfile()
        )
    ] == ["reg:eu"]

    # Without an applicable must region_in control, profile.approved_regions enforces region.
    profile = OrgProfile(approved_regions=["eu-west-1", "westeurope"])
    assert (
        check_hard_guardrails(record(chosen="Lambda", how="Deploy in eu-west-1"), [], profile) == []
    )
    assert [
        violation_rule(v)
        for v in check_hard_guardrails(
            record(chosen="Functions", how="Deploy in eastus"), [], profile
        )
    ] == ["approved_region:eastus"]
