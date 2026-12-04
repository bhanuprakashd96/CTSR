from __future__ import annotations

import logging
from pathlib import Path

import pytest
from langgraph.store.memory import InMemoryStore

from csa.config import ConfigError, Settings
from csa.memory.store import NS
from csa.schemas.profile import OrgProfile
from csa.standards.library import load_library, pack_versions
from tests.standards.conftest import control, pack, write_pack

ORG = "acme"


def with_enabled(cfg: Settings, *ids: str) -> Settings:
    return cfg.model_copy(update={"standards": cfg.standards.model_copy(update={"enabled": ids})})


@pytest.fixture
def globals_dir(cfg: Settings, std_dirs: tuple[Path, Path]) -> Settings:
    packs, _ = std_dirs
    write_pack(packs, pack("owasp", [control("owasp:A01", "must")]))
    write_pack(packs, pack("twelve-factor", [control("12f:1")]))
    write_pack(packs, pack("gdpr", [control("gdpr:32", "must")], regime="GDPR"))
    write_pack(packs, pack("pci-dss", [control("pci:3", "must")], regime="PCI-DSS"))
    return with_enabled(cfg, "owasp")


async def test_only_enabled_global_packs_load(globals_dir: Settings, store: InMemoryStore) -> None:
    lib = await load_library(globals_dir, OrgProfile(), store, ORG)
    assert [p.id for p in lib] == ["owasp"]


async def test_compliance_packs_come_only_from_the_profile(
    globals_dir: Settings, store: InMemoryStore
) -> None:
    profile = OrgProfile(compliance=["gdpr", "PCI DSS"])
    lib = await load_library(globals_dir, profile, store, ORG)
    assert {p.id for p in lib} == {"owasp", "gdpr", "pci-dss"}
    none = await load_library(globals_dir, OrgProfile(), store, ORG)
    assert {p.id for p in none} == {"owasp"}


async def test_compliance_phrasing_variants_select_the_regime_pack(
    globals_dir: Settings, store: InMemoryStore
) -> None:
    profile = OrgProfile(compliance=["GDPR (EU)", "PCI DSS v4"])
    lib = await load_library(globals_dir, profile, store, ORG)
    assert {p.id for p in lib} == {"owasp", "gdpr", "pci-dss"}


async def test_compliance_entry_matching_no_pack_is_logged(
    globals_dir: Settings, store: InMemoryStore, caplog: pytest.LogCaptureFixture
) -> None:
    profile = OrgProfile(compliance=["gdpr", "ISO 27001"])
    with caplog.at_level(logging.WARNING, logger="csa.standards.library"):
        lib = await load_library(globals_dir, profile, store, ORG)
    assert {p.id for p in lib} == {"owasp", "gdpr"}
    assert [r.getMessage() for r in caplog.records if "compliance" in r.getMessage()] == [
        "profile.compliance entry 'ISO 27001' matches no standards pack; not enforced"
    ]


async def test_enabling_a_regime_pack_says_it_comes_from_the_profile(
    globals_dir: Settings, store: InMemoryStore
) -> None:
    with pytest.raises(ConfigError, match="profile.compliance"):
        await load_library(with_enabled(globals_dir, "gdpr"), OrgProfile(), store, ORG)


async def test_enabled_pack_that_does_not_exist_fails_loudly(
    cfg: Settings, store: InMemoryStore
) -> None:
    with pytest.raises(ConfigError, match="nope"):
        await load_library(with_enabled(cfg, "nope"), OrgProfile(), store, ORG)


async def test_enterprise_override_wins_and_conflict_is_logged(
    globals_dir: Settings,
    std_dirs: tuple[Path, Path],
    store: InMemoryStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, ent = std_dirs
    ent_pack = pack(
        "acme-sec",
        [control("acme:1", "must"), control("owasp:A01", "must", title="Acme A01")],
        scope="enterprise",
        overrides=["12f:1"],
    )
    write_pack(ent, ent_pack)
    cfg = with_enabled(globals_dir, "owasp", "twelve-factor")
    with caplog.at_level(logging.WARNING, logger="csa.standards.library"):
        lib = await load_library(cfg, OrgProfile(), store, ORG)
    by_id = {p.id: p for p in lib}
    assert by_id["twelve-factor"].controls == []
    assert by_id["owasp"].controls == []
    assert [c.title for c in by_id["acme-sec"].controls if c.id == "owasp:A01"] == ["Acme A01"]
    assert "acme-sec" in caplog.text and "12f:1" in caplog.text and "owasp:A01" in caplog.text


async def test_enterprise_packs_load_from_the_store_and_override_the_directory(
    cfg: Settings, std_dirs: tuple[Path, Path], store: InMemoryStore
) -> None:
    _, ent = std_dirs
    write_pack(ent, pack("acme-arch", [control("a:1")], scope="enterprise"))
    stored = pack("acme-arch", [control("a:2")], scope="enterprise")
    await store.aput(NS.enterprise_packs(ORG), "acme-arch", stored.model_dump(mode="json"))
    other = pack("sop-pack", [control("s:1")], scope="enterprise")
    await store.aput(NS.enterprise_packs(ORG), "sop-pack", other.model_dump(mode="json"))
    lib = await load_library(with_enabled(cfg), OrgProfile(), store, ORG)
    assert {p.id: [c.id for c in p.controls] for p in lib} == {
        "acme-arch": ["a:2"],
        "sop-pack": ["s:1"],
    }


async def test_a_global_scope_pack_in_the_enterprise_dir_is_rejected(
    cfg: Settings, std_dirs: tuple[Path, Path], store: InMemoryStore
) -> None:
    _, ent = std_dirs
    write_pack(ent, pack("sneaky", [control("x:1")], scope="global"))
    with pytest.raises(ConfigError, match="sneaky"):
        await load_library(with_enabled(cfg), OrgProfile(), store, ORG)


def test_pack_versions_record_version_and_build() -> None:
    p = pack("owasp", [control("o:1")])
    assert pack_versions([p]) == {"owasp": "1.0+test"}
