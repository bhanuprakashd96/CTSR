"""The packs shipped under standards/ are consistent with sources.yaml and the library loader."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

import pytest
import yaml
from langgraph.store.memory import InMemoryStore

from csa.config import Settings
from csa.graph.routing import STAGES
from csa.schemas.profile import OrgProfile
from csa.standards.library import load_library
from csa.standards.model import load_pack

STANDARDS = Path(__file__).resolve().parents[2] / "standards"
CATALOG = {p["id"]: p for p in yaml.safe_load((STANDARDS / "sources.yaml").read_text())["packs"]}
SHIPPED = sorted(p for p in STANDARDS.glob("*.yaml") if p.name != "sources.yaml")


def on_hosts(url: str, hosts: list[str]) -> bool:
    host = urlsplit(url).hostname or ""
    return host in hosts or any(host.endswith(f".{h}") for h in hosts)


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_shipped_pack_matches_its_catalog_entry(path: Path) -> None:
    pack = load_pack(path)
    entry = CATALOG[pack.id]
    assert pack.version == str(entry["version"]) and pack.regime == entry.get("regime")
    assert pack.owner_role == entry["owner_role"] and pack.scope == "global"
    assert set(pack.stages) <= set(STAGES) and pack.stages == entry["stages"]
    assert pack.controls
    for control in pack.controls:
        assert control.id.split(":")[0] and control.id.count(":") == 1
        assert on_hosts(control.source_url, entry["hosts"]), control.source_url
        assert control.source_url.startswith("https://")


def test_control_ids_are_unique_across_shipped_packs() -> None:
    ids = [c.id for p in SHIPPED for c in load_pack(p).controls]
    assert len(ids) == len(set(ids))


def test_every_catalog_source_is_an_https_url_on_its_own_hosts() -> None:
    for entry in CATALOG.values():
        for source in entry["sources"]:
            assert source["url"].startswith("https://")
            assert on_hosts(source["url"], entry["hosts"]), source["url"]


async def test_default_config_loads_the_enabled_packs_and_profile_compliance(s: Settings) -> None:
    store = InMemoryStore()
    base = await load_library(s, OrgProfile(), store, "default")
    assert [p.id for p in base] == list(s.standards.enabled)
    with_compliance = await load_library(s, OrgProfile(compliance=["GDPR", "PCI-DSS"]), store, "x")
    assert {p.id for p in with_compliance} - {p.id for p in base} == {"gdpr", "pci-dss"}
