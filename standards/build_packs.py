"""Build and refresh the curated standards packs from their official sources.

    CSA_LIVE=1 uv run python standards/build_packs.py build   [--pack ID ...]
    CSA_LIVE=1 uv run python standards/build_packs.py refresh [--pack ID ...]

`build` downloads each pack's official PDF/DOCX/HTML (`sources.yaml`), keeps the raw file with
its URL, retrieval time and sha256, converts it with markitdown, has an agent extract the
controls with citations, and writes `standards/<id>.yaml`. `refresh` downloads again; for a pack
whose hash changed it rebuilds, prints the changed control ids and logs them to the store so
refine and `csa versions` can flag the designs that cite them.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import yaml
from langgraph.store.base import BaseStore
from markitdown import MarkItDown

from csa.config import Settings, load_settings
from csa.grounding.fetch import _get
from csa.memory.store import make_store
from csa.prompts import PromptRegistry
from csa.runtime.runner import AgentRunner, LangChainAgentRunner
from csa.schemas.base import Frozen
from csa.schemas.decision import CoverageArea
from csa.standards.library import record_standards_changes
from csa.standards.model import Control, SourceDoc, StandardsPack, load_pack

HERE = Path(__file__).resolve().parent
EXTRACT_ROLE = "document_extractor"
PROMPT_NAME = "extract_standards"
EXTENSIONS = {"text/html": "html", "application/pdf": "pdf"}
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
EXTENSIONS[DOCX] = "docx"
USER_AGENT = "csa-standards-builder/1.0"


class BuildError(Exception):
    """A pack could not be built from its sources."""


class SourceSpec(Frozen):
    url: str
    media_type: str


class PackSpec(Frozen):
    id: str
    name: str
    version: str
    owner_role: str
    stages: list[str]
    hosts: list[str]
    sources: list[SourceSpec]
    scope: Literal["global"] = "global"
    regime: str | None = None
    access: Literal["open", "summary_only"] = "open"


class Defaults(Frozen):
    extract_chunk_chars: int


class Catalog(Frozen):
    defaults: Defaults
    packs: list[PackSpec]

    def select(self, ids: Sequence[str]) -> list[PackSpec]:
        known = {p.id: p for p in self.packs}
        unknown = [i for i in ids if i not in known]
        if unknown:
            raise BuildError(f"unknown packs {unknown}; see sources.yaml")
        return [known[i] for i in ids] if ids else list(self.packs)


class ExtractedControl(Frozen):
    id: str
    title: str
    summary: str
    applies_to: list[CoverageArea]
    source_url: str
    severity: Literal["must", "should"] = "should"


class ExtractedControls(Frozen):
    controls: list[ExtractedControl]


def load_catalog(path: Path = HERE / "sources.yaml") -> Catalog:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Catalog.model_validate({"defaults": raw["defaults"], "packs": raw["packs"]})


def _on_hosts(url: str, hosts: Sequence[str]) -> bool:
    host = httpx.URL(url).host
    return host in hosts or any(host.endswith(f".{h}") for h in hosts)


async def download(
    spec: PackSpec, client: httpx.AsyncClient, raw_dir: Path, now: datetime
) -> list[tuple[SourceDoc, Path]]:
    """Fetch every source of the pack (each redirect hop must stay on `spec.hosts`) and keep the
    raw bytes under `raw_dir/<pack id>/`."""
    docs: list[tuple[SourceDoc, Path]] = []
    for source in spec.sources:
        response = await _get(source.url, client, frozenset(spec.hosts))
        if response.status_code != 200 or not response.content:
            raise BuildError(
                f"{spec.id}: {source.url} gave HTTP {response.status_code} with "
                f"{len(response.content)} bytes (the host may refuse automated downloads)"
            )
        digest = hashlib.sha256(response.content).hexdigest()
        target = raw_dir / spec.id / f"{digest[:12]}.{EXTENSIONS.get(source.media_type, 'bin')}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(response.content)
        doc = SourceDoc(
            url=source.url,
            retrieved_at=now,
            sha256=digest,
            path=os.path.relpath(target, HERE.parent),
            media_type=source.media_type,
        )
        docs.append((doc, target))
    return docs


def convert(path: Path) -> str:
    return str(MarkItDown().convert(str(path)).text_content)


def _chunks(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)] or [""]


def _qualified(pack_id: str, control_id: str) -> str:
    prefix = f"{pack_id}:"
    return control_id if control_id.startswith(prefix) else f"{prefix}{control_id}"


async def extract_controls(
    runner: AgentRunner, spec: PackSpec, texts: Sequence[tuple[str, str]], system: str, chunk: int
) -> list[Control]:
    """Agent-extract controls from each source text. A control must cite one of the pack's own
    source URLs, on its standards host; ids are made unique across packs by the pack prefix."""
    allowed = {s.url for s in spec.sources}
    controls: dict[str, Control] = {}
    for url, text in texts:
        for piece in _chunks(text, chunk):
            user = (
                f"Pack id: {spec.id}\nStandard: {spec.name} {spec.version}\n"
                f"Access: {'summary only' if spec.access == 'summary_only' else 'open text'}\n"
                f"Source URL: {url}\nAllowed coverage areas: "
                f"{', '.join(a.value for a in CoverageArea)}\n\n{piece}"
            )
            out = await runner.run(EXTRACT_ROLE, system=system, user=user, schema=ExtractedControls)
            for c in out.controls:
                if c.source_url not in allowed or not _on_hosts(c.source_url, spec.hosts):
                    raise BuildError(f"{spec.id}: control {c.id} cites {c.source_url!r}")
                cid = _qualified(spec.id, c.id)
                controls.setdefault(cid, Control(**{**c.model_dump(), "id": cid}))
    return list(controls.values())


def build_id(docs: Sequence[SourceDoc]) -> str:
    """Deterministic build id: the same source bytes always give the same build."""
    joined = "|".join(sorted(f"{d.url}={d.sha256}" for d in docs))
    return hashlib.sha256(joined.encode()).hexdigest()[:12]


async def build_from_docs(
    spec: PackSpec,
    docs: Sequence[tuple[SourceDoc, Path]],
    *,
    runner: AgentRunner,
    system: str,
    chunk: int,
) -> StandardsPack:
    texts = [(d.url, await asyncio.to_thread(convert, path)) for d, path in docs]
    controls = await extract_controls(runner, spec, texts, system, chunk)
    if not controls:
        raise BuildError(f"{spec.id}: no controls extracted")
    sources = [d for d, _ in docs]
    return StandardsPack(
        id=spec.id,
        name=spec.name,
        version=spec.version,
        pack_build=build_id(sources),
        scope="global",
        owner_role=spec.owner_role,
        stages=spec.stages,
        controls=controls,
        sources=sources,
        regime=spec.regime,
    )


def _fingerprint(c: Control) -> dict[str, Any]:
    return c.model_dump(mode="json")


def changed_control_ids(old: StandardsPack, new: StandardsPack) -> list[str]:
    """Control ids added, removed or edited between two builds of a pack."""
    before = {c.id: _fingerprint(c) for c in old.controls}
    after = {c.id: _fingerprint(c) for c in new.controls}
    return sorted(i for i in before.keys() | after.keys() if before.get(i) != after.get(i))


def write_pack(pack: StandardsPack, out_dir: Path) -> Path:
    path = out_dir / f"{pack.id}.yaml"
    path.write_text(
        yaml.safe_dump(pack.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


class Summary(Frozen):
    built: list[str] = []
    summary_only: list[str] = []
    unchanged: list[str] = []
    changed: dict[str, list[str]] = {}
    failed: dict[str, str] = {}

    def lines(self) -> list[str]:
        out = [f"built: {', '.join(self.built) or '-'}"]
        if self.summary_only:
            out.append(f"summary-only (paywalled): {', '.join(self.summary_only)}")
        if self.unchanged:
            out.append(f"unchanged: {', '.join(self.unchanged)}")
        out += [f"changed {p}: {', '.join(ids) or '(none)'}" for p, ids in self.changed.items()]
        out += [f"FAILED {p}: {why}" for p, why in self.failed.items()]
        return out


async def _build_or_refresh(
    spec: PackSpec,
    command: Literal["build", "refresh"],
    *,
    client: httpx.AsyncClient,
    runner: AgentRunner,
    system: str,
    chunk: int,
    out_dir: Path,
    raw_dir: Path,
    now: datetime,
) -> tuple[StandardsPack, list[str] | None] | None:
    """The rebuilt pack (not yet written) and, on refresh, its changed control ids (None for a
    first build); None when a refresh finds every source hash unchanged."""
    docs = await download(spec, client, raw_dir, now)
    existing = out_dir / f"{spec.id}.yaml"
    old = load_pack(existing) if command == "refresh" and existing.is_file() else None
    if old and {d.url: d.sha256 for d, _ in docs} == {s.url: s.sha256 for s in old.sources}:
        return None
    pack = await build_from_docs(spec, docs, runner=runner, system=system, chunk=chunk)
    return pack, changed_control_ids(old, pack) if old else None


async def run(
    command: Literal["build", "refresh"],
    pack_ids: Sequence[str],
    *,
    settings: Settings,
    runner: AgentRunner,
    client: httpx.AsyncClient,
    store: BaseStore,
    out_dir: Path = HERE,
    raw_dir: Path = HERE / "raw",
    now: datetime | None = None,
) -> Summary:
    """Build or refresh the selected packs. A pack that fails is reported and does not stop the
    others. A refresh logs each pack's changed control ids to the store before writing the pack,
    so a failed log leaves the old pack on disk and the next refresh retries it."""
    catalog = load_catalog(out_dir / "sources.yaml")
    system = PromptRegistry().get(PROMPT_NAME).text
    built: list[str] = []
    summary_only: list[str] = []
    unchanged: list[str] = []
    changed: dict[str, list[str]] = {}
    failed: dict[str, str] = {}
    for spec in catalog.select(pack_ids):
        try:
            result = await _build_or_refresh(
                spec, command, client=client, runner=runner, system=system,
                chunk=catalog.defaults.extract_chunk_chars, out_dir=out_dir,
                raw_dir=raw_dir, now=now or datetime.now(UTC),
            )  # fmt: skip
            if result is None:
                unchanged.append(spec.id)
                continue
            pack, changed_ids = result
            if changed_ids:
                await record_standards_changes(store, settings.org_id, spec.id, changed_ids)
            write_pack(pack, out_dir)
            built.append(spec.id)
            if spec.access == "summary_only":
                summary_only.append(spec.id)
            if changed_ids is not None:
                changed[spec.id] = changed_ids
        except Exception as e:
            failed[spec.id] = f"{type(e).__name__}: {e}"
    return Summary(
        built=built, summary_only=summary_only, unchanged=unchanged, changed=changed, failed=failed
    )


async def _main(command: Literal["build", "refresh"], pack_ids: Sequence[str]) -> int:
    settings = load_settings()
    if command == "refresh" and settings.secrets.postgres_uri is None:
        print("refresh needs CSA_POSTGRES_URI: without it the changed controls are not recorded")
        return 2
    async with httpx.AsyncClient(
        timeout=settings.resilience.tool_timeout_s * 4, headers={"User-Agent": USER_AGENT}
    ) as client:
        result = await run(
            command, pack_ids, settings=settings,
            runner=LangChainAgentRunner(settings, lambda _role: []),
            client=client, store=make_store(settings),
        )  # fmt: skip
    print("\n".join(result.lines()))
    return 1 if result.failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("command", choices=["build", "refresh"])
    parser.add_argument("--pack", action="append", default=[], help="pack id (repeatable)")
    args = parser.parse_args(argv)
    if os.environ.get("CSA_LIVE") != "1":
        print("This downloads the official sources and calls a model: set CSA_LIVE=1.")
        return 2
    return asyncio.run(_main(args.command, args.pack))


if __name__ == "__main__":
    sys.exit(main())
