"""Persistence for the CLI and tests (the platform supplies its own under `langgraph dev`), and
the store namespace builders every other module uses."""

from __future__ import annotations

from typing import Any

import psycopg
from langchain.embeddings import init_embeddings
from langchain_core.embeddings import Embeddings
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres import PostgresStore
from psycopg.rows import dict_row

from csa.config import Settings


class NS:
    """Namespace builders. Every namespace starts with `org_id`; only `cache` is global because
    it holds public grounding results."""

    @staticmethod
    def profile(org: str) -> tuple[str, ...]:
        return (org, "profile")

    @staticmethod
    def org_docs(org: str) -> tuple[str, ...]:
        return (org, "docs", "org")

    @staticmethod
    def project_docs(org: str, project: str) -> tuple[str, ...]:
        return (org, "docs", "project", project)

    @staticmethod
    def versions(org: str, project: str) -> tuple[str, ...]:
        return (org, "versions", project)

    @staticmethod
    def design_summaries(org: str) -> tuple[str, ...]:
        return (org, "design_summaries")

    @staticmethod
    def requirements(org: str) -> tuple[str, ...]:
        return (org, "requirements")

    @staticmethod
    def programs(org: str) -> tuple[str, ...]:
        return (org, "programs")

    @staticmethod
    def audit(org: str, thread: str) -> tuple[str, ...]:
        return (org, "audit", thread)

    @staticmethod
    def budget(org: str, thread: str, run_seq: int | str) -> tuple[str, ...]:
        return (org, "budget", thread, str(run_seq))

    @staticmethod
    def evidence(org: str, project: str) -> tuple[str, ...]:
        return (org, "evidence", project)

    @staticmethod
    def version_idem(org: str, project: str) -> tuple[str, ...]:
        return (org, "version_idem", project)

    @staticmethod
    def req_idem(org: str) -> tuple[str, ...]:
        return (org, "req_idem")

    @staticmethod
    def standards_changes(org: str) -> tuple[str, ...]:
        return (org, "standards_changes")

    @staticmethod
    def enterprise_packs(org: str) -> tuple[str, ...]:
        return (org, "standards", "enterprise")

    @staticmethod
    def standards_index(org: str) -> tuple[str, ...]:
        return (org, "standards", "index")

    @staticmethod
    def cache() -> tuple[str, ...]:
        return ("cache",)


def _connect(uri: str) -> psycopg.Connection[Any]:
    return psycopg.connect(uri, autocommit=True, prepare_threshold=0, row_factory=dict_row)


def make_store(settings: Settings, *, embed: Embeddings | None = None) -> BaseStore:
    """Store: Postgres when `CSA_POSTGRES_URI` is set, else in-memory. Search is semantic when an
    embedding model is configured (or `embed` is given, for tests), else filter-only."""
    model = settings.models.embedding_model
    index: Any = None
    if embed is None and model:
        embed = init_embeddings(model)
    if embed is not None:
        index = {"dims": settings.models.embedding_dims, "embed": embed}
    uri = settings.secrets.postgres_uri
    if uri is None:
        return InMemoryStore(index=index)
    store = PostgresStore(_connect(uri.get_secret_value()), index=index)
    store.setup()
    return store


async def make_checkpointer(settings: Settings) -> BaseCheckpointSaver[Any]:
    """Async Postgres checkpointer when `CSA_POSTGRES_URI` is set, else in-memory. Async because
    every graph node is a coroutine and must run via `ainvoke`/`astream`, which only
    `AsyncPostgresSaver` implements."""
    uri = settings.secrets.postgres_uri
    if uri is None:
        return InMemorySaver()
    conn = await psycopg.AsyncConnection.connect(
        uri.get_secret_value(), autocommit=True, prepare_threshold=0, row_factory=dict_row
    )
    saver = AsyncPostgresSaver(conn)
    await saver.setup()
    return saver
