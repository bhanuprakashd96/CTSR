from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit

from sitemapper.models import Guide, GuideHit, GuideState, Node, NodeHit
from sitemapper.urls import canonical_key

NODE_BM25_WEIGHTS = (5.0, 3.0, 2.0)
_TERM_RE = re.compile(r"[a-z0-9]+")
# Question filler. As prefix terms these ("a"*, "to"*) would match nearly every title and guide.
_STOPWORDS = frozenset(
    "a about after again all also am an and any are as at be because been before being both but"
    " by can could did do does doing done for from get gets had has have having how i if in into"
    " is it its just me more most my need of off on once only or other our out over own should so"
    " some such than that the their them then there these they this those through to too up use"
    " using very was we were what when where which while who why will with would you your".split()
)

SCHEMA_VERSION = 2
_TABLES = ("sites", "guides", "guides_fts", "nodes", "nodes_fts", "robots", "aliases", "links")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sites(
  site TEXT PRIMARY KEY, directory_url TEXT, directory_hash TEXT, directory_at TEXT);
CREATE TABLE IF NOT EXISTS guides(
  id INTEGER PRIMARY KEY, site TEXT NOT NULL, root TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
  tokens TEXT NOT NULL, seeded INTEGER NOT NULL DEFAULT 0, areas TEXT NOT NULL DEFAULT '[]',
  index_lastmod TEXT, sitemaps TEXT NOT NULL DEFAULT '[]', toc_url TEXT, toc_kind TEXT,
  toc_hash TEXT, toc_etag TEXT, toc_last_modified TEXT, toc_changed_at TEXT,
  toc_checked_at TEXT, l2_at TEXT, last_used_at TEXT, complete INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS guides_site ON guides(site);
CREATE VIRTUAL TABLE IF NOT EXISTS guides_fts USING fts5(
  name, tokens, prefix='2 3', tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS nodes(
  rowid INTEGER PRIMARY KEY, guide_id INTEGER NOT NULL, key TEXT NOT NULL, url TEXT,
  title TEXT NOT NULL, breadcrumbs TEXT NOT NULL DEFAULT '[]', parent_key TEXT,
  depth INTEGER NOT NULL DEFAULT 0, ord INTEGER NOT NULL DEFAULT 0, lastmod TEXT,
  source TEXT NOT NULL, etag TEXT, last_modified TEXT, UNIQUE(guide_id, key));
CREATE INDEX IF NOT EXISTS nodes_children ON nodes(guide_id, parent_key, ord);
CREATE INDEX IF NOT EXISTS nodes_key ON nodes(key);
CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
  title, breadcrumbs, url_tokens, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS robots(host TEXT PRIMARY KEY, text TEXT NOT NULL, fetched_at TEXT);
CREATE TABLE IF NOT EXISTS aliases(alias TEXT PRIMARY KEY, key TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS links(src TEXT NOT NULL, dst TEXT NOT NULL, PRIMARY KEY(src, dst));
"""

_NODE_HIT_COLUMNS = (
    "n.title, n.breadcrumbs, n.url, n.lastmod, n.key,"
    " EXISTS(SELECT 1 FROM nodes c WHERE c.guide_id = n.guide_id AND c.parent_key = n.key)"
)
_GUIDE_COLUMNS = "site, root, name, tokens, seeded, areas, index_lastmod, sitemaps"


def _ts(value: datetime) -> str:
    stamp = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    return stamp.isoformat(timespec="microseconds")


def _dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _terms(query: str) -> str:
    seen = dict.fromkeys(t for t in _TERM_RE.findall(query.lower()) if t not in _STOPWORDS)
    return " OR ".join(f'"{term}"*' for term in seen)


def _guide_from(row: Sequence[Any]) -> Guide:
    return Guide(
        site=row[0],
        root=row[1],
        name=row[2],
        tokens=row[3],
        seeded=bool(row[4]),
        areas=tuple(json.loads(row[5])),
        index_lastmod=row[6],
        sitemaps=tuple(json.loads(row[7])),
    )


def _hit_from(row: Sequence[Any]) -> NodeHit:
    return NodeHit(
        title=row[0],
        breadcrumbs=tuple(json.loads(row[1])),
        url=row[2],
        lastmod=_dt(row[3]),
        key=row[4],
        has_children=bool(row[5]),
    )


class MapStore:
    """One SQLite file holding every site's directory, guide trees and FTS indexes."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()
        # auto_vacuum only takes effect before the first table exists
        self._db.execute("PRAGMA auto_vacuum=INCREMENTAL")
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA journal_size_limit=8388608")
        self._db.execute("PRAGMA wal_autocheckpoint=1000")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._rebuild_if_outdated()
        self._db.executescript(_SCHEMA)

    def _rebuild_if_outdated(self) -> None:
        """The file is a disposable cache, so an older schema is dropped and refetched on use."""
        if self._db.execute("PRAGMA user_version").fetchone()[0] >= SCHEMA_VERSION:
            return
        for table in _TABLES:
            self._db.execute(f"DROP TABLE IF EXISTS {table}")  # noqa: S608
        self._db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _query(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    def _guide_id(self, db: sqlite3.Connection, root: str) -> int:
        row = db.execute("SELECT id FROM guides WHERE root = ?", (root,)).fetchone()
        if row is None:
            raise KeyError(f"unknown guide {root}")
        return cast(int, row[0])

    # ---- directory and guides

    def replace_directory(
        self,
        site: str,
        guides: Iterable[Guide],
        directory_url: str,
        directory_hash: str,
        now: datetime,
    ) -> None:
        with self._tx() as db:
            db.execute(
                "INSERT OR REPLACE INTO sites VALUES(?,?,?,?)",
                (site, directory_url, directory_hash, _ts(now)),
            )
            for guide in guides:
                self._upsert_guide(db, guide)

    def upsert_guides(self, guides: Iterable[Guide]) -> None:
        """Write guides without marking the site's directory as read."""
        with self._tx() as db:
            for guide in guides:
                self._upsert_guide(db, guide)

    def directory_at(self, site: str) -> datetime | None:
        rows = self._query("SELECT directory_at FROM sites WHERE site = ?", (site,))
        return _dt(rows[0][0]) if rows else None

    def loaded_roots(self, site: str) -> list[str]:
        rows = self._query(
            "SELECT root FROM guides WHERE site = ? AND complete = 1 ORDER BY id", (site,)
        )
        return [r[0] for r in rows]

    def _upsert_guide(self, db: sqlite3.Connection, guide: Guide) -> None:
        row = db.execute(
            "SELECT id, seeded, index_lastmod FROM guides WHERE root = ?", (guide.root,)
        ).fetchone()
        if row is None:
            cur = db.execute(
                "INSERT INTO guides(site, root, name, tokens, seeded, areas, index_lastmod,"
                " sitemaps) VALUES(?,?,?,?,?,?,?,?)",
                (
                    guide.site, guide.root, guide.name, guide.tokens, int(guide.seeded),
                    json.dumps(guide.areas), guide.index_lastmod, json.dumps(guide.sitemaps),
                ),
            )  # fmt: skip
            self._index_guide(db, cast(int, cur.lastrowid), guide.name, guide.tokens)
            return
        guide_id, stored_seeded, stored_lastmod = row
        if stored_seeded and not guide.seeded:
            name, tokens, seeded, areas = db.execute(
                "SELECT name, tokens, seeded, areas FROM guides WHERE id = ?", (guide_id,)
            ).fetchone()
        else:
            name, tokens, seeded, areas = (
                guide.name, guide.tokens, int(guide.seeded), json.dumps(guide.areas),
            )  # fmt: skip
        lastmod = guide.index_lastmod if guide.index_lastmod is not None else stored_lastmod
        stale = stored_lastmod is not None and lastmod != stored_lastmod
        db.execute(
            "UPDATE guides SET site=?, name=?, tokens=?, seeded=?, areas=?, index_lastmod=?,"
            " sitemaps=?, complete = CASE WHEN ? THEN 0 ELSE complete END WHERE id=?",
            (guide.site, name, tokens, seeded, areas, lastmod, json.dumps(guide.sitemaps),
             int(stale), guide_id),
        )  # fmt: skip
        self._index_guide(db, guide_id, name, tokens)

    @staticmethod
    def _index_guide(db: sqlite3.Connection, guide_id: int, name: str, tokens: str) -> None:
        db.execute("DELETE FROM guides_fts WHERE rowid = ?", (guide_id,))
        db.execute(
            "INSERT INTO guides_fts(rowid, name, tokens) VALUES(?,?,?)", (guide_id, name, tokens)
        )

    def guide_by_root(self, root: str) -> Guide | None:
        rows = self._query(f"SELECT {_GUIDE_COLUMNS} FROM guides WHERE root = ?", (root,))
        return _guide_from(rows[0]) if rows else None

    def iter_guides(self, site: str | None = None) -> Iterator[Guide]:
        sql = f"SELECT {_GUIDE_COLUMNS} FROM guides"
        rows = (
            self._query(sql + " WHERE site = ? ORDER BY id", (site,))
            if site is not None
            else self._query(sql + " ORDER BY id")
        )
        return (_guide_from(row) for row in rows)

    def guide_state(self, root: str) -> GuideState | None:
        rows = self._query(
            "SELECT toc_url, toc_kind, toc_hash, toc_etag, toc_last_modified, toc_changed_at,"
            " toc_checked_at, l2_at, index_lastmod, complete,"
            " (SELECT COUNT(*) FROM nodes WHERE guide_id = guides.id) FROM guides WHERE root = ?",
            (root,),
        )
        if not rows:
            return None
        r = rows[0]
        return GuideState(
            toc_url=r[0],
            toc_kind=r[1],
            toc_hash=r[2],
            toc_etag=r[3],
            toc_last_modified=r[4],
            toc_changed_at=_dt(r[5]),
            toc_checked_at=_dt(r[6]),
            l2_at=_dt(r[7]),
            index_lastmod=r[8],
            complete=bool(r[9]),
            node_count=r[10],
        )

    def set_toc_kind(self, root: str, kind: Literal["json", "devsite", "sitemap", "none"]) -> None:
        with self._tx() as db:
            db.execute("UPDATE guides SET toc_kind = ? WHERE root = ?", (kind, root))

    def set_checked(
        self, root: str, now: datetime, *, etag: str | None, last_modified: str | None
    ) -> None:
        with self._tx() as db:
            db.execute(
                "UPDATE guides SET toc_checked_at=?, toc_etag=?, toc_last_modified=? WHERE root=?",
                (_ts(now), etag, last_modified, root),
            )

    def touch(self, root: str, now: datetime) -> None:
        with self._tx() as db:
            db.execute("UPDATE guides SET last_used_at = ? WHERE root = ?", (_ts(now), root))

    # ---- node writes

    @staticmethod
    def _delete_nodes(db: sqlite3.Connection, where: str, params: Sequence[Any]) -> None:
        db.execute(
            f"DELETE FROM nodes_fts WHERE rowid IN (SELECT rowid FROM nodes WHERE {where})", params
        )  # noqa: E501, S608
        db.execute(f"DELETE FROM nodes WHERE {where}", params)  # noqa: S608

    @staticmethod
    def _put_node(
        db: sqlite3.Connection,
        guide_id: int,
        node: Node,
        *,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> None:
        """Insert `node`, replacing any row with the same key but keeping its lastmod/validators."""
        old = db.execute(
            "SELECT rowid, lastmod, etag, last_modified FROM nodes WHERE guide_id=? AND key=?",
            (guide_id, node.key),
        ).fetchone()
        lastmod = node.lastmod
        if old is not None:
            db.execute("DELETE FROM nodes_fts WHERE rowid = ?", (old[0],))
            db.execute("DELETE FROM nodes WHERE rowid = ?", (old[0],))
            lastmod = lastmod or _dt(old[1])
            etag = etag or old[2]
            last_modified = last_modified or old[3]
        cur = db.execute(
            "INSERT INTO nodes(guide_id, key, url, title, breadcrumbs, parent_key, depth, ord,"
            " lastmod, source, etag, last_modified) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                guide_id, node.key, node.url, node.title, json.dumps(node.breadcrumbs),
                node.parent_key, node.depth, node.ord, _ts(lastmod) if lastmod else None,
                node.source, etag, last_modified,
            ),
        )  # fmt: skip
        if node.url is not None:
            db.execute(
                "INSERT INTO nodes_fts(rowid, title, breadcrumbs, url_tokens) VALUES(?,?,?,?)",
                (cur.lastrowid, node.title, " ".join(node.breadcrumbs), urlsplit(node.url).path),
            )

    def replace_guide_tree(
        self,
        root: str,
        nodes: Sequence[Node],
        *,
        toc_hash: str,
        toc_url: str | None,
        etag: str | None,
        last_modified: str | None,
        now: datetime,
    ) -> bool:
        with self._tx() as db:
            guide_id = self._guide_id(db, root)
            stored_hash, complete = db.execute(
                "SELECT toc_hash, complete FROM guides WHERE id = ?", (guide_id,)
            ).fetchone()
            if stored_hash == toc_hash and complete:
                db.execute(
                    "UPDATE guides SET toc_checked_at=?, toc_etag=?, toc_last_modified=?,"
                    " toc_url=? WHERE id=?",
                    (_ts(now), etag, last_modified, toc_url, guide_id),
                )
                return False
            changed = stored_hash is not None and stored_hash != toc_hash
            self._delete_nodes(db, "guide_id = ? AND source = 'toc'", (guide_id,))
            for node in nodes:
                self._put_node(db, guide_id, node)
            db.execute(
                "UPDATE guides SET complete=1, toc_hash=?, toc_url=?, toc_etag=?,"
                " toc_last_modified=?, toc_checked_at=?,"
                " toc_changed_at = CASE WHEN ? THEN ? ELSE toc_changed_at END,"
                " l2_at = CASE WHEN ? THEN NULL ELSE l2_at END WHERE id=?",
                (toc_hash, toc_url, etag, last_modified, _ts(now), int(changed), _ts(now),
                 int(changed), guide_id),
            )  # fmt: skip
            return True

    def merge_l2(self, root: str, nodes: Sequence[Node], now: datetime) -> int:
        with self._tx() as db:
            guide_id = self._guide_id(db, root)
            existing = {
                key for (key,) in db.execute("SELECT key FROM nodes WHERE guide_id=?", (guide_id,))
            }
            inserted = 0
            listed: set[str] = set()
            for node in nodes:
                listed.add(node.key)
                if node.key in existing:
                    if node.lastmod is not None:
                        db.execute(
                            "UPDATE nodes SET lastmod=? WHERE guide_id=? AND key=?",
                            (_ts(node.lastmod), guide_id, node.key),
                        )
                    continue
                self._put_node(db, guide_id, node)
                existing.add(node.key)
                inserted += 1
            retired = [
                key
                for (key,) in db.execute(
                    "SELECT key FROM nodes WHERE guide_id=? AND source='sitemap'", (guide_id,)
                )
                if key not in listed
            ]
            for key in retired:
                self._delete_nodes(db, "guide_id = ? AND key = ?", (guide_id, key))
            db.execute("UPDATE guides SET l2_at=? WHERE id=?", (_ts(now), guide_id))
            return inserted

    def upsert_crawl_node(
        self, root: str, node: Node, *, etag: str | None, last_modified: str | None
    ) -> None:
        with self._tx() as db:
            guide_id = self._guide_id(db, root)
            old = db.execute(
                "SELECT source FROM nodes WHERE guide_id=? AND key=?", (guide_id, node.key)
            ).fetchone()
            if old is not None and old[0] == "toc":
                db.execute(
                    "UPDATE nodes SET etag=?, last_modified=? WHERE guide_id=? AND key=?",
                    (etag, last_modified, guide_id, node.key),
                )
                return
            self._put_node(db, guide_id, node, etag=etag, last_modified=last_modified)

    def node_validators(self, key: str) -> tuple[str | None, str | None]:
        rows = self._query("SELECT etag, last_modified FROM nodes WHERE key = ? LIMIT 1", (key,))
        return (rows[0][0], rows[0][1]) if rows else (None, None)

    def put_alias(self, alias: str, key: str) -> None:
        with self._tx() as db:
            db.execute("INSERT OR REPLACE INTO aliases VALUES(?,?)", (alias, key))

    def put_links(self, src: str, dsts: Sequence[str]) -> None:
        with self._tx() as db:
            db.execute("DELETE FROM links WHERE src = ?", (src,))
            db.executemany("INSERT OR IGNORE INTO links VALUES(?,?)", [(src, d) for d in dsts])

    def links_of(self, src: str) -> list[str]:
        return [
            r[0] for r in self._query("SELECT dst FROM links WHERE src=? ORDER BY rowid", (src,))
        ]

    # ---- robots

    def robots_get(self, host: str) -> tuple[str, datetime] | None:
        rows = self._query("SELECT text, fetched_at FROM robots WHERE host = ?", (host,))
        if not rows or rows[0][1] is None:
            return None
        return rows[0][0], cast(datetime, _dt(rows[0][1]))

    def robots_put(self, host: str, text: str, fetched_at: datetime) -> None:
        with self._tx() as db:
            db.execute("INSERT OR REPLACE INTO robots VALUES(?,?,?)", (host, text, _ts(fetched_at)))

    # ---- reads

    def route(self, query: str, *, site: str, limit: int = 3) -> list[GuideHit]:
        match = _terms(query)
        if not match:
            return []
        rows = self._query(
            # seeded guides are the ones chosen for the caller's areas, so any match among them
            # beats an unseeded guide that happens to share a prefix (startupadvisor, "start"*)
            "SELECT g.root, g.name, bm25(guides_fts) FROM guides_fts"
            " JOIN guides g ON g.id = guides_fts.rowid"
            " WHERE guides_fts MATCH ? AND g.site = ? AND COALESCE(g.toc_kind, '') != 'none'"
            " ORDER BY g.seeded DESC, bm25(guides_fts) LIMIT ?",
            (match, site, limit),
        )
        return [GuideHit(root=r[0], name=r[1], score=-r[2]) for r in rows]

    def search(self, query: str, *, guide_root: str, limit: int = 15) -> list[NodeHit]:
        match = _terms(query)
        if not match:
            return []
        rows = self._query(
            f"SELECT {_NODE_HIT_COLUMNS} FROM nodes_fts JOIN nodes n ON n.rowid = nodes_fts.rowid"
            " JOIN guides g ON g.id = n.guide_id"
            " WHERE nodes_fts MATCH ? AND g.root = ? AND n.url IS NOT NULL"
            " ORDER BY bm25(nodes_fts, ?, ?, ?) LIMIT ?",
            (match, guide_root, *NODE_BM25_WEIGHTS, limit),
        )
        return [_hit_from(r) for r in rows]

    def search_site(self, query: str, *, site: str, limit: int = 15) -> list[tuple[str, NodeHit]]:
        match = _terms(query)
        if not match:
            return []
        rows = self._query(
            f"SELECT g.root, {_NODE_HIT_COLUMNS} FROM nodes_fts"
            " JOIN nodes n ON n.rowid = nodes_fts.rowid JOIN guides g ON g.id = n.guide_id"
            " WHERE nodes_fts MATCH ? AND g.site = ? AND g.complete = 1 AND n.url IS NOT NULL"
            " ORDER BY bm25(nodes_fts, ?, ?, ?), g.seeded DESC LIMIT ?",
            (match, site, *NODE_BM25_WEIGHTS, limit),
        )
        return [(r[0], _hit_from(r[1:])) for r in rows]

    def children_of(
        self, guide_root: str, parent_key: str | None, *, limit: int = 15, offset: int = 0
    ) -> tuple[list[NodeHit], int]:
        where = "g.root = ? AND " + (
            "n.parent_key IS NULL" if parent_key is None else "n.parent_key = ?"
        )
        params: list[Any] = [guide_root] + ([] if parent_key is None else [parent_key])
        base = f"FROM nodes n JOIN guides g ON g.id = n.guide_id WHERE {where}"
        total = self._query(f"SELECT COUNT(*) {base}", params)[0][0]  # noqa: S608
        rows = self._query(
            f"SELECT {_NODE_HIT_COLUMNS} {base} ORDER BY n.ord, n.rowid LIMIT ? OFFSET ?",  # noqa: S608
            [*params, limit, offset],
        )
        return [_hit_from(r) for r in rows], total

    def find(self, key: str) -> tuple[str, NodeHit] | None:
        """Look `key` up by node key, then by alias, then by its canonical form."""
        for candidate in dict.fromkeys((key, canonical_key(key))):
            for probe in (candidate, self._alias(candidate)):
                if probe is None:
                    continue
                rows = self._query(
                    f"SELECT g.root, {_NODE_HIT_COLUMNS} FROM nodes n"  # noqa: S608
                    " JOIN guides g ON g.id = n.guide_id WHERE n.key = ? LIMIT 1",
                    (probe,),
                )
                if rows:
                    return rows[0][0], _hit_from(rows[0][1:])
        return None

    def _alias(self, alias: str) -> str | None:
        rows = self._query("SELECT key FROM aliases WHERE alias = ?", (alias,))
        return rows[0][0] if rows else None

    def guide_for(self, url: str) -> Guide | None:
        key = canonical_key(url)
        rows = self._query(
            f"SELECT {_GUIDE_COLUMNS} FROM guides"  # noqa: S608
            " WHERE ? = RTRIM(root, '/') OR SUBSTR(?, 1, LENGTH(root)) = root"
            " ORDER BY LENGTH(root) DESC LIMIT 1",
            (key, key),
        )
        return _guide_from(rows[0]) if rows else None

    def iter_nodes(self, root: str) -> Iterator[Node]:
        rows = self._query(
            "SELECT n.url, n.key, n.title, n.breadcrumbs, n.parent_key, n.depth, n.ord,"
            " n.lastmod, n.source FROM nodes n JOIN guides g ON g.id = n.guide_id"
            " WHERE g.root = ? ORDER BY n.ord, n.rowid",
            (root,),
        )
        return (
            Node(
                url=r[0], key=r[1], title=r[2], breadcrumbs=tuple(json.loads(r[3])),
                parent_key=r[4], depth=r[5], ord=r[6], lastmod=_dt(r[7]), source=r[8],
            )
            for r in rows
        )  # fmt: skip

    # ---- housekeeping

    def _size_bytes(self) -> int:
        pages = self._db.execute("PRAGMA page_count").fetchone()[0]
        free = self._db.execute("PRAGMA freelist_count").fetchone()[0]
        size = self._db.execute("PRAGMA page_size").fetchone()[0]
        return cast(int, (pages - free) * size)

    def evict(self, max_bytes: int, *, keep: Sequence[str] = ()) -> list[str]:
        """Drop least recently used guide trees until the main file fits `max_bytes`."""
        evicted: list[str] = []
        with self._lock:
            while self._size_bytes() > max_bytes:
                victim = self._lru_victim(keep)
                if victim is None:
                    break
                guide_id, root = victim
                self._db.execute("BEGIN IMMEDIATE")
                self._delete_nodes(self._db, "guide_id = ?", (guide_id,))
                self._db.execute(
                    "UPDATE guides SET toc_etag=NULL, toc_last_modified=NULL, toc_checked_at=NULL,"
                    " l2_at=NULL, complete=0 WHERE id=?",
                    (guide_id,),
                )
                self._db.execute("COMMIT")
                evicted.append(root)
                self._db.execute("INSERT INTO nodes_fts(nodes_fts) VALUES('optimize')")
                self._db.execute("PRAGMA incremental_vacuum")
            if evicted:
                self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return evicted

    def _lru_victim(self, keep: Sequence[str]) -> tuple[int, str] | None:
        marks = ",".join("?" * len(keep))
        rows = self._db.execute(
            "SELECT id, root FROM guides WHERE EXISTS(SELECT 1 FROM nodes WHERE guide_id=guides.id)"
            + (f" AND root NOT IN ({marks})" if keep else "")  # noqa: S608
            + " ORDER BY COALESCE(last_used_at, ''), id LIMIT 1",
            tuple(keep),
        ).fetchall()
        return (rows[0][0], rows[0][1]) if rows else None

    def _count(self, source: str) -> int:
        return cast(int, self._db.execute(f"SELECT COUNT(*) FROM {source}").fetchone()[0])  # noqa: S608

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "guides": self._count("guides"),
                "loaded_guides": self._count("guides WHERE complete = 1"),
                "nodes": self._count("nodes"),
                "size_bytes": self._size_bytes(),
            }
