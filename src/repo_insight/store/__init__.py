# store/__init__.py
"""SQLite-backed graph store.

One file per repository at <repo>/.repo-insight/graph.db. SQLite is the system
of record for nodes, edges, summaries and embedding blobs; traversal and vector
search read from it once and work in memory (see graph/ and search/).

Nothing here knows about parsing or LLMs — it stores and returns model objects.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import numpy as np

from ..model import Edge, Node

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "3"
STORE_DIRNAME = ".repo-insight"
DB_FILENAME = "graph.db"

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")

_NODE_JSON_FIELDS = ("params", "decorators", "raises", "bases")
_NODE_BOOL_FIELDS = ("is_method", "is_async", "is_exported", "is_test")


class StoreError(RuntimeError):
    """Raised when a store cannot be opened or is incompatible."""


def store_path(repo_root: str | Path) -> Path:
    """Return the database path for *repo_root* (the file need not exist yet)."""
    return Path(repo_root).resolve() / STORE_DIRNAME / DB_FILENAME


class GraphStore:
    """Read/write access to one repository's code graph."""

    def __init__(self, db_path: str | Path, repo_root: Optional[str | Path] = None):
        self.db_path = Path(db_path)
        self.repo_root = Path(repo_root).resolve() if repo_root else self.db_path.parent.parent
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA_PATH.read_text())
        self._check_version()

    # -- lifecycle ----------------------------------------------------------

    @classmethod
    def open(cls, repo_root: str | Path) -> "GraphStore":
        """Open (creating if needed) the store belonging to *repo_root*."""
        return cls(store_path(repo_root), repo_root=repo_root)

    @classmethod
    def open_existing(cls, repo_root: str | Path) -> "GraphStore":
        """Open an already-indexed repository, or fail with a clear message."""
        path = store_path(repo_root)
        if not path.exists():
            raise StoreError(
                f"no index found at {path}\nRun: repo-insight index {repo_root}"
            )
        return cls(path, repo_root=repo_root)

    def _check_version(self) -> None:
        current = self.get_meta("schema_version")
        if current is None:
            self.set_meta("schema_version", SCHEMA_VERSION)
            self.set_meta("repo_root", str(self.repo_root))
        elif current != SCHEMA_VERSION:
            raise StoreError(
                f"index at {self.db_path} uses schema v{current}, this build expects "
                f"v{SCHEMA_VERSION}.\nRun: repo-insight index {self.repo_root} --rebuild"
            )

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()

    def __enter__(self) -> "GraphStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- meta ---------------------------------------------------------------

    def get_meta(self, key: str) -> Optional[str]:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )

    # -- files --------------------------------------------------------------

    def file_hashes(self) -> dict[str, str]:
        """{file_path: content_hash} for every indexed file."""
        return {r["path"]: r["content_hash"]
                for r in self.conn.execute("SELECT path, content_hash FROM files")}

    def record_file(self, path: str, language: str, module_fqn: str, content_hash: str,
                    loc: int = 0, parse_error: Optional[str] = None) -> None:
        self.conn.execute(
            "INSERT INTO files(path, language, module_fqn, content_hash, loc, indexed_at, parse_error) "
            "VALUES(?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(path) DO UPDATE SET language=excluded.language, "
            "module_fqn=excluded.module_fqn, content_hash=excluded.content_hash, "
            "loc=excluded.loc, indexed_at=excluded.indexed_at, parse_error=excluded.parse_error",
            (path, language, module_fqn, content_hash, loc, time.time(), parse_error),
        )

    def forget_files(self, paths: Iterable[str]) -> int:
        """Remove files and everything derived from them. Returns nodes dropped."""
        paths = list(paths)
        if not paths:
            return 0
        marks = ",".join("?" * len(paths))
        node_ids = [r["id"] for r in self.conn.execute(
            f"SELECT id FROM nodes WHERE file_path IN ({marks})", paths)]
        if node_ids:
            self._delete_nodes(node_ids)
        self.conn.execute(f"DELETE FROM edges WHERE file_path IN ({marks})", paths)
        self.conn.execute(f"DELETE FROM files WHERE path IN ({marks})", paths)
        return len(node_ids)

    def _delete_nodes(self, node_ids: list[str]) -> None:
        for chunk in _chunks(node_ids, 400):
            marks = ",".join("?" * len(chunk))
            self.conn.execute(f"DELETE FROM nodes WHERE id IN ({marks})", chunk)
            self.conn.execute(f"DELETE FROM nodes_fts WHERE node_id IN ({marks})", chunk)
            self.conn.execute(f"DELETE FROM embeddings WHERE node_id IN ({marks})", chunk)
            self.conn.execute(f"DELETE FROM edges WHERE src IN ({marks})", chunk)

    # -- nodes --------------------------------------------------------------

    def upsert_nodes(self, nodes: Iterable[Node]) -> int:
        """Insert or update nodes, preserving any summary already earned.

        A summary survives re-indexing unless the body hash moved, which is what
        makes an LLM pass a one-time cost per function version.
        """
        rows, fts_rows, count = [], [], 0
        for node in nodes:
            count += 1
            rows.append((
                node.id, node.kind, node.name, node.qualname, node.module, node.parent,
                node.file_path, node.language, node.start_line, node.end_line,
                json.dumps(node.params), json.dumps(node.param_types), node.return_type,
                node.docstring, json.dumps(node.decorators), json.dumps(node.raises),
                json.dumps(node.bases), int(node.is_method), int(node.is_async),
                int(node.is_exported), int(node.is_test), node.body_hash, node.fingerprint,
                node.summary, node.summary_source, node.summary_model, node.summary_body_hash,
                node.fan_in, node.fan_out,
            ))
            fts_rows.append((node.id, node.name, node.qualname or "",
                             node.docstring or "", node.summary or ""))

        self.conn.executemany(
            """INSERT INTO nodes(
                   id, kind, name, qualname, module, parent, file_path, language,
                   start_line, end_line, params, param_types, return_type, docstring,
                   decorators, raises, bases, is_method, is_async, is_exported, is_test,
                   body_hash, fingerprint, summary, summary_source, summary_model,
                   summary_body_hash, fan_in, fan_out)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET
                   kind=excluded.kind, name=excluded.name, qualname=excluded.qualname,
                   module=excluded.module, parent=excluded.parent,
                   file_path=excluded.file_path, language=excluded.language,
                   start_line=excluded.start_line, end_line=excluded.end_line,
                   params=excluded.params, param_types=excluded.param_types,
                   return_type=excluded.return_type, docstring=excluded.docstring,
                   decorators=excluded.decorators, raises=excluded.raises,
                   bases=excluded.bases, is_method=excluded.is_method,
                   is_async=excluded.is_async, is_exported=excluded.is_exported,
                   is_test=excluded.is_test, body_hash=excluded.body_hash,
                   fingerprint=excluded.fingerprint,
                   summary=CASE WHEN nodes.summary_body_hash IS NOT NULL
                                 AND nodes.summary_body_hash = excluded.body_hash
                                THEN nodes.summary ELSE excluded.summary END,
                   summary_source=CASE WHEN nodes.summary_body_hash IS NOT NULL
                                        AND nodes.summary_body_hash = excluded.body_hash
                                       THEN nodes.summary_source ELSE excluded.summary_source END,
                   summary_model=CASE WHEN nodes.summary_body_hash IS NOT NULL
                                       AND nodes.summary_body_hash = excluded.body_hash
                                      THEN nodes.summary_model ELSE excluded.summary_model END,
                   summary_body_hash=CASE WHEN nodes.summary_body_hash IS NOT NULL
                                           AND nodes.summary_body_hash = excluded.body_hash
                                          THEN nodes.summary_body_hash ELSE NULL END,
                   fan_in=excluded.fan_in, fan_out=excluded.fan_out""",
            rows,
        )
        ids = [r[0] for r in rows]
        for chunk in _chunks(ids, 400):
            marks = ",".join("?" * len(chunk))
            self.conn.execute(f"DELETE FROM nodes_fts WHERE node_id IN ({marks})", chunk)
        self.conn.executemany(
            "INSERT INTO nodes_fts(node_id, name, qualname, docstring, summary) VALUES(?,?,?,?,?)",
            fts_rows,
        )
        return count

    def get_node(self, node_id: str) -> Optional[Node]:
        row = self.conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
        return _row_to_node(row) if row else None

    def get_nodes(self, node_ids: Iterable[str]) -> dict[str, Node]:
        result: dict[str, Node] = {}
        ids = list(node_ids)
        for chunk in _chunks(ids, 400):
            marks = ",".join("?" * len(chunk))
            for row in self.conn.execute(f"SELECT * FROM nodes WHERE id IN ({marks})", chunk):
                result[row["id"]] = _row_to_node(row)
        return result

    def iter_nodes(self, kind: Optional[str] = None,
                   file_path: Optional[str] = None) -> Iterator[Node]:
        sql, params = "SELECT * FROM nodes", []
        clauses = []
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if file_path:
            clauses.append("file_path = ?")
            params.append(file_path)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        for row in self.conn.execute(sql + " ORDER BY id", params):
            yield _row_to_node(row)

    def find_nodes_by_name(self, name: str, limit: int = 20) -> list[Node]:
        """Resolve a bare name or partial FQN to candidate nodes."""
        rows = self.conn.execute(
            "SELECT * FROM nodes WHERE name = ? OR id = ? OR id LIKE ? "
            "ORDER BY CASE WHEN id = ? THEN 0 WHEN name = ? THEN 1 ELSE 2 END, length(id) "
            "LIMIT ?",
            (name, name, f"%.{name}", name, name, limit),
        ).fetchall()
        return [_row_to_node(r) for r in rows]

    def set_summary(self, node_id: str, summary: str, source: str,
                    model: Optional[str] = None, body_hash: Optional[str] = None) -> None:
        if body_hash is None:
            row = self.conn.execute("SELECT body_hash FROM nodes WHERE id = ?",
                                    (node_id,)).fetchone()
            body_hash = row["body_hash"] if row else None
        self.conn.execute(
            "UPDATE nodes SET summary = ?, summary_source = ?, summary_model = ?, "
            "summary_body_hash = ? WHERE id = ?",
            (summary, source, model, body_hash, node_id),
        )
        self.conn.execute("UPDATE nodes_fts SET summary = ? WHERE node_id = ?", (summary, node_id))

    def nodes_needing_summary(self, kinds: tuple[str, ...] = ("function", "class"),
                              limit: Optional[int] = None,
                              include_documented: bool = False) -> list[Node]:
        """Nodes whose summary is missing or stale relative to their body hash.

        With *include_documented*, nodes whose only summary came from a docstring
        are queued too — worth doing when the prose has drifted from the code.
        """
        marks = ",".join("?" * len(kinds))
        stale = ("summary IS NULL OR summary = '' OR summary_body_hash IS NULL "
                 "OR summary_body_hash <> body_hash")
        if include_documented:
            stale += " OR summary_source = 'docstring'"
        sql = (f"SELECT * FROM nodes WHERE kind IN ({marks}) AND ({stale}) "
               "ORDER BY fan_in DESC, id")
        params: list[Any] = list(kinds)
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        return [_row_to_node(r) for r in self.conn.execute(sql, params)]

    # -- edges --------------------------------------------------------------

    def upsert_edges(self, edges: Iterable[Edge]) -> int:
        rows, count = [], 0
        for edge in edges:
            count += 1
            rows.append((edge.src, edge.dst, edge.kind, edge.file_path, edge.line,
                         edge.count, int(edge.resolved), int(edge.external), edge.detail,
                         edge.summary, edge.summary_source))
        self.conn.executemany(
            """INSERT INTO edges(src, dst, kind, file_path, line, count, resolved,
                                 external, detail, summary, summary_source)
               VALUES(?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(src, dst, kind) DO UPDATE SET
                   file_path=excluded.file_path, line=excluded.line,
                   count=excluded.count, resolved=excluded.resolved,
                   external=excluded.external, detail=excluded.detail,
                   summary=COALESCE(edges.summary, excluded.summary),
                   summary_source=COALESCE(edges.summary_source, excluded.summary_source)""",
            rows,
        )
        return count

    def edges_from(self, node_id: str, kinds: Optional[Iterable[str]] = None) -> list[Edge]:
        return self._edges("src", node_id, kinds)

    def edges_to(self, node_id: str, kinds: Optional[Iterable[str]] = None) -> list[Edge]:
        return self._edges("dst", node_id, kinds)

    def _edges(self, column: str, node_id: str, kinds: Optional[Iterable[str]]) -> list[Edge]:
        sql = f"SELECT * FROM edges WHERE {column} = ?"
        params: list[Any] = [node_id]
        if kinds:
            kinds = list(kinds)
            sql += f" AND kind IN ({','.join('?' * len(kinds))})"
            params.extend(kinds)
        return [_row_to_edge(r) for r in self.conn.execute(sql, params)]

    def all_edges(self, kinds: Optional[Iterable[str]] = None) -> list[Edge]:
        sql, params = "SELECT * FROM edges", []
        if kinds:
            kinds = list(kinds)
            sql += f" WHERE kind IN ({','.join('?' * len(kinds))})"
            params = list(kinds)
        return [_row_to_edge(r) for r in self.conn.execute(sql, params)]

    def set_edge_summary(self, src: str, dst: str, kind: str,
                         summary: str, source: str = "llm") -> None:
        self.conn.execute(
            "UPDATE edges SET summary = ?, summary_source = ? WHERE src = ? AND dst = ? AND kind = ?",
            (summary, source, src, dst, kind),
        )

    def recompute_degrees(self) -> None:
        """Refresh fan_in / fan_out counts from the edge table."""
        self.conn.execute("UPDATE nodes SET fan_in = 0, fan_out = 0")
        self.conn.execute(
            "UPDATE nodes SET fan_in = COALESCE((SELECT COUNT(*) FROM edges e "
            "WHERE e.dst = nodes.id AND e.kind = 'CALLS'), 0)")
        self.conn.execute(
            "UPDATE nodes SET fan_out = COALESCE((SELECT COUNT(*) FROM edges e "
            "WHERE e.src = nodes.id AND e.kind = 'CALLS'), 0)")

    def set_fingerprints(self, items: Iterable[tuple[str, str]]) -> None:
        """Bulk-update fingerprints: [(node_id, fingerprint), ...]."""
        self.conn.executemany(
            "UPDATE nodes SET fingerprint = ? WHERE id = ?",
            [(fp, node_id) for node_id, fp in items],
        )

    def wipe(self) -> None:
        """Drop all indexed content, keeping the file and its schema."""
        for table in ("edges", "nodes", "nodes_fts", "embeddings", "files"):
            self.conn.execute(f"DELETE FROM {table}")
        self.conn.commit()

    def snapshot_summaries(self, paths: Iterable[str]) -> dict[str, tuple]:
        """Capture summaries for the nodes of *paths* before they are reparsed.

        Re-indexing deletes and reinserts every node in a changed file, so
        without this an edit to one function would discard the summaries of all
        its neighbours — and they would be paid for again on the next LLM pass.
        """
        paths = list(paths)
        if not paths:
            return {}
        snapshot: dict[str, tuple] = {}
        for chunk in _chunks(paths, 400):
            marks = ",".join("?" * len(chunk))
            for row in self.conn.execute(
                "SELECT id, summary, summary_source, summary_model, summary_body_hash "
                f"FROM nodes WHERE file_path IN ({marks}) AND summary IS NOT NULL", chunk
            ):
                snapshot[row["id"]] = (row["summary"], row["summary_source"],
                                       row["summary_model"], row["summary_body_hash"])
        return snapshot

    def restore_summaries(self, snapshot: dict[str, tuple]) -> int:
        """Re-apply snapshotted summaries to nodes whose body hash is unchanged."""
        restored = 0
        for node_id, (summary, source, model, body_hash) in snapshot.items():
            row = self.conn.execute("SELECT body_hash FROM nodes WHERE id = ?",
                                    (node_id,)).fetchone()
            if row is None or not body_hash or row["body_hash"] != body_hash:
                continue
            self.set_summary(node_id, summary, source, model, body_hash)
            restored += 1
        return restored

    def snapshot_edge_summaries(self, paths: Iterable[str]) -> dict[tuple, tuple]:
        """Capture edge summaries for edges recorded against *paths*."""
        paths = list(paths)
        if not paths:
            return {}
        snapshot: dict[tuple, tuple] = {}
        for chunk in _chunks(paths, 400):
            marks = ",".join("?" * len(chunk))
            for row in self.conn.execute(
                f"SELECT src, dst, kind, summary, summary_source FROM edges "
                f"WHERE file_path IN ({marks}) AND summary IS NOT NULL", chunk
            ):
                snapshot[(row["src"], row["dst"], row["kind"])] = (row["summary"],
                                                                   row["summary_source"])
        return snapshot

    def restore_edge_summaries(self, snapshot: dict[tuple, tuple]) -> int:
        restored = 0
        for (src, dst, kind), (summary, source) in snapshot.items():
            cursor = self.conn.execute(
                "UPDATE edges SET summary = ?, summary_source = ? "
                "WHERE src = ? AND dst = ? AND kind = ? AND (summary IS NULL OR summary = '')",
                (summary, source, src, dst, kind),
            )
            restored += cursor.rowcount
        return restored

    # -- embeddings ---------------------------------------------------------

    def put_embeddings(self, items: Iterable[tuple[str, np.ndarray, str]]) -> int:
        rows, count = [], 0
        for node_id, vec, text_hash in items:
            count += 1
            arr = np.asarray(vec, dtype=np.float32)
            rows.append((node_id, int(arr.shape[0]), arr.tobytes(), text_hash))
        self.conn.executemany(
            "INSERT INTO embeddings(node_id, dim, vec, text_hash) VALUES(?,?,?,?) "
            "ON CONFLICT(node_id) DO UPDATE SET dim=excluded.dim, vec=excluded.vec, "
            "text_hash=excluded.text_hash",
            rows,
        )
        return count

    def embedding_hashes(self) -> dict[str, str]:
        return {r["node_id"]: r["text_hash"]
                for r in self.conn.execute("SELECT node_id, text_hash FROM embeddings")}

    def load_embedding_matrix(self) -> tuple[list[str], Optional[np.ndarray]]:
        """Return (node_ids, matrix) with one L2-normalized row per node."""
        rows = self.conn.execute("SELECT node_id, dim, vec FROM embeddings ORDER BY node_id").fetchall()
        if not rows:
            return [], None
        dim = rows[0]["dim"]
        ids, vectors = [], []
        for row in rows:
            if row["dim"] != dim:
                continue
            ids.append(row["node_id"])
            vectors.append(np.frombuffer(row["vec"], dtype=np.float32))
        if not vectors:
            return [], None
        return ids, np.vstack(vectors)

    # -- lexical search -----------------------------------------------------

    def search_lexical(self, query: str, limit: int = 30) -> list[tuple[str, float]]:
        """BM25 search over names, docstrings and summaries. Returns (id, score)."""
        match = _fts_query(query)
        if not match:
            return []
        try:
            rows = self.conn.execute(
                "SELECT node_id, bm25(nodes_fts, 8.0, 4.0, 1.0, 2.0) AS score "
                "FROM nodes_fts WHERE nodes_fts MATCH ? ORDER BY score LIMIT ?",
                (match, limit),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            logger.debug("FTS query failed for %r: %s", query, exc)
            return []
        # bm25() returns negative numbers, better matches more negative.
        return [(r["node_id"], -float(r["score"])) for r in rows]

    # -- reporting ----------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        def scalar(sql: str, *params: Any) -> int:
            return int(self.conn.execute(sql, params).fetchone()[0])

        kinds = {r["kind"]: r["n"] for r in self.conn.execute(
            "SELECT kind, COUNT(*) AS n FROM nodes GROUP BY kind")}
        edge_kinds = {r["kind"]: r["n"] for r in self.conn.execute(
            "SELECT kind, COUNT(*) AS n FROM edges GROUP BY kind")}
        languages = {r["language"]: r["n"] for r in self.conn.execute(
            "SELECT language, COUNT(*) AS n FROM files GROUP BY language")}
        return {
            "repo_root": self.get_meta("repo_root"),
            "db_path": str(self.db_path),
            "db_size_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
            "files": scalar("SELECT COUNT(*) FROM files"),
            "languages": languages,
            "nodes": scalar("SELECT COUNT(*) FROM nodes"),
            "node_kinds": kinds,
            "edges": scalar("SELECT COUNT(*) FROM edges"),
            "edge_kinds": edge_kinds,
            "summarized": scalar("SELECT COUNT(*) FROM nodes WHERE summary IS NOT NULL AND summary <> ''"),
            "summarized_edges": scalar("SELECT COUNT(*) FROM edges WHERE summary IS NOT NULL AND summary <> ''"),
            "embedded": scalar("SELECT COUNT(*) FROM embeddings"),
            "embed_model": self.get_meta("embed_model"),
            "summary_model": self.get_meta("summary_model"),
            "indexed_at": self.get_meta("indexed_at"),
        }

    def commit(self) -> None:
        self.conn.commit()


# ---------------------------------------------------------------------------
# Row mapping
# ---------------------------------------------------------------------------

_NODE_FIELDS = {f.name for f in dataclass_fields(Node)}


def _row_to_node(row: sqlite3.Row) -> Node:
    data: dict[str, Any] = {k: row[k] for k in row.keys() if k in _NODE_FIELDS}
    for field_name in _NODE_JSON_FIELDS:
        data[field_name] = json.loads(data.get(field_name) or "[]")
    data["param_types"] = json.loads(row["param_types"] or "{}")
    for field_name in _NODE_BOOL_FIELDS:
        data[field_name] = bool(data.get(field_name))
    return Node(**data)


def _row_to_edge(row: sqlite3.Row) -> Edge:
    return Edge(
        src=row["src"], dst=row["dst"], kind=row["kind"], file_path=row["file_path"] or "",
        line=row["line"] or 0, count=row["count"] or 1, resolved=bool(row["resolved"]),
        external=bool(row["external"]), detail=row["detail"],
        summary=row["summary"], summary_source=row["summary_source"],
    )


def _chunks(items: list[Any], size: int) -> Iterator[list[Any]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 MATCH expression.

    User queries are natural language, not FTS syntax, so every token is quoted
    and OR-joined; a bare quote or dash would otherwise be a syntax error.
    """
    tokens = [t for t in "".join(c if c.isalnum() or c in "_." else " " for c in query).split() if t]
    if not tokens:
        return ""
    parts = []
    for token in tokens[:12]:
        parts.append(f'"{token}"')
        if "." in token:
            parts.extend(f'"{piece}"' for piece in token.split(".") if len(piece) > 2)
    return " OR ".join(parts)


__all__ = ["GraphStore", "StoreError", "store_path", "SCHEMA_VERSION", "STORE_DIRNAME"]
