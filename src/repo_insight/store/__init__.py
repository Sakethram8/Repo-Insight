# store/__init__.py
"""SQLite-backed graph store.

One file per repository, kept outside it, in the user's own data folder
(see locations.py), never inside the repository it describes. SQLite is the system
of record for nodes, edges, summaries and embedding blobs; traversal and vector
search read from it once and work in memory (see graph/ and search/).

Nothing here knows about parsing or LLMs — it stores and returns model objects.
"""

from __future__ import annotations

import re
import json
import logging
import os
import sqlite3
import time
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Container, Iterable, Iterator, Optional

import numpy as np

from ..locations import DATA_DIR_ENV, make_private_dir, map_dir, maps_home
from ..model import Edge, FlowSite, Node

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "15"
STORE_DIRNAME = ".repo-insight"      # the repository's own settings folder (config.toml) — never the map
DB_FILENAME = "graph.db"

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")
BUSY_TIMEOUT_MS = 30_000     # how long a connection waits for another's write lock

_NODE_JSON_FIELDS = ("params", "decorators", "raises", "bases")

# Names are searched by their words as well as whole (`SlackActionEndpoint` also
# as slack, action, endpoint) and the qualname column carries the module path, so
# "fix(slack): …" finds the code in sentry/integrations/slack/. See identifier_words.
_FILL_SEARCH_ROWS = (
    "INSERT INTO nodes_fts(rowid, node_id, name, qualname, docstring, summary, flow) "
    "SELECT rowid, id, ri_words(name), ri_words(COALESCE(module, '') || ' ' || COALESCE(qualname, '')), "
    "COALESCE(docstring, ''), COALESCE(summary, ''), COALESCE(flow_summary, '') FROM nodes")

_IDENTIFIER = re.compile(r"[A-Za-z0-9]+")
_WORD_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def identifier_words(text: Optional[str]) -> str:
    """*text* with every identifier's words added: `getReplayById` → `getReplayById
    get replay by id`; `static.app.views.replays` → `static app views replays`."""
    if not text:
        return ""
    words: list[str] = []
    for token in _IDENTIFIER.findall(text):
        words.append(token)
        parts = _WORD_PART.findall(token)
        if len(parts) > 1:
            words += [part.lower() for part in parts]
    return " ".join(dict.fromkeys(words))
_NODE_BOOL_FIELDS = ("is_method", "is_async", "is_exported", "is_test", "summary_stale")


def like_text(text: str) -> str:
    """*text* to be matched as written inside `LIKE ? ESCAPE '!'`: `_` is in most names,
    and unescaped it matches any character."""
    return re.sub(r"([!%_])", r"!\1", text)


class StoreError(RuntimeError):
    """Raised when a store cannot be opened or is incompatible."""


def store_path(repo_root: str | Path) -> Path:
    """Return the database path for *repo_root* (the file need not exist yet)."""
    return map_dir(repo_root) / DB_FILENAME


def legacy_store_path(repo_root: str | Path) -> Optional[Path]:
    """A map an older version left inside the repository, if one is there. It is
    never opened: it may have arrived with the code."""
    path = Path(repo_root).resolve() / STORE_DIRNAME / DB_FILENAME
    return path if path.is_file() else None


def _private_file(db_path: Path, repo_root: Path) -> None:
    """Create the map's folder (700) and file (600), refusing a place inside the repo."""
    folder = db_path.parent.resolve()
    if folder == repo_root or repo_root in folder.parents:
        raise StoreError(f"refusing to keep the map inside the repository ({folder}); "
                         f"point {DATA_DIR_ENV} somewhere outside it")
    make_private_dir(folder)
    if not db_path.exists():
        os.close(os.open(db_path, os.O_CREAT | os.O_WRONLY, 0o600))
    os.chmod(db_path, 0o600)


class GraphStore:
    """Read/write access to one repository's code graph."""

    def __init__(self, db_path: str | Path, repo_root: Optional[str | Path] = None):
        self.db_path = Path(db_path)
        if repo_root is None:
            raise StoreError("a map belongs to a repository: open it with GraphStore.open(repo_root)")
        self.repo_root = Path(repo_root).resolve()
        _private_file(self.db_path, self.repo_root)
        # Several connections write one map (the server's, an index run's, a traced
        # test's): wait up to BUSY_TIMEOUT_MS for a lock instead of failing at once.
        # WAL, so readers never wait on a writer, is set by the schema script on every open.
        self.conn = sqlite3.connect(str(self.db_path), timeout=BUSY_TIMEOUT_MS / 1000)
        self.conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        self.conn.row_factory = sqlite3.Row
        self.conn.create_function("ri_words", 1, identifier_words, deterministic=True)
        self._search_pending: Optional[set[str]] = None   # see defer_search_rows
        # Indexing writes a million rows in key order the indexes do not share; with
        # SQLite's ~2 MB default cache the B-trees thrash. Up to 128 MB, used as needed.
        self.conn.execute("PRAGMA cache_size = -131072")
        try:
            self.conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
            self._check_version()
        except sqlite3.OperationalError:
            # The script indexes a column an older file's table lacks (v11's
            # reading_tree has no `origin`): migrate first, then finish the script.
            self._check_version()
            self.conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
        self._note_location()
        # A new map's version is written in an open transaction; left open, it would
        # hold the write lock against every other connection until this one commits.
        self.conn.commit()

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
        elif current in _MIGRATIONS:
            # Columns first, all at once: a later version's code runs inside an
            # earlier migration step (v4's hierarchy build writes v5 edge rows).
            _add_missing_columns(self)
            start = current
            while current in _MIGRATIONS:
                current = _MIGRATIONS[current](self)
            self.set_meta("schema_version", SCHEMA_VERSION)
            self.conn.commit()
            logger.info("migrated %s from schema v%s to v%s", self.db_path, start, SCHEMA_VERSION)
        elif current != SCHEMA_VERSION:
            raise StoreError(
                f"index at {self.db_path} uses schema v{current}, this build expects "
                f"v{SCHEMA_VERSION}.\nRun: repo-insight index {self.repo_root} --rebuild"
            )

    def _note_location(self) -> None:
        """Keep the recorded repository path true when a checkout is moved or copied."""
        if self.get_meta("repo_root") != str(self.repo_root):
            self.set_meta("repo_root", str(self.repo_root))
            self.conn.commit()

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

    def file_index_times(self) -> dict[str, float]:
        """{file_path: when it was last indexed}, as a Unix timestamp."""
        return {r["path"]: float(r["indexed_at"] or 0)
                for r in self.conn.execute("SELECT path, indexed_at FROM files")}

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
        dropped = 0
        for chunk in _chunks(list(paths), 400):            # webpack has 40,000 files; SQLite takes 32,766
            marks = ",".join("?" * len(chunk))
            node_ids = [r["id"] for r in self.conn.execute(
                f"SELECT id FROM nodes WHERE file_path IN ({marks})", chunk)]
            if node_ids:
                self._delete_nodes(node_ids)       # their edges go with them, by source
            for table in ("files", "value_facts", "value_uses", "field_defs", "field_uses"):
                self.conn.execute(f"DELETE FROM {table} WHERE path IN ({marks})", chunk)
            dropped += len(node_ids)
        return dropped

    # -- what values are made of (value_types.py) ------------------------------

    def put_fields(self, paths: Iterable[str], defs: list[tuple], uses: list[tuple]) -> None:
        """Struct fields and global variables of *paths*, and who reads and writes them."""
        gone = [(path,) for path in paths]
        for table in ("field_defs", "field_uses"):
            self.conn.executemany(f"DELETE FROM {table} WHERE path = ?", gone)
        self.conn.executemany("INSERT INTO field_defs (path, owner, name, line, type) VALUES (?, ?, ?, ?, ?)", defs)
        self.conn.executemany("INSERT INTO field_uses (path, owner, name, src, line, how, sure) VALUES (?, ?, ?, ?, ?, ?, ?)", uses)

    def put_value_facts(self, facts: dict[str, dict[str, dict[str, list]]], uses: dict[str, set[str]]) -> None:
        """Replace what the files of *facts* state, {path: {owner: {name: values}}}, and the
        names their links rest on."""
        paths = [(path,) for path in {*facts, *uses}]
        self.conn.executemany("DELETE FROM value_facts WHERE path = ?", paths)
        self.conn.executemany("DELETE FROM value_uses WHERE path = ?", paths)
        self.conn.executemany(
            "INSERT INTO value_facts (path, owner, name, value) VALUES (?, ?, ?, ?)",
            [(path, owner, name, json.dumps(value)) for path, owners in facts.items()
             for owner, names in owners.items() for name, values in names.items() for value in values
             if "@" not in name[1:]])                    # x@120: a callback's own, no other file can use it
        self.conn.executemany("INSERT INTO value_uses (path, names) VALUES (?, ?)",
                              [(path, " ".join(sorted(names))) for path, names in uses.items()])

    def value_facts(self, owner: str, ignoring: Container[str] = ()) -> dict[str, list[tuple]]:
        """{name: values} *owner* has, from files not in *ignoring*."""
        found: dict[str, list[tuple]] = {}
        for row in self.conn.execute("SELECT path, name, value FROM value_facts WHERE owner = ? ORDER BY rowid",
                                     (owner,)):
            if row["path"] not in ignoring:
                found.setdefault(row["name"], []).append(_as_tuples(json.loads(row["value"])))
        return found

    def _delete_nodes(self, node_ids: list[str]) -> None:
        for chunk in _chunks(node_ids, 400):
            marks = ",".join("?" * len(chunk))
            self.conn.execute(f"DELETE FROM nodes_fts WHERE rowid IN "
                              f"(SELECT rowid FROM nodes WHERE id IN ({marks}))", chunk)
            self.conn.execute(f"DELETE FROM nodes WHERE id IN ({marks})", chunk)
            self.conn.execute(f"DELETE FROM embeddings WHERE node_id IN ({marks})", chunk)
            self.conn.execute(f"DELETE FROM edges WHERE src IN ({marks})", chunk)
            self.conn.execute(f"DELETE FROM flow_sites WHERE src IN ({marks})", chunk)

    # -- nodes --------------------------------------------------------------

    def upsert_nodes(self, nodes: Iterable[Node]) -> int:
        """Insert or update nodes, preserving any summary already earned.

        A summary survives re-indexing unless the body hash moved, which is what
        makes an LLM pass a one-time cost per function version.
        """
        rows, count = [], 0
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
        rows.sort(key=lambda row: row[0])        # the primary key's order: appends, not splits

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
        if self._search_pending is None:
            self._sync_search_rows([r[0] for r in rows])
        else:
            self._search_pending.update(r[0] for r in rows)
        return count

    # -- search rows ----------------------------------------------------------

    def defer_search_rows(self) -> None:
        """Until flush_search_rows(), note which nodes change instead of rewriting
        their search rows each time. An index run touches a function's row three
        times (node, step list, docstring summary), and an FTS update is a delete and
        a re-insert of every word: 11 s of a Home Assistant index, for one row."""
        if self._search_pending is None:
            self._search_pending = set()

    def flush_search_rows(self) -> None:
        """Write the search rows of every node changed since defer_search_rows()."""
        pending, self._search_pending = self._search_pending, None
        if pending:
            self._sync_search_rows(sorted(pending))

    def discard_search_rows(self) -> None:
        """Forget deferred rows (the transaction they belonged to was rolled back)."""
        self._search_pending = None

    def _sync_search_rows(self, node_ids: list[str]) -> None:
        """Rewrite the search rows for *node_ids* from what the nodes table now holds.

        From the table, not from the objects just written: the upsert keeps a
        summary the caller's object doesn't carry, and the search text must match."""
        for chunk in _chunks(node_ids, 400):
            marks = ",".join("?" * len(chunk))
            self.conn.execute(f"DELETE FROM nodes_fts WHERE rowid IN "
                              f"(SELECT rowid FROM nodes WHERE id IN ({marks}))", chunk)
            self.conn.execute(_FILL_SEARCH_ROWS + f" WHERE id IN ({marks})", chunk)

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

    def light_nodes(self, kinds: Iterable[str]) -> list[Node]:
        """Every node of *kinds* with its scalar fields only.

        Whole-repository passes (the hierarchy, the module graph) need names,
        places and counts, not parameter lists; skipping the JSON columns makes
        loading a large repository several times faster."""
        kinds = list(kinds)
        marks = ",".join("?" * len(kinds))
        return [Node(id=r["id"], kind=r["kind"], name=r["name"], file_path=r["file_path"] or "",
                     language=r["language"] or "", qualname=r["qualname"] or "",
                     module=r["module"] or "", parent=r["parent"], start_line=r["start_line"] or 0,
                     is_test=bool(r["is_test"]), body_hash=r["body_hash"] or "",
                     fan_in=r["fan_in"] or 0, summary=r["summary"],
                     summary_source=r["summary_source"])
                for r in self.conn.execute(
                    "SELECT id, kind, name, file_path, language, qualname, module, parent, "
                    "start_line, is_test, body_hash, fan_in, summary, summary_source "
                    f"FROM nodes WHERE kind IN ({marks}) ORDER BY id", kinds)]

    def find_nodes_by_name(self, name: str, limit: int = 20) -> list[Node]:
        """Resolve a bare name or partial FQN to candidate nodes, the likeliest meant first: a
        function or class before a file of that name, code before tests, the most used first."""
        rows = self.conn.execute(
            "SELECT * FROM nodes WHERE name = ? OR id = ? OR id LIKE ? ESCAPE '!' "
            "ORDER BY CASE WHEN id = ? THEN 0 WHEN name = ? THEN 1 ELSE 2 END, "
            "kind NOT IN ('function', 'class'), is_test, fan_in DESC, length(id), id "
            "LIMIT ?",
            (name, name, f"%.{like_text(name)}", name, name, limit),
        ).fetchall()
        return [_row_to_node(r) for r in rows]

    def set_summary(self, node_id: str, summary: str, source: str,
                    model: Optional[str] = None, body_hash: Optional[str] = None,
                    basis: Optional[dict[str, str]] = None) -> None:
        """Store a summary, clearing any stale mark. *basis* records, for a roll-up,
        the child summaries it was written from."""
        if body_hash is None:
            row = self.conn.execute("SELECT body_hash FROM nodes WHERE id = ?",
                                    (node_id,)).fetchone()
            body_hash = row["body_hash"] if row else None
        self.conn.execute(
            "UPDATE nodes SET summary = ?, summary_source = ?, summary_model = ?, "
            "summary_body_hash = ?, summary_stale = 0, summary_basis = ? WHERE id = ?",
            (summary, source, model, body_hash,
             json.dumps(basis, sort_keys=True) if basis else None, node_id),
        )
        if self._search_pending is not None:
            self._search_pending.add(node_id)
            return
        self.conn.execute("UPDATE nodes_fts SET summary = ? WHERE rowid = "
                          "(SELECT rowid FROM nodes WHERE id = ?)", (summary, node_id))

    def set_summaries(self, rows: Iterable[tuple[str, str, str, Optional[str]]]) -> None:
        """Many summaries at once, as set_summary would store them: (node id, summary,
        source, body hash). No model and no roll-up basis: the free tiers."""
        rows = list(rows)
        self.conn.executemany(
            "UPDATE nodes SET summary = ?, summary_source = ?, summary_model = NULL, "
            "summary_body_hash = ?, summary_stale = 0, summary_basis = NULL WHERE id = ?",
            [(summary, source, body_hash, node_id) for node_id, summary, source, body_hash in rows])
        if self._search_pending is not None:
            self._search_pending.update(node_id for node_id, _, _, _ in rows)
            return
        self.conn.executemany("UPDATE nodes_fts SET summary = ? WHERE rowid = "
                              "(SELECT rowid FROM nodes WHERE id = ?)",
                              [(summary, node_id) for node_id, summary, _, _ in rows])

    def mark_summary_stale(self, node_id: str, stale: bool = True) -> None:
        self.conn.execute("UPDATE nodes SET summary_stale = ? WHERE id = ?", (int(stale), node_id))

    def nodes_needing_summary(self, kinds: tuple[str, ...] = ("function", "class"),
                              limit: Optional[int] = None,
                              include_documented: bool = False,
                              include_lowconf: bool = False,
                              include_tests: bool = False) -> list[Node]:
        """Nodes whose summary is missing or stale relative to their body hash.

        With *include_documented*, nodes whose only summary came from a docstring
        are queued too — worth doing when the prose has drifted from the code.
        Test code only with *include_tests*: two thirds of Django's functions are
        tests, and search leaves them out unless asked, so their summaries were
        most of the bill and little of the use.
        """
        marks = ",".join("?" * len(kinds))
        stale = ("summary IS NULL OR summary = '' OR summary_body_hash IS NULL "
                 "OR summary_body_hash <> body_hash")
        if include_documented:
            stale += " OR summary_source = 'docstring'"
        if include_lowconf:
            stale += " OR summary_source = 'llm-lowconf'"
        tests = "" if include_tests else "AND is_test = 0 "
        sql = (f"SELECT * FROM nodes WHERE kind IN ({marks}) AND ({stale}) {tests}"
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
                         edge.summary, edge.summary_source, edge.first_seq,
                         int(edge.conditional), int(edge.in_loop), int(edge.in_handler)))
        # In key order, the table (stored in key order) is appended to rather than
        # split all over: denser pages, fewer of them touched.
        rows.sort(key=lambda row: (row[0], row[1], row[2]))
        self.conn.executemany(
            """INSERT INTO edges(src, dst, kind, file_path, line, count, resolved,
                                 external, detail, summary, summary_source,
                                 first_seq, conditional, in_loop, in_handler)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(src, dst, kind) DO UPDATE SET
                   file_path=excluded.file_path, line=excluded.line,
                   count=excluded.count, resolved=excluded.resolved,
                   external=excluded.external, detail=excluded.detail,
                   first_seq=excluded.first_seq, conditional=excluded.conditional,
                   in_loop=excluded.in_loop, in_handler=excluded.in_handler,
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

    def replace_observed_calls(self, calls: dict[tuple[str, str], int], command: str) -> int:
        """Store the calls one observed run saw, replacing the previous run's."""
        self.conn.execute("DELETE FROM observed_calls")
        self.conn.executemany("INSERT INTO observed_calls(src, dst, count) VALUES (?, ?, ?)",
                              [(src, dst, n) for (src, dst), n in calls.items()])
        self.set_meta("observed_command", command)
        self.set_meta("observed_at", str(int(time.time())))
        self.commit()
        return len(calls)

    def merge_observed_calls(self, calls: dict[tuple[str, str], int], command: str, *,
                             clear_sources: Iterable[str] = ()) -> int:
        """Merge *calls* into observed_calls, first clearing rows whose src is in
        *clear_sources* (e.g. re-observed Go package test functions). Returns total rows."""
        for chunk in _chunks(list(clear_sources), 400):
            marks = ",".join("?" * len(chunk))
            self.conn.execute(f"DELETE FROM observed_calls WHERE src IN ({marks})", chunk)
        if calls:
            self.conn.executemany(
                "INSERT INTO observed_calls(src, dst, count) VALUES (?, ?, ?) "
                "ON CONFLICT(src, dst) DO UPDATE SET count = excluded.count",
                [(src, dst, n) for (src, dst), n in calls.items()],
            )
        self.set_meta("observed_command", command)
        self.set_meta("observed_at", str(int(time.time())))
        self.commit()
        return int(self.conn.execute("SELECT COUNT(*) FROM observed_calls").fetchone()[0])

    def observed_calls(self) -> list[tuple[str, str, int]]:
        return [(r["src"], r["dst"], r["count"]) for r in self.conn.execute(
            "SELECT src, dst, count FROM observed_calls")]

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

    def wipe(self, compact: bool = True) -> None:
        """Drop all indexed content, keeping the file and its schema. *compact* shrinks
        the file too; a rebuild that refills it straight away passes False (VACUUM
        of Home Assistant's map took 14 s, and the space is reused anyway)."""
        for table in ("edges", "nodes", "nodes_fts", "embeddings", "files", "flow_sites",
                      "summary_leases", "boundaries", "reading_tree", "tree_links", "reexports", "vectors",
                      "value_facts", "value_uses", "field_defs", "field_uses"):
            self.conn.execute(f"DELETE FROM {table}")
        # What wrote the summaries and vectors that were just deleted no longer applies.
        self.conn.execute("DELETE FROM meta WHERE key IN ('summary_model', 'embed_model', "
                          "'reexports_version')")
        self.conn.commit()
        if compact:
            self.conn.execute("VACUUM")           # deleting rows alone never shrinks the file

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
                f"FROM nodes WHERE file_path IN ({marks}) AND summary IS NOT NULL "
                # a docstring's summary costs nothing to make again, by the current rules
                "AND COALESCE(summary_source, '') <> 'docstring'", chunk
            ):
                snapshot[row["id"]] = (row["summary"], row["summary_source"],
                                       row["summary_model"], row["summary_body_hash"])
        return snapshot

    def snapshot_flow_summaries(self, paths: Iterable[str]) -> dict[str, tuple[str, str, str]]:
        """Step lists written by an LLM or agent for the nodes of *paths*.

        Heuristic outlines are rebuilt on every parse, so only the written ones
        need carrying across the delete-and-reinsert.
        """
        snapshot: dict[str, tuple[str, str, str]] = {}
        for chunk in _chunks(list(paths), 400):
            marks = ",".join("?" * len(chunk))
            for row in self.conn.execute(
                "SELECT id, flow_summary, flow_source, flow_body_hash FROM nodes "
                f"WHERE file_path IN ({marks}) AND flow_summary IS NOT NULL "
                "AND flow_source <> 'heuristic'", chunk
            ):
                snapshot[row["id"]] = (row["flow_summary"], row["flow_source"],
                                       row["flow_body_hash"])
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

    # -- logic flow ---------------------------------------------------------

    def put_flow_sites(self, sites: Iterable[FlowSite]) -> int:
        # A function's rows were deleted with it (see _delete_nodes), so plain inserts.
        rows = [(s.src, s.dst, s.kind, s.line, s.column, s.seq, s.guard,
                 json.dumps(s.blocks) if s.blocks else None, s.handler, int(s.is_await),
                 int(s.deferred), int(s.resolved), s.detail) for s in sites]
        self.conn.executemany(
            "INSERT INTO flow_sites(src, dst, kind, line, col, seq, guard, "
            "blocks, handler, is_await, deferred, resolved, detail) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def flow_sites(self, src: Optional[str] = None, dst: Optional[str] = None,
                   kinds: Optional[Iterable[str]] = None) -> list[FlowSite]:
        """Sites in source order, filtered by the function they are in and/or their target."""
        clauses, params = [], []
        if src is not None:
            clauses.append("src = ?")
            params.append(src)
        if dst is not None:
            clauses.append("dst = ?")
            params.append(dst)
        if kinds:
            kinds = list(kinds)
            clauses.append(f"kind IN ({','.join('?' * len(kinds))})")
            params.extend(kinds)
        else:
            clauses.append("kind != 'RECURSES'")      # places to edit, not steps
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        return [_row_to_site(row) for row in self.conn.execute(
            f"SELECT * FROM flow_sites{where} ORDER BY src, seq", params)]

    def set_flow_summary(self, node_id: str, text: Optional[str], source: str,
                         body_hash: Optional[str]) -> None:
        self.set_flow_summaries([(node_id, text, source, body_hash)])

    def set_flow_summaries(self, rows: Iterable[tuple[str, Optional[str], str, Optional[str]]]) -> None:
        """Many step lists at once: (node id, text, source, body hash). One statement
        per table instead of two per function (33k functions in Django)."""
        rows = list(rows)
        self.conn.executemany(
            "UPDATE nodes SET flow_summary = ?, flow_source = ?, flow_body_hash = ? WHERE id = ?",
            [(text, source if text else None, body_hash if text else None, node_id)
             for node_id, text, source, body_hash in rows])
        if self._search_pending is not None:
            self._search_pending.update(node_id for node_id, _, _, _ in rows)
            return
        self.conn.executemany("UPDATE nodes_fts SET flow = ? WHERE rowid = "
                              "(SELECT rowid FROM nodes WHERE id = ?)",
                              [(text or "", node_id) for node_id, text, _, _ in rows])

    # -- agent work leases ---------------------------------------------------

    def leased_nodes(self, now: float) -> set[str]:
        """Nodes currently handed out to some session."""
        return {row["node_id"] for row in self.conn.execute(
            "SELECT node_id FROM summary_leases WHERE expires_at > ?", (now,))}

    def take_lease(self, node_id: str, lease: str, body_hash: Optional[str],
                   expires_at: float) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO summary_leases(node_id, lease, body_hash, expires_at) "
            "VALUES(?,?,?,?)", (node_id, lease, body_hash, expires_at))

    def get_lease(self, node_id: str) -> Optional[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM summary_leases WHERE node_id = ?",
                                 (node_id,)).fetchone()

    def release_lease(self, node_id: str) -> None:
        self.conn.execute("DELETE FROM summary_leases WHERE node_id = ?", (node_id,))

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

    def cached_vectors(self, model: str, hashes: Iterable[str]) -> dict[str, np.ndarray]:
        """{text hash: vector} for the texts *model* has embedded before."""
        hashes, found = list(dict.fromkeys(hashes)), {}
        for start in range(0, len(hashes), 500):
            part = hashes[start:start + 500]
            for row in self.conn.execute(
                    f"SELECT text_hash, vec FROM vectors WHERE model = ? "
                    f"AND text_hash IN ({','.join('?' * len(part))})", (model, *part)):
                found[row["text_hash"]] = np.frombuffer(row["vec"], dtype=np.float32)
        return found

    def cache_vectors(self, model: str, items: Iterable[tuple[str, np.ndarray]]) -> None:
        """Keep vectors for next time. A map being written elsewhere just means they are
        made again: an answer never fails, or waits, for its cache."""
        try:
            self.conn.executemany(
                "INSERT OR REPLACE INTO vectors(model, text_hash, vec) VALUES(?,?,?)",
                [(model, digest, np.asarray(vec, dtype=np.float32).tobytes()) for digest, vec in items])
            self.conn.commit()
        except sqlite3.OperationalError as exc:
            self.conn.rollback()
            logger.debug("vectors not kept: %s", exc)

    # -- lexical search -----------------------------------------------------

    def search_lexical(self, query: str, limit: int = 30,
                       include_tests: bool = True) -> list[tuple[str, float]]:
        """BM25 search over names, docstrings and summaries. Returns (id, score).

        Tests are left out here, before the cut, when they are not wanted: where
        tests outnumber source (Django), they otherwise take nearly every place
        in the top *limit* and the caller is left with a handful of results.
        """
        match = _fts_query(query)
        if not match:
            return []
        # A join, one rowid lookup per match. As `rowid IN (SELECT …)` SQLite listed
        # every node first: 1.7 s a query on Django, against 10 ms this way.
        source, only = ("", "") if include_tests else (
            "JOIN nodes ON nodes.rowid = nodes_fts.rowid ", "AND nodes.is_test = 0 ")
        try:
            rows = self.conn.execute(
                # Weights are per column in table order, and the unindexed node_id
                # counts: leaving it out shifted every weight one column along.
                "SELECT node_id, bm25(nodes_fts, 0.0, 8.0, 4.0, 1.0, 2.0, 1.5) AS score "
                f"FROM nodes_fts {source}WHERE nodes_fts MATCH ? {only}ORDER BY score LIMIT ?",
                (match, limit),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            logger.debug("FTS query failed for %r: %s", query, exc)
            return []
        # bm25() returns negative numbers, better matches more negative.
        return [(r["node_id"], -float(r["score"])) for r in rows]

    def test_node_ids(self) -> set[str]:
        return {row[0] for row in self.conn.execute("SELECT id FROM nodes WHERE is_test = 1")}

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


_ADDED_COLUMNS = {
    "nodes": [("depth", "INTEGER DEFAULT 0"), ("child_count", "INTEGER DEFAULT 0"),      # v4
              ("flow_summary", "TEXT"), ("flow_source", "TEXT"), ("flow_body_hash", "TEXT"),  # v5
              ("summary_stale", "INTEGER DEFAULT 0"), ("summary_basis", "TEXT")],                # v6
    "edges": [("first_seq", "INTEGER"), ("conditional", "INTEGER DEFAULT 0"),           # v5
              ("in_loop", "INTEGER DEFAULT 0"), ("in_handler", "INTEGER DEFAULT 0")],
}


def _add_missing_columns(store: GraphStore) -> None:
    for table, columns in _ADDED_COLUMNS.items():
        present = {row["name"] for row in store.conn.execute(f"PRAGMA table_info({table})")}
        for name, definition in columns:
            if name not in present:
                store.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def _migrate_3_to_4(store: GraphStore) -> str:
    """v4 adds the directory and repo levels, built from the modules already
    stored. No file is reparsed, so every summary and embedding carries over."""
    from ..hierarchy import build_hierarchy

    build_hierarchy(store, store.repo_root)
    return "4"


def _migrate_4_to_5(store: GraphStore) -> str:
    """v5 adds logic flow, which only the parser can produce.

    Every file is marked for reparsing: its content hash is cleared, so the next
    index run parses it again, and its index time is cleared, so a running MCP
    server sees it as changed. Summaries carry over through the body-hash
    snapshot the indexer already takes; embeddings of reparsed nodes are rebuilt.
    """
    store.conn.execute("UPDATE files SET content_hash = '', indexed_at = 0")
    return "5"


def _migrate_5_to_6(store: GraphStore) -> str:
    """v6 adds the stale mark and basis for roll-up summaries: columns only."""
    return "6"


def _migrate_6_to_7(store: GraphStore) -> str:
    """v7 keys search rows by their node's rowid and adds step lists to search.

    The search table is derived data: drop it and refill it from the nodes."""
    store.conn.execute("DROP TABLE IF EXISTS nodes_fts")
    store.conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    store.conn.execute(_FILL_SEARCH_ROWS)
    return "7"


def _migrate_7_to_8(store: GraphStore) -> str:
    """v8 slims the step table (no text primary key, no file column). Steps are
    derived from the parse, so the table is recreated and every file reparsed once."""
    store.conn.execute("DROP TABLE IF EXISTS flow_sites")
    store.conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    store.conn.execute("UPDATE files SET content_hash = '', indexed_at = 0")
    return "8"


def _migrate_8_to_9(store: GraphStore) -> str:
    """v9 adds entry and exit points. They are derived from the graph, so the table
    starts empty and the next index run fills it (even when no file changed)."""
    store.conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    return "9"


def _migrate_9_to_10(store: GraphStore) -> str:
    """v10 adds the reading tree: derived, filled by the next index run."""
    store.conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    return "10"


def _migrate_10_to_11(store: GraphStore) -> str:
    """v11 records how each route step is linked. The tree is derived: recreate it
    and let the next index run fill it."""
    store.conn.execute("DROP TABLE IF EXISTS reading_tree")
    store.conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    store.conn.execute("DELETE FROM meta WHERE key = 'tree_version'")
    return "11"


def _migrate_11_to_12(store: GraphStore) -> str:
    """v12 records which entry point each route starts at. Derived: recreated."""
    store.conn.execute("DROP TABLE IF EXISTS reading_tree")
    store.conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    store.conn.execute("DELETE FROM meta WHERE key = 'tree_version'")
    return "12"


def _migrate_12_to_13(store: GraphStore) -> str:
    """v13 stores edges in key order (WITHOUT ROWID) and drops the indexes by source
    (the key serves it) and by file (unused). Copied, not reparsed."""
    conn = store.conn
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(edges)")]
    conn.execute("DROP INDEX IF EXISTS idx_edges_src")
    conn.execute("DROP INDEX IF EXISTS idx_edges_file")
    conn.execute("DROP INDEX IF EXISTS idx_edges_dst")
    conn.execute("DROP INDEX IF EXISTS idx_edges_kind")
    conn.execute("ALTER TABLE edges RENAME TO edges_v12")
    conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))          # the new edges table and indexes
    listed = ", ".join(columns)
    conn.execute(f"INSERT OR IGNORE INTO edges ({listed}) SELECT {listed} FROM edges_v12")
    conn.execute("DROP TABLE edges_v12")
    return "13"


def _migrate_13_to_14(store: GraphStore) -> str:
    """v14 searches identifiers by their words and modules by their path. The search
    table is derived: refilled from the nodes."""
    store.conn.execute("DROP TABLE IF EXISTS nodes_fts")
    store.conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    store.conn.execute(_FILL_SEARCH_ROWS)
    return "14"


def _migrate_14_to_15(store: GraphStore) -> str:
    """v15 decides is_test by the file alone: a product method named test_*
    (Flask.test_request_context) was marked a test. Recomputed per file, no reparse.

    Go files are read again: calls into a package at the top of the module
    (`store.New()` with store/ beside go.mod) were linked to an id that does not exist."""
    from ..indexer import _is_test_path
    kinds = "kind IN ('module', 'class', 'function')"     # what the indexer marks
    files = [row[0] for row in store.conn.execute(f"SELECT DISTINCT file_path FROM nodes WHERE {kinds}")]
    store.conn.executemany(f"UPDATE nodes SET is_test = ? WHERE file_path = ? AND {kinds}",
                           [(int(_is_test_path(path or "")), path) for path in files])
    store.conn.execute("UPDATE files SET content_hash = '', indexed_at = 0 WHERE path LIKE '%.go'")
    return "15"


_MIGRATIONS = {"3": _migrate_3_to_4, "4": _migrate_4_to_5, "5": _migrate_5_to_6,
               "6": _migrate_6_to_7, "7": _migrate_7_to_8, "8": _migrate_8_to_9,
               "9": _migrate_9_to_10, "10": _migrate_10_to_11,
               "11": _migrate_11_to_12, "12": _migrate_12_to_13,
               "13": _migrate_13_to_14, "14": _migrate_14_to_15}


def _row_to_node(row: sqlite3.Row) -> Node:
    data: dict[str, Any] = {k: row[k] for k in row.keys() if k in _NODE_FIELDS}
    for field_name in _NODE_JSON_FIELDS:
        data[field_name] = json.loads(data.get(field_name) or "[]")
    data["param_types"] = json.loads(row["param_types"] or "{}")
    for field_name in _NODE_BOOL_FIELDS:
        data[field_name] = bool(data.get(field_name))
    return Node(**data)


def _row_to_edge(row: sqlite3.Row) -> Edge:
    keys = row.keys()
    return Edge(
        src=row["src"], dst=row["dst"], kind=row["kind"], file_path=row["file_path"] or "",
        line=row["line"] or 0, count=row["count"] or 1, resolved=bool(row["resolved"]),
        external=bool(row["external"]), detail=row["detail"],
        summary=row["summary"], summary_source=row["summary_source"],
        first_seq=row["first_seq"] if "first_seq" in keys else None,
        conditional=bool(row["conditional"]) if "conditional" in keys else False,
        in_loop=bool(row["in_loop"]) if "in_loop" in keys else False,
        in_handler=bool(row["in_handler"]) if "in_handler" in keys else False,
    )


def _row_to_site(row: sqlite3.Row) -> FlowSite:
    return FlowSite(
        src=row["src"], dst=row["dst"], kind=row["kind"], file_path="",
        line=row["line"], column=row["col"] or 0, seq=row["seq"], guard=row["guard"],
        blocks=json.loads(row["blocks"] or "[]"), handler=row["handler"],
        is_await=bool(row["is_await"]), deferred=bool(row["deferred"]),
        resolved=bool(row["resolved"]), detail=row["detail"],
    )


def _as_tuples(value: Any) -> Any:
    return tuple(_as_tuples(part) for part in value) if isinstance(value, list) else value


def _chunks(items: list[Any], size: int) -> Iterator[list[Any]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


# Words that say nothing about where code is: English glue, and the words every
# issue and pull-request template uses.
_STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does doesn for from had has have
how i if in into is it its may might more most no not of on or our should so some
such than that the their them then there these they this those to too was we were
what when where which while who why will with would you your also just only very via
fix fixes fixed bug issue issues pr description ticket summary changes change please
see ai agents agent comment commentary section here below above
""".split())
_MAX_TERMS = 40


def _fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 MATCH expression.

    User queries are natural language, not FTS syntax, so every token is quoted
    and OR-joined; a bare quote or dash would otherwise be a syntax error. An
    identifier is searched whole and by its words (`replayContext`: also replay,
    context), as the index stores it; words that only glue a sentence are dropped.
    """
    tokens = [t for t in "".join(c if c.isalnum() or c in "_." else " " for c in query).split() if t]
    terms: list[str] = []
    for token in tokens:
        pieces = [token] + [piece for piece in token.split(".") if len(piece) > 2] if "." in token else [token]
        for piece in pieces:
            terms.append(piece.strip("._"))
            parts = _WORD_PART.findall(piece)
            if len(parts) > 1:
                terms += [part.lower() for part in parts if len(part) > 2]
    unique = [t for t in dict.fromkeys(terms) if t and t.lower() not in _STOPWORDS
              and not (len(t) < 2 and not t.isdigit())]
    return " OR ".join(f'"{term}"' for term in unique[:_MAX_TERMS])


__all__ = ["GraphStore", "StoreError", "store_path", "map_dir", "maps_home", "legacy_store_path",
           "SCHEMA_VERSION", "STORE_DIRNAME"]
