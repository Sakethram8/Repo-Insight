"""GraphStore: persistence, summary lifecycle, and lexical search."""

from __future__ import annotations

import sqlite3
import sys

import numpy as np
import pytest

from repo_insight.model import Edge, Node
from repo_insight.store import GraphStore, StoreError, store_path


@pytest.fixture
def store(tmp_path):
    with GraphStore.open(tmp_path) as store:
        yield store


def make_node(node_id="pkg.mod.func", **kwargs):
    defaults = dict(kind="function", name=node_id.rsplit(".", 1)[-1],
                    file_path="pkg/mod.py", module="pkg.mod", body_hash="h1")
    defaults.update(kwargs)
    return Node(id=node_id, **defaults)


class TestRoundTrip:
    def test_node_survives_a_write_and_read(self, store):
        store.upsert_nodes([make_node(params=["a", "b"], return_type="int",
                                      docstring="Adds numbers.")])
        node = store.get_node("pkg.mod.func")
        assert node.params == ["a", "b"]
        assert node.return_type == "int"
        assert node.signature() == "func(a, b) -> int"

    def test_edges_are_keyed_by_src_dst_kind(self, store):
        store.upsert_nodes([make_node("a.b"), make_node("c.d")])
        store.upsert_edges([Edge(src="a.b", dst="c.d", kind="CALLS", line=3)])
        store.upsert_edges([Edge(src="a.b", dst="c.d", kind="CALLS", line=9, count=4)])
        edges = store.edges_from("a.b")
        assert len(edges) == 1
        assert edges[0].count == 4 and edges[0].line == 9

    def test_dataflow_detail_round_trips(self, store):
        store.upsert_nodes([make_node("a.b"), make_node("cfg", kind="module")])
        store.upsert_edges([Edge(src="a.b", dst="cfg", kind="READS", detail="DB_URL")])
        assert store.edges_from("a.b")[0].detail == "DB_URL"

    def test_opening_a_missing_index_explains_how_to_fix_it(self, tmp_path):
        with pytest.raises(StoreError, match="repo-insight index"):
            GraphStore.open_existing(tmp_path / "never-indexed")


class TestSummaryLifecycle:
    def test_summary_survives_reindex_of_unchanged_body(self, store):
        store.upsert_nodes([make_node(body_hash="same")])
        store.set_summary("pkg.mod.func", "Adds two numbers", "llm", "m", "same")
        store.upsert_nodes([make_node(body_hash="same")])
        assert store.get_node("pkg.mod.func").summary == "Adds two numbers"

    def test_summary_is_dropped_when_the_body_changes(self, store):
        store.upsert_nodes([make_node(body_hash="before")])
        store.set_summary("pkg.mod.func", "Adds two numbers", "llm", "m", "before")
        store.upsert_nodes([make_node(body_hash="after")])
        assert store.get_node("pkg.mod.func").summary is None

    def test_stale_summaries_are_queued_for_regeneration(self, store):
        store.upsert_nodes([make_node(body_hash="before")])
        store.set_summary("pkg.mod.func", "old", "llm", "m", "before")
        store.upsert_nodes([make_node(body_hash="after")])
        pending = [n.id for n in store.nodes_needing_summary()]
        assert "pkg.mod.func" in pending


class TestDeletion:
    def test_forgetting_more_files_than_a_query_takes(self, store):
        # webpack: 40,000 files, and `index` ended in "too many SQL variables".
        if hasattr(store.conn, "setlimit"):                # Python 3.11
            store.conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
        assert store.forget_files(f"src/{n}.js" for n in range(1500)) == 0

    def test_forgetting_a_file_removes_its_nodes_and_edges(self, store):
        store.upsert_nodes([make_node("a.b", file_path="a.py"),
                            make_node("c.d", file_path="c.py")])
        store.upsert_edges([Edge(src="a.b", dst="c.d", kind="CALLS", file_path="a.py")])
        store.forget_files(["a.py"])
        assert store.get_node("a.b") is None
        assert store.get_node("c.d") is not None
        assert store.all_edges() == []


class TestSearchAndVectors:
    def test_lexical_search_matches_docstrings(self, store):
        store.upsert_nodes([
            make_node("a.charge", name="charge", docstring="Charge a saved payment card."),
            make_node("a.login", name="login", docstring="Verify credentials."),
        ])
        assert store.search_lexical("payment card")[0][0] == "a.charge"

    def test_lexical_search_tolerates_punctuation(self, store):
        store.upsert_nodes([make_node("a.login", name="login", docstring="Verify credentials.")])
        assert store.search_lexical('"; drop table --') == []

    def test_embeddings_round_trip_as_a_matrix(self, store):
        store.upsert_nodes([make_node("a.b"), make_node("c.d")])
        store.put_embeddings([("a.b", np.ones(4, dtype=np.float32), "h"),
                              ("c.d", np.zeros(4, dtype=np.float32), "h")])
        ids, matrix = store.load_embedding_matrix()
        assert ids == ["a.b", "c.d"]
        assert matrix.shape == (2, 4)


class TestWhereTheMapLives:
    """Never inside the repository: there it could be committed, shipped in an image
    or archive, or served with the code, and one that arrived with a clone was read."""

    def test_outside_the_repository_in_the_users_data_folder(self, tmp_path, monkeypatch):
        home = tmp_path / "data"
        monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(home))
        repo = tmp_path / "repo"
        path = store_path(repo)
        assert repo.resolve() not in path.parents
        assert path.parent.parent == home.resolve() / "maps"
        assert path.parent.name.startswith("repo-")
        assert store_path(tmp_path / "other" / "repo") != path         # same name, other checkout

    def test_the_default_is_the_xdg_data_folder(self, tmp_path, monkeypatch):
        monkeypatch.delenv("REPO_INSIGHT_DATA_DIR", raising=False)
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
        assert store_path(tmp_path / "r").parent.parent == (tmp_path / "xdg" / "repo-insight" / "maps").resolve()

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows has no mode bits: the map folder "
                        "is under the user's own profile, which only they can read")
    def test_only_the_user_can_read_it(self, tmp_path):
        import stat
        GraphStore.open(tmp_path / "repo").close()
        path = store_path(tmp_path / "repo")
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700

    def test_nothing_is_written_into_the_repository(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        GraphStore.open(repo).close()
        assert list(repo.iterdir()) == []

    def test_a_data_folder_inside_the_repository_is_refused(self, tmp_path, monkeypatch):
        repo = tmp_path / "repo"
        monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(repo / "sub"))
        with pytest.raises(StoreError, match="inside the repository"):
            GraphStore.open(repo)

    def test_a_map_inside_the_repository_is_never_read(self, tmp_path):
        import shutil
        repo = tmp_path / "repo"
        with GraphStore.open(repo) as store:
            store.set_meta("planted", "yes")
        planted = repo / ".repo-insight" / "graph.db"
        planted.parent.mkdir(parents=True)
        shutil.move(store_path(repo), planted)                       # as if it came with a clone
        with GraphStore.open(repo) as store:
            assert store.get_meta("planted") is None
        assert planted.exists()                                       # left alone, not deleted


class TestMeta:
    def test_a_moved_checkout_reports_where_it_is_now(self, tmp_path):
        import shutil

        old = tmp_path / "old"
        old.mkdir()
        with GraphStore.open(old) as store:
            assert store.stats()["repo_root"] == str(old.resolve())
        new = tmp_path / "new"
        shutil.move(old, new)
        with pytest.raises(StoreError):                  # maps are kept by path: a moved
            GraphStore.open_existing(new)                # checkout is indexed afresh
        with GraphStore.open(new) as store:
            assert store.stats()["repo_root"] == str(new.resolve())

    def test_a_rebuild_forgets_which_model_wrote_the_summaries(self, tmp_path):
        with GraphStore.open(tmp_path) as store:
            store.set_meta("summary_model", "some-model")
            store.wipe()
            assert store.get_meta("summary_model") is None
            assert store.get_meta("schema_version") is not None


def test_a_v12_map_moves_its_edges_into_key_order(tmp_path):
    import sqlite3
    from repo_insight.indexer import index_repository
    from repo_insight.store import SCHEMA_VERSION, store_path
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "a.py").write_text("def f():\n    return g()\n\ndef g():\n    return 1\n", encoding="utf-8")
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        before = sorted(tuple(r) for r in store.conn.execute("SELECT src, dst, kind, line FROM edges"))
    conn = sqlite3.connect(store_path(repo))
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'edges'").fetchone()[0]
    conn.execute("ALTER TABLE edges RENAME TO edges_new")
    conn.execute(sql.replace(") WITHOUT ROWID", ")"))           # v12: a rowid table
    conn.execute("INSERT INTO edges SELECT * FROM edges_new")
    conn.execute("DROP TABLE edges_new")
    conn.execute("CREATE INDEX idx_edges_src ON edges(src, kind)")
    conn.execute("CREATE INDEX idx_edges_file ON edges(file_path)")
    conn.execute("UPDATE meta SET value = '12' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    with GraphStore.open(repo) as store:
        assert store.get_meta("schema_version") == SCHEMA_VERSION
        after = sorted(tuple(r) for r in store.conn.execute("SELECT src, dst, kind, line FROM edges"))
        sql = store.conn.execute("SELECT sql FROM sqlite_master WHERE name = 'edges'").fetchone()[0]
        indexes = {r[0] for r in store.conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'edges'")}
    assert after == before and before
    assert "WITHOUT ROWID" in sql
    assert not {"idx_edges_src", "idx_edges_file"} & indexes


def test_every_connection_uses_wal_and_waits_for_locks(tmp_path):
    """Two writers on one map (the server and a traced test) wait rather than fail."""
    import sqlite3
    import threading
    first = GraphStore.open(tmp_path)
    second = GraphStore.open_existing(tmp_path)
    try:
        for store in (first, second):
            assert store.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert store.conn.execute("PRAGMA busy_timeout").fetchone()[0] >= 15000
            assert not store.conn.in_transaction             # opening holds no write lock
        held, release = threading.Event(), threading.Event()

        def hold_the_write_lock():                           # its own connection, own thread
            conn = sqlite3.connect(str(first.db_path))
            conn.execute("BEGIN IMMEDIATE")
            held.set()
            release.wait(5)
            conn.commit()
            conn.close()

        holder = threading.Thread(target=hold_the_write_lock)
        holder.start()
        assert held.wait(5)
        threading.Timer(0.3, release.set).start()
        try:
            second.set_meta("waited", "1")                   # blocks until the holder commits
            second.commit()
        except sqlite3.OperationalError as exc:              # "database is locked"
            pytest.fail(f"a second writer failed instead of waiting: {exc}")
        holder.join(5)
        assert first.get_meta("waited") == "1"
    finally:
        first.close()
        second.close()
