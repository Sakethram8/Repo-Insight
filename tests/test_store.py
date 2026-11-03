"""GraphStore: persistence, summary lifecycle, and lexical search."""

from __future__ import annotations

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


def test_store_path_is_inside_the_repo(tmp_path):
    assert store_path(tmp_path) == tmp_path.resolve() / ".repo-insight" / "graph.db"


class TestMeta:
    def test_a_moved_checkout_reports_where_it_is_now(self, tmp_path):
        import shutil

        old = tmp_path / "old"
        with GraphStore.open(old) as store:
            assert store.stats()["repo_root"] == str(old.resolve())
        new = tmp_path / "new"
        shutil.move(old, new)
        with GraphStore.open_existing(new) as store:
            assert store.stats()["repo_root"] == str(new.resolve())

    def test_a_rebuild_forgets_which_model_wrote_the_summaries(self, tmp_path):
        with GraphStore.open(tmp_path) as store:
            store.set_meta("summary_model", "some-model")
            store.wipe()
            assert store.get_meta("summary_model") is None
            assert store.get_meta("schema_version") is not None


def test_the_index_folder_ignores_itself_but_not_the_project_config(tmp_path):
    import shutil
    import subprocess

    if not shutil.which("git"):
        pytest.skip("git not available")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    GraphStore.open(tmp_path).close()
    (tmp_path / ".repo-insight" / "config.toml").write_text("[summaries]\nmode = 'off'\n")

    status = subprocess.run(["git", "-C", str(tmp_path), "status", "--porcelain", "-uall"],
                            capture_output=True, text=True, check=True).stdout
    assert "graph.db" not in status
    assert ".repo-insight/config.toml" in status


def test_an_existing_ignore_file_in_the_index_folder_is_left_alone(tmp_path):
    folder = tmp_path / ".repo-insight"
    folder.mkdir()
    (folder / ".gitignore").write_text("graph.db\n")
    GraphStore.open(tmp_path).close()
    assert (folder / ".gitignore").read_text() == "graph.db\n"


def test_a_v12_map_moves_its_edges_into_key_order(tmp_path):
    import sqlite3
    from repo_insight.indexer import index_repository
    from repo_insight.store import SCHEMA_VERSION, store_path
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "a.py").write_text("def f():\n    return g()\n\ndef g():\n    return 1\n")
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
