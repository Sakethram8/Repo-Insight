"""The repo and directory levels, and walking the map from the top."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from repo_insight.hierarchy import REPO_ID, build_hierarchy
from repo_insight.indexer import index_repository
from repo_insight.mcp import dispatch
from repo_insight.mcp.service import RepoInsightService
from repo_insight.search import Searcher
from repo_insight.store import GraphStore
from tests.test_search import BagOfWordsBackend


@pytest.fixture
def service(indexed, sample_repo):
    return RepoInsightService(sample_repo, store=indexed)


def browse(service, path=None, **kwargs):
    arguments = {"path": path, **kwargs} if path is not None else kwargs
    return dispatch("browse", arguments, service)


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


class TestTree:
    def test_repo_and_folders_sit_above_modules(self, indexed):
        repo = indexed.get_node(REPO_ID)
        assert repo.kind == "repo" and repo.name == "sample" and repo.depth == 0
        app = indexed.get_node("dir:app")
        assert (app.kind, app.parent, app.depth, app.file_path) == ("directory", REPO_ID, 1, "app")
        assert indexed.get_node("app.auth").parent == "dir:app"

    def test_depth_follows_containment_all_the_way_down(self, indexed):
        depths = {node_id: indexed.get_node(node_id).depth for node_id in
                  ("app.auth", "app.auth.login", "app.models.User", "app.models.User.display")}
        assert depths == {"app.auth": 2, "app.auth.login": 3,
                          "app.models.User": 3, "app.models.User.display": 4}

    def test_child_counts(self, indexed):
        assert indexed.get_node(REPO_ID).child_count == 2          # app, tests
        assert indexed.get_node("dir:app").child_count == 7        # the seven app modules

    def test_every_node_is_reachable_from_the_root(self, indexed):
        unreachable = indexed.conn.execute(
            "SELECT id FROM nodes WHERE id <> ? AND depth = 0", (REPO_ID,)).fetchall()
        assert unreachable == []

    def test_a_folder_holding_only_one_subfolder_is_folded_into_it(self, tmp_path):
        repo = write(tmp_path / "proj", {
            "src/pkg/__init__.py": "",
            "src/pkg/core.py": "def run():\n    pass\n",
            "src/pkg/io/files.py": "def read():\n    pass\n",
            "setup.py": "x = 1\n",
        })
        with GraphStore.open(repo) as store:
            index_repository(repo, store)
            assert store.get_node("dir:src") is None
            folded = store.get_node("dir:src/pkg")
            assert (folded.name, folded.parent) == ("src/pkg", REPO_ID)
            assert store.get_node("dir:src/pkg/io").name == "io"
            root_kids = {e.dst for e in store.edges_from(REPO_ID, ["CONTAINS"])}
            assert root_kids == {"dir:src/pkg", "setup"}

    def test_a_symbol_with_a_misnamed_parent_is_adopted_by_its_module(self, tmp_path):
        repo = write(tmp_path / "proj", {"pkg/case.py": '''
class Outer:
    def method(self):
        class Inner:
            def deep(self):
                pass
        return Inner
'''})
        with GraphStore.open(repo) as store:
            index_repository(repo, store)
            unreachable = store.conn.execute(
                "SELECT id FROM nodes WHERE id <> ? AND depth = 0", (REPO_ID,)).fetchall()
            assert unreachable == []


class TestDependsOn:
    def test_tests_depend_on_the_app(self, indexed):
        edges = indexed.edges_from("dir:tests", ["DEPENDS_ON"])
        assert [(e.dst, e.count > 0) for e in edges] == [("dir:app", True)]

    def test_counted_where_the_paths_diverge(self, tmp_path):
        repo = write(tmp_path / "proj", {
            "lib/a/one.py": "def helper():\n    pass\n",
            "lib/b/two.py": "from lib.a.one import helper\n\ndef use():\n    helper()\n",
            "app/main.py": "from lib.b.two import use\n\ndef main():\n    use()\n",
        })
        with GraphStore.open(repo) as store:
            index_repository(repo, store)
            pairs = {(e.src, e.dst) for e in store.all_edges(["DEPENDS_ON"])}
            assert pairs == {("dir:lib/b", "dir:lib/a"), ("dir:app", "dir:lib")}


class TestSummaries:
    def test_folders_and_undocumented_modules_get_a_heuristic_summary(self, indexed):
        app = indexed.get_node("dir:app")
        assert app.summary_source == "heuristic" and "7 modules" in app.summary
        auth = indexed.get_node("app.auth")
        assert auth.summary_source == "heuristic" and "login" in auth.summary
        repo = indexed.get_node(REPO_ID)
        assert "source files" in repo.summary and "most used" in repo.summary

    def test_a_docstring_beats_the_heuristic(self, indexed):
        config = indexed.get_node("app.config")
        assert (config.summary, config.summary_source) == ("Runtime configuration", "docstring")

    def test_a_written_folder_summary_stands_until_its_contents_change(self, indexed, sample_repo):
        app = indexed.get_node("dir:app")
        indexed.set_summary("dir:app", "The application", source="agent", body_hash=app.body_hash)
        indexed.commit()

        (sample_repo / "tests" / "test_login.py").write_text(
            (sample_repo / "tests" / "test_login.py").read_text(encoding="utf-8") + "\n# touched\n", encoding="utf-8")
        index_repository(sample_repo, indexed)
        assert indexed.get_node("dir:app").summary == "The application"

        (sample_repo / "app" / "auth.py").write_text(
            (sample_repo / "app" / "auth.py").read_text(encoding="utf-8") + "\n\ndef rotate_keys():\n    pass\n", encoding="utf-8")
        index_repository(sample_repo, indexed)
        app = indexed.get_node("dir:app")
        assert app.summary_source == "heuristic"

    def test_heuristic_summaries_are_searchable(self, indexed):
        hits = {node_id for node_id, _ in indexed.search_lexical("modules")}
        assert "dir:app" in hits


class TestIncremental:
    def test_a_removed_folder_leaves_nothing_behind(self, indexed, sample_repo):
        (sample_repo / "tests" / "test_login.py").unlink()
        index_repository(sample_repo, indexed)
        assert indexed.get_node("dir:tests") is None
        dangling = indexed.conn.execute(
            "SELECT src, dst FROM edges WHERE kind IN ('CONTAINS', 'DEPENDS_ON') "
            "AND (src NOT IN (SELECT id FROM nodes) OR dst NOT IN (SELECT id FROM nodes))"
        ).fetchall()
        assert dangling == []

    def test_a_new_folder_appears(self, indexed, sample_repo):
        write(sample_repo, {"app/jobs/cleanup.py": "def purge():\n    pass\n"})
        index_repository(sample_repo, indexed)
        assert indexed.get_node("dir:app/jobs").parent == "dir:app"
        assert indexed.get_node("app.jobs.cleanup.purge").depth == 4


class TestMigration:
    def test_a_v3_index_gains_the_hierarchy_and_keeps_its_summaries(self, sample_repo):
        with GraphStore.open(sample_repo) as store:
            index_repository(sample_repo, store)
            Searcher(store, backend=BagOfWordsBackend()).embed_missing()
            store.set_summary("app.db.query", "Runs SQL", source="llm", model="m")
            store.commit()
            vectors = store.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            db_path = store.db_path

        # Turn it back into a v3 index: no hierarchy, no new columns.
        conn = sqlite3.connect(db_path)
        conn.execute("DELETE FROM nodes WHERE kind IN ('repo', 'directory')")
        conn.execute("DELETE FROM edges WHERE kind = 'DEPENDS_ON' OR "
                     "(kind = 'CONTAINS' AND (src = '<repo>' OR src LIKE 'dir:%'))")
        conn.execute("UPDATE nodes SET parent = NULL WHERE kind = 'module'")
        conn.execute("ALTER TABLE nodes DROP COLUMN depth")
        conn.execute("ALTER TABLE nodes DROP COLUMN child_count")
        conn.execute("UPDATE meta SET value = '3' WHERE key = 'schema_version'")
        conn.commit()
        conn.close()

        with GraphStore.open_existing(sample_repo) as store:
            from repo_insight.store import SCHEMA_VERSION
            assert store.get_meta("schema_version") == SCHEMA_VERSION
            assert store.get_node("dir:app").parent == REPO_ID
            assert store.get_node("app.auth.login").depth == 3
            query = store.get_node("app.db.query")
            assert (query.summary, query.summary_source) == ("Runs SQL", "llm")
            kept = store.conn.execute(
                "SELECT COUNT(*) FROM embeddings WHERE node_id NOT LIKE 'dir:%' "
                "AND node_id <> '<repo>'").fetchone()[0]
            assert kept == vectors - 2          # every vector outside the two folders survives

    def test_an_unknown_old_version_still_asks_for_a_rebuild(self, indexed, sample_repo):
        indexed.set_meta("schema_version", "1")
        indexed.commit()
        from repo_insight.store import StoreError
        with pytest.raises(StoreError, match="--rebuild"):
            GraphStore.open_existing(sample_repo)


class TestBrowse:
    def test_the_root_lists_top_level_folders_with_summaries(self, service):
        result = browse(service)
        assert result["kind"] == "repo" and result["breadcrumb"] == "sample"
        kids = {kid["fqn"]: kid for kid in result["children"]}
        assert set(kids) == {"dir:app", "dir:tests"}
        assert kids["dir:app"]["children"] == 7 and kids["dir:app"]["summary"]

    def test_a_folder_lists_its_modules_and_dependencies(self, service):
        result = browse(service, "tests")
        assert result["fqn"] == "dir:tests" and result["file"] == "tests/"
        assert [kid["fqn"] for kid in result["children"]] == ["tests.test_login"]
        assert result["depends_on"][0]["fqn"] == "dir:app" and result["depends_on"][0]["weight"]
        assert browse(service, "app/")["used_by"][0]["fqn"] == "dir:tests"

    @pytest.mark.parametrize("path", ["app/", "./app", "dir:app"])
    def test_folder_path_spellings(self, service, path):
        assert browse(service, path)["fqn"] == "dir:app"

    def test_an_exact_node_id_beats_a_same_named_folder(self, service):
        # `app` is the package module (app/__init__.py); following fqns must never loop
        assert browse(service, "app")["fqn"] == "app"
        assert browse(service, "tests")["fqn"] == "dir:tests"      # no module has that id

    def test_absolute_paths_file_paths_and_names(self, service, sample_repo):
        assert browse(service, str(sample_repo / "app"))["fqn"] == "dir:app"
        assert browse(service, "app/models.py")["fqn"] == "app.models"
        assert browse(service, "app.models")["fqn"] == "app.models"
        user = browse(service, "User")
        assert user["fqn"] == "app.models.User"
        assert user["breadcrumb"] == "sample › app › models › User"
        assert [kid["name"] for kid in user["children"]] == ["__init__", "display"]

    def test_a_module_lists_symbols_in_source_order_and_its_imports(self, service):
        result = browse(service, "app/auth.py")
        assert [kid["name"] for kid in result["children"]] == ["login", "logout"]
        assert result["children"][0]["signature"] == "login(name, password) -> User"
        assert "app.db" in {link["fqn"] for link in result["depends_on"]}

    def test_limit_reports_what_was_left_out(self, service):
        result = browse(service, "app/", limit=2)
        assert len(result["children"]) == 2 and result["more_children"] == 5

    def test_an_unknown_path_suggests_search(self, service):
        assert "error" in browse(service, "nowhere/at/all")

    def test_walking_down_from_the_root_reaches_every_node(self, service, indexed):
        seen, frontier = set(), [None]
        while frontier:
            path = frontier.pop()
            result = browse(service, path, limit=1000)
            seen.add(result["fqn"])
            frontier.extend(kid["fqn"] for kid in result["children"] if kid["fqn"] not in seen)
        every = {node.id for node in indexed.iter_nodes()}
        assert seen == every

    def test_results_are_json(self, service):
        json.dumps(browse(service, "app/"))


class TestNodeAndSearch:
    def test_get_node_shows_where_a_symbol_lives(self, service):
        result = dispatch("get_node", {"fqn": "app.models.User"}, service)
        assert result["parent"] == "app.models"
        assert result["breadcrumb"] == "sample › app › models › User"
        assert result["children"]["count"] == 2

    def test_get_node_on_a_folder(self, service):
        result = dispatch("get_node", {"fqn": "dir:app"}, service)
        assert result["kind"] == "directory" and result["file"] == "app/"

    def test_search_results_are_compact(self, service):
        # Every answer goes to the model: the fqn says where it lives, so no breadcrumb,
        # and scores or match labels are left out. get_node keeps the breadcrumb.
        first = dispatch("search_code", {"query": "authenticate"}, service)["results"][0]
        assert first["fqn"] == "app.auth.login" and first["file"].startswith("app/auth.py:")
        assert not {"breadcrumb", "score", "matched", "distance"} & set(first)
        assert dispatch("get_node", {"fqn": "app.auth.login"}, service)["breadcrumb"] == "sample › app › auth › login"

    def test_search_can_be_scoped_to_a_folder_or_file(self, indexed, sample_repo):
        searcher = Searcher(indexed, backend=BagOfWordsBackend())
        searcher.embed_missing()
        service = RepoInsightService(sample_repo, store=indexed)
        service._searcher = searcher
        everywhere = dispatch("search_code", {"query": "user", "limit": 50,
                                              "include_tests": True}, service)["results"]
        assert any(not hit["fqn"].startswith("app.models") for hit in everywhere)
        scoped = dispatch("search_code", {"query": "user", "scope": "app/models.py",
                                          "limit": 50}, service)
        assert scoped["scope"] == "app.models" and scoped["results"]
        assert all(hit["fqn"].startswith("app.models") for hit in scoped["results"])

    def test_search_can_find_folders(self, indexed, sample_repo):
        searcher = Searcher(indexed, backend=BagOfWordsBackend())
        searcher.embed_missing()
        hits = searcher.search("modules auth db", kind="directory")
        assert [hit.node.id for hit in hits][:1] == ["dir:app"]

    def test_the_repo_root_is_never_a_search_result(self, indexed):
        hits = Searcher(indexed, load_vectors=False).search("source files most used", k=50)
        assert REPO_ID not in {hit.node.id for hit in hits}

    def test_hierarchy_rebuild_is_idempotent(self, indexed, sample_repo):
        before = indexed.conn.execute(
            "SELECT id, parent, depth, child_count, summary FROM nodes ORDER BY id").fetchall()
        report = build_hierarchy(indexed, sample_repo)
        after = indexed.conn.execute(
            "SELECT id, parent, depth, child_count, summary FROM nodes ORDER BY id").fetchall()
        assert [tuple(r) for r in before] == [tuple(r) for r in after]
        assert report.heuristic_summaries == 0
