"""The indexing pipeline: what ends up in the graph, and what re-indexing costs."""

from __future__ import annotations

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore


class TestFirstIndex:
    def test_functions_classes_and_modules_all_become_nodes(self, indexed):
        kinds = indexed.stats()["node_kinds"]
        assert kinds["function"] > 5 and kinds["class"] >= 3 and kinds["module"] >= 7

    def test_node_ids_are_canonical_fqns(self, indexed):
        assert indexed.get_node("app.auth.login") is not None
        assert indexed.get_node("app.models.User.display") is not None

    def test_reexports_resolve_to_the_defining_module(self, indexed):
        # app/__init__.py does `from app.models import User`, so the canonical
        # id stays app.models.User rather than app.User.
        assert indexed.get_node("app.User") is None
        assert indexed.get_node("app.models.User") is not None

    def test_call_edges_link_real_nodes(self, indexed):
        targets = {e.dst for e in indexed.edges_from("app.auth.login") if e.kind == "CALLS"}
        assert "app.db.query" in targets

    def test_inheritance_is_captured(self, indexed):
        edges = [e for e in indexed.edges_from("app.models.AdminUser") if e.kind == "INHERITS"]
        assert [e.dst for e in edges] == ["app.models.User"]

    def test_test_files_are_marked(self, indexed):
        assert indexed.get_node("tests.test_login.test_login_returns_user").is_test

    def test_docstring_summaries_are_applied_during_indexing(self, indexed):
        node = indexed.get_node("app.db.query")
        assert node.summary == "Run a statement and return its rows"
        assert node.summary_source == "docstring"

    def test_fingerprints_capture_structure(self, indexed):
        fingerprint = indexed.get_node("app.auth.login").fingerprint
        assert "login(name, password)" in fingerprint
        assert "raises: AuthError" in fingerprint
        assert "callers:" in fingerprint

    def test_fan_in_counts_callers(self, indexed):
        assert indexed.get_node("app.db.query").fan_in >= 1


class TestIncremental:
    def test_unchanged_files_are_not_reparsed(self, sample_repo):
        store = GraphStore.open(sample_repo)
        index_repository(sample_repo, store)
        report = index_repository(sample_repo, store)
        assert report.files_parsed == 0
        assert report.files_unchanged > 5

    def test_editing_one_file_reparses_only_what_it_must(self, sample_repo):
        store = GraphStore.open(sample_repo)
        index_repository(sample_repo, store)
        (sample_repo / "app" / "api.py").write_text(
            "from app.auth import login\n\n\ndef handler(request):\n"
            '    """Entry point."""\n    return login(request["name"], "")\n'
        )
        report = index_repository(sample_repo, store)
        # api.py plus the barrel file that decides canonical names
        assert report.files_parsed <= 2
        assert store.get_node("app.api.handler") is not None

    def test_deleting_a_file_removes_its_nodes(self, sample_repo):
        store = GraphStore.open(sample_repo)
        index_repository(sample_repo, store)
        (sample_repo / "app" / "api.py").unlink()
        report = index_repository(sample_repo, store)
        assert report.files_removed == 1
        assert store.get_node("app.api.handler") is None

    def test_a_new_function_appears_without_a_rebuild(self, sample_repo):
        store = GraphStore.open(sample_repo)
        index_repository(sample_repo, store)
        path = sample_repo / "app" / "api.py"
        path.write_text(path.read_text() + '\n\ndef health():\n    """Liveness probe."""\n    return "ok"\n')
        index_repository(sample_repo, store)
        assert store.get_node("app.api.health") is not None

    def test_summaries_of_untouched_neighbours_survive_an_edit(self, sample_repo):
        # Reparsing a file deletes and reinserts every node in it. Summaries are
        # the expensive part of the map, so only the edited function may lose one.
        store = GraphStore.open(sample_repo)
        index_repository(sample_repo, store)
        store.set_summary("app.models.User.__init__", "Stores the display name",
                          "llm", "test-model")
        store.set_summary("app.models.AdminUser.display", "Prefixes admin:",
                          "llm", "test-model")

        path = sample_repo / "app" / "models.py"
        path.write_text(path.read_text().replace(
            'return f"admin:{self.name}"', 'return f"ADMIN:{self.name}"'))
        index_repository(sample_repo, store)

        assert store.get_node("app.models.User.__init__").summary == "Stores the display name"
        assert store.get_node("app.models.AdminUser.display").summary is None

    def test_rebuild_starts_from_an_empty_graph(self, sample_repo):
        store = GraphStore.open(sample_repo)
        index_repository(sample_repo, store)
        (sample_repo / "app" / "api.py").unlink()
        report = index_repository(sample_repo, store, rebuild=True)
        assert report.files_unchanged == 0
        assert store.get_node("app.api.handler") is None


class TestExternalReferences:
    def test_calls_outside_the_repo_are_marked_external(self, indexed):
        external = [e for e in indexed.all_edges(["CALLS"]) if e.external]
        assert external, "expected at least one call to something outside the repo"
        assert all(indexed.get_node(e.dst) is None for e in external)

    def test_external_targets_do_not_become_nodes(self, indexed):
        for node in indexed.iter_nodes():
            if node.kind == "repo":             # the root has no single file by design
                continue
            assert node.file_path, f"{node.id} has no file — it is not real code"


class TestSourceLayouts:
    """A src/ layout must produce importable FQNs, not path-shaped ones."""

    def _write(self, root, files):
        for rel, content in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        return root

    def test_src_prefix_is_not_part_of_the_fqn(self, tmp_path):
        self._write(tmp_path, {
            "src/pkg/__init__.py": "",
            "src/pkg/core.py": "def run():\n    return 1\n",
        })
        store = GraphStore.open(tmp_path)
        index_repository(tmp_path, store)
        assert store.get_node("pkg.core.run") is not None
        assert store.get_node("src.pkg.core.run") is None
        store.close()

    def test_relative_imports_still_resolve_across_the_source_root(self, tmp_path):
        self._write(tmp_path, {
            "src/pkg/__init__.py": "",
            "src/pkg/core.py": "def run():\n    return 1\n",
            "src/pkg/api.py": "from .core import run\n\n\ndef handler():\n    return run()\n",
        })
        store = GraphStore.open(tmp_path)
        index_repository(tmp_path, store)
        calls = [e for e in store.edges_from("pkg.api.handler") if e.kind == "CALLS"]
        assert [(e.dst, e.external) for e in calls] == [("pkg.core.run", False)]
        store.close()

    def test_a_flat_layout_is_unaffected(self, tmp_path):
        self._write(tmp_path, {
            "pkg/__init__.py": "",
            "pkg/core.py": "def run():\n    return 1\n",
        })
        store = GraphStore.open(tmp_path)
        index_repository(tmp_path, store)
        assert store.get_node("pkg.core.run") is not None
        store.close()

    def test_a_non_package_directory_keeps_its_path_identity(self, tmp_path):
        # scripts/ has no __init__.py, so nothing is trimmed — otherwise
        # scripts/tool.py and jobs/tool.py would collide on one node id.
        self._write(tmp_path, {
            "scripts/tool.py": "def run():\n    return 1\n",
            "jobs/tool.py": "def run():\n    return 2\n",
        })
        store = GraphStore.open(tmp_path)
        index_repository(tmp_path, store)
        assert store.get_node("scripts.tool.run") is not None
        assert store.get_node("jobs.tool.run") is not None
        store.close()


class TestWhichFoldersAreLeftOut:
    """Found on Django: a blanket skip of every `migrations` folder removed the
    whole migration framework (django/db/migrations) from the map, silently."""

    @staticmethod
    def _names(repo):
        from repo_insight.parse import iter_source_files

        return sorted(str(p.relative_to(repo)) for p in iter_source_files(repo))

    @staticmethod
    def _write(repo, *paths):
        for path in paths:
            target = repo / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("def f():\n    return 1\n")

    def test_a_migrations_package_is_source_but_generated_migrations_are_not(self, tmp_path):
        self._write(tmp_path, "framework/migrations/executor.py", "framework/migrations/operations/models.py",
                    "app/migrations/0001_initial.py", "app/migrations/0002_add_field.py", "app/models.py")
        assert self._names(tmp_path) == ["app/models.py", "framework/migrations/executor.py",
                                         "framework/migrations/operations/models.py"]

    def test_a_tracked_package_named_like_build_output_is_indexed(self, tmp_path):
        import shutil
        import subprocess

        if not shutil.which("git"):
            pytest.skip("git not available")
        self._write(tmp_path, "src/build/env.py", "coverage/control.py", "dist/leftover.py",
                    "node_modules/pkg/index.js", "app.py")
        subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
        subprocess.run(["git", "-C", str(tmp_path), "add", "src", "coverage", "app.py", "node_modules"], check=True)
        # Tracked: the project says these are its own. `dist/` is untracked, so it is
        # taken for build output; node_modules is never first-party, tracked or not.
        assert self._names(tmp_path) == ["app.py", "coverage/control.py", "src/build/env.py"]

    def test_without_git_the_usual_build_folders_are_left_out(self, tmp_path):
        self._write(tmp_path, "build/lib/app.py", "dist/app.py", "venv/lib/x.py", "app.py")
        assert self._names(tmp_path) == ["app.py"]
