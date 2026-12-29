"""The indexing pipeline: what ends up in the graph, and what re-indexing costs."""

from __future__ import annotations

import os
import sys

import pytest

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
            '    """Entry point."""\n    return login(request["name"], "")\n', encoding="utf-8"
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
        path.write_text(path.read_text(encoding="utf-8") + '\n\ndef health():\n    """Liveness probe."""\n    return "ok"\n', encoding="utf-8")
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
        path.write_text(path.read_text(encoding="utf-8").replace(
            'return f"admin:{self.name}"', 'return f"ADMIN:{self.name}"'), encoding="utf-8")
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
            path.write_text(content, encoding="utf-8")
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

        return sorted(p.relative_to(repo).as_posix() for p in iter_source_files(repo))

    @staticmethod
    def _write(repo, *paths):
        for path in paths:
            target = repo / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("def f():\n    return 1\n", encoding="utf-8")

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

    def test_configured_exclude_globs_skip_and_prune_files(self, tmp_path, monkeypatch):
        from repo_insight.config import set_value, shared_config_path
        from repo_insight.store import GraphStore

        monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
        repo = tmp_path / "repo"
        self._write(repo, "src/app.py", "benchmarks/run.py", "benchmarks/agent/mini.py",
                    "examples/demo.py", "src/gen/api.pb.py")
        with GraphStore.open(repo) as store:
            index_repository(repo, store)
            assert store.get_node("benchmarks.run.f") is not None

            set_value(shared_config_path(repo), "index.exclude",
                      ["benchmarks/**", "examples", "*.pb.py"])
            assert self._names(repo) == ["src/app.py"]
            report = index_repository(repo, store)
            assert report.files_removed == 4
            assert store.get_node("benchmarks.run.f") is None
            assert store.get_node("src.app.f") is not None


    def test_exclude_globs(self):
        from repo_insight.parse import compile_excludes
        cases = {
            "benchmarks/**": (["benchmarks/a.py", "benchmarks/x/y.py"], ["src/benchmarks/a.py", "benchmarks2/a.py"]),
            "examples": (["examples/a.py", "examples"], ["src/examples/a.py", "examples_x.py"]),
            "docs/": (["docs/conf.py"], ["src/docs/conf.py"]),
            "./tools/*.py": (["tools/gen.py"], ["tools/sub/gen.py"]),
            "*.pb.py": (["a.pb.py", "src/gen/api.pb.py"], ["src/pb.py/a.py", "apb.py"]),
            "src/**/gen_*.py": (["src/gen_a.py", "src/x/y/gen_b.py"], ["gen_a.py", "src/x/a_gen.py"]),
            "**/vendor/**": (["vendor/a.js", "web/vendor/x/a.js"], ["web/vendors/a.js"]),
            "**/a/*/b/**/c.py": (["a/x/b/c.py", "z/a/a/x/b/q/c.py"], ["a/b/c.py"]),
            "pages/[id].ts?": (["pages/[id].tsx"], ["pages/i.tsx"]),
        }
        for pattern, (out, kept) in cases.items():
            excluded = compile_excludes([pattern])
            assert [p for p in out if not excluded(p)] == [], pattern
            assert [p for p in kept if excluded(p)] == [], pattern
        assert not compile_excludes(["", "  ", "/"])("a.py")

    def test_a_hostile_exclude_pattern_cannot_stall_the_index(self):
        """A cloned repository may set index.exclude: as one regular expression, `*a*a…b`
        against a long name backtracked for hours."""
        import time

        from repo_insight.config import shared_key_allowed
        from repo_insight.parse import compile_excludes
        patterns = ["*a" * 90 + "b", "**/" * 60 + "b", "**a" * 60 + "b", "a/" + "**/a/" * 38 + "b", "?*" * 90 + "b"]
        assert shared_key_allowed("index.exclude", patterns)
        excluded = compile_excludes(patterns)
        started = time.perf_counter()
        assert not excluded("a" * 250 + ".py")
        assert not excluded("/".join(["a"] * 400) + "/a.py")
        assert time.perf_counter() - started < 2


class TestParallelParsing:
    def test_a_parallel_index_matches_a_serial_one(self, tmp_path, monkeypatch):
        from repo_insight import indexer
        from repo_insight.store import GraphStore
        files = {f"pkg/m{i}.py": f"from pkg.m{(i + 1) % 80} import f{(i + 1) % 80}\\n"
                                 f"def f{i}():\\n    return f{(i + 1) % 80}()\\n" for i in range(80)}
        files["pkg/__init__.py"] = ""
        maps = []
        for workers in ("1", "4"):
            repo = tmp_path / f"w{workers}"
            for rel, text in files.items():
                (repo / rel).parent.mkdir(parents=True, exist_ok=True)
                (repo / rel).write_text(text, encoding="utf-8")
            monkeypatch.setenv("REPO_INSIGHT_WORKERS", workers)
            with GraphStore.open(repo) as store:
                report = indexer.index_repository(repo, store)
                edges = sorted(tuple(r) for r in store.conn.execute(
                    "SELECT src, dst, kind FROM edges"))
            assert report.files_parsed == 81 and not report.parse_errors
            maps.append(edges)
        assert maps[0] == maps[1] and len(maps[0]) > 160

    def test_a_worker_that_crashes_costs_time_not_files(self, tmp_path, monkeypatch):
        from repo_insight import indexer
        monkeypatch.setenv("REPO_INSIGHT_WORKERS", "4")
        # Every worker dies at once: all files are still parsed, once each, in order.
        monkeypatch.setattr(indexer, "WORKER_COMMAND", [sys.executable, "-c", "import sys; sys.exit(3)"])
        for i in range(70):
            (tmp_path / f"m{i}.py").write_text(f"def f{i}():\n    return {i}\n", encoding="utf-8")
        files = [(f"m{i}.py", tmp_path / f"m{i}.py") for i in range(70)]
        results = list(indexer._parse_all(files, tmp_path))
        assert [rel for rel, _, _ in results] == [rel for rel, _ in files]
        assert all(pf is not None and pf.functions for _, pf, _ in results)

    def test_workers_do_not_rerun_the_callers_script(self, tmp_path):
        # A script with no __main__ guard that indexes: workers must not run it again.
        import subprocess
        repo = tmp_path / "repo"
        for i in range(80):
            (repo / f"m{i}.py").parent.mkdir(parents=True, exist_ok=True)
            (repo / f"m{i}.py").write_text(f"def f{i}():\n    return {i}\n", encoding="utf-8")
        marker = tmp_path / "runs.txt"
        script = tmp_path / "unguarded.py"
        script.write_text(
            "from repo_insight.indexer import index_repository\n"
            f"open({str(marker)!r}, 'a').write('run\\n')\n"
            f"index_repository({str(repo)!r})\n", encoding="utf-8")
        env = {**os.environ, "REPO_INSIGHT_WORKERS": "4", "REPO_INSIGHT_EMBED_BACKEND": "none"}
        subprocess.run([sys.executable, str(script)], check=True, env=env, timeout=120)
        assert marker.read_text(encoding="utf-8").count("run") == 1


def test_search_rows_match_the_nodes_after_an_index(tmp_path):
    # Written once at the end (deferred), they must still carry the docstring
    # summary and the step list that were set after the node itself.
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "a.py").write_text(
        'def checkout(cart):\n    """Charge the basket and send a receipt."""\n'
        '    if cart:\n        pay(cart)\n    return send(cart)\n\n'
        'def pay(cart):\n    return 1\n\ndef send(cart):\n    return 2\n', encoding="utf-8")
    with GraphStore.open(tmp_path) as store:
        index_repository(tmp_path, store)
        rows = store.conn.execute(
            "SELECT n.id, n.summary, n.flow_summary, f.summary AS fs, f.flow AS ff FROM nodes n "
            "JOIN nodes_fts f ON f.rowid = n.rowid").fetchall()
        assert len(rows) == store.conn.execute("SELECT count(*) FROM nodes").fetchone()[0]
        for row in rows:
            assert (row["summary"] or "") == row["fs"] and (row["flow_summary"] or "") == row["ff"]
        checkout = next(row for row in rows if row["id"] == "pkg.a.checkout")
        assert checkout["fs"].startswith("Charge the basket") and "pay" in checkout["ff"]
        hits = store.conn.execute("SELECT node_id FROM nodes_fts WHERE nodes_fts MATCH 'receipt'").fetchall()
        assert [hit[0] for hit in hits] == ["pkg.a.checkout"]


class TestStoredReexports:
    """An incremental index must give the graph a fresh index gives, without
    re-reading every package __init__.py."""

    FILES = {
        "shop/__init__.py": "from shop.fields import *\nfrom shop.money import to_cents\n",
        "shop/fields.py": "class CharField:\n    def clean(self):\n        return 1\n",
        "shop/money.py": "def to_cents(value):\n    return int(value * 100)\n",
        "app/__init__.py": "",
        "app/views.py": ("import shop\n\ndef render():\n    shop.CharField().clean()\n"
                         "    return shop.to_cents(1)\n"),
    }

    def _write(self, root, files):
        for rel, text in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8")

    def _graph(self, root):
        with GraphStore.open(root) as store:
            return sorted(tuple(r) for r in store.conn.execute(
                "SELECT src, dst, kind, external FROM edges WHERE kind IN ('CALLS', 'IMPORTS', 'REFERS')"))

    def _fresh(self, tmp_path, files, name):
        root = tmp_path / name
        self._write(root, files)
        index_repository(root)
        return self._graph(root)

    def test_edits_give_the_graph_a_fresh_index_gives(self, tmp_path):
        repo = tmp_path / "live"
        files = dict(self.FILES)
        self._write(repo, files)
        index_repository(repo)

        # 1. A caller of re-exported names changes; the packages do not.
        files["app/views.py"] = files["app/views.py"].replace("to_cents(1)", "to_cents(2)")
        self._write(repo, {"app/views.py": files["app/views.py"]})
        report = index_repository(repo)
        assert report.files_parsed == 1                     # no __init__.py re-read
        assert self._graph(repo) == self._fresh(tmp_path, files, "fresh1")
        assert ("app.views.render", "shop.fields.CharField", "CALLS", 0) in self._graph(repo)
        assert ("app.views.render", "shop.money.to_cents", "CALLS", 0) in self._graph(repo)

        # 2. A star-imported module gains a class; a caller uses it.
        files["shop/fields.py"] += "\nclass DateField:\n    pass\n"
        files["app/views.py"] += "\ndef date():\n    return shop.DateField()\n"
        self._write(repo, {k: files[k] for k in ("shop/fields.py", "app/views.py")})
        report = index_repository(repo)
        assert report.files_parsed == 3                     # + shop/__init__.py, which stars it
        assert ("app.views.date", "shop.fields.DateField", "CALLS", 0) in self._graph(repo)
        assert self._graph(repo) == self._fresh(tmp_path, files, "fresh2")


class TestSkippingWholeRepoPasses:
    FILES = {
        "pyproject.toml": '[project]\nname = "shop"\n[project.scripts]\nshop = "shop.cli:main"\n',
        "shop/__init__.py": "",
        "shop/cli.py": "from shop.pricing import total\n\ndef main():\n    return total([1, 2])\n",
        "shop/pricing.py": "def total(prices):\n    return sum(prices)\n\ndef tax(value):\n    return value\n",
        "shop/tool.py": "def run():\n    return 1\n",
        # A class inside a function: its recorded parent is not a node, so the
        # hierarchy adopts it (the skip must leave the same).
        "shop/nested.py": "def make():\n    class Local:\n        def go(self):\n            return 1\n    return Local\n",
    }

    def _derived(self, root):
        with GraphStore.open(root) as store:
            return [sorted(tuple(r) for r in store.conn.execute(q)) for q in (
                "SELECT node_id, parent, origin, role FROM reading_tree",
                "SELECT node_id, direction, kind, target FROM boundaries",
                "SELECT src, dst, kind FROM edges WHERE kind IN ('CONTAINS', 'DEPENDS_ON')",
                "SELECT id, parent, depth, child_count, summary, summary_source FROM nodes")]

    def _fresh(self, tmp_path, files, name):
        root = tmp_path / name
        for rel, text in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8")
        index_repository(root)
        return self._derived(root)

    def test_a_body_edit_skips_them_and_changes_nothing_they_hold(self, tmp_path):
        files = dict(self.FILES)
        repo = tmp_path / "live"
        for rel, text in files.items():
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_text(text, encoding="utf-8")
        index_repository(repo)

        # Calls nothing new (a new call, even to a builtin, is structure: exits are made of them).
        files["shop/pricing.py"] = files["shop/pricing.py"].replace("sum(prices)", "sum(prices) * 1")
        (repo / "shop/pricing.py").write_text(files["shop/pricing.py"], encoding="utf-8")
        report = index_repository(repo)
        assert not report.structure_changed and "hierarchy" not in report.stage_seconds
        assert self._derived(repo) == self._fresh(tmp_path, files, "fresh1")

        files["shop/nested.py"] += "# a comment\n"
        (repo / "shop/nested.py").write_text(files["shop/nested.py"], encoding="utf-8")
        report = index_repository(repo)
        assert not report.structure_changed
        assert self._derived(repo) == self._fresh(tmp_path, files, "fresh1b")

        # A new call changes the structure: the passes run, and the tree shows it.
        files["shop/pricing.py"] = files["shop/pricing.py"].replace(
            "return sum(prices) * 1", "return tax(sum(prices) * 1)")
        (repo / "shop/pricing.py").write_text(files["shop/pricing.py"], encoding="utf-8")
        report = index_repository(repo)
        assert report.structure_changed
        assert self._derived(repo) == self._fresh(tmp_path, files, "fresh2")

        # A `__main__` guard is structure too: it makes an entry point.
        files["shop/tool.py"] += '\nif __name__ == "__main__":\n    run()\n'
        (repo / "shop/tool.py").write_text(files["shop/tool.py"], encoding="utf-8")
        report = index_repository(repo)
        assert report.structure_changed
        with GraphStore.open(repo) as store:
            assert store.conn.execute("SELECT 1 FROM boundaries WHERE node_id = 'shop.tool.run' "
                                      "AND kind = 'script'").fetchone()
        assert self._derived(repo) == self._fresh(tmp_path, files, "fresh3")


def test_a_file_the_parser_fails_on_costs_only_itself(tmp_path, monkeypatch):
    from repo_insight import parse
    from repo_insight.languages.python import PythonAdapter
    (tmp_path / "good.py").write_text("def fine(): return 1\n")
    (tmp_path / "odd.py").write_text("def strange(): return 1\n")
    real = PythonAdapter.parse_file

    def failing(self, path, content, parser=None):
        if str(path) == "odd.py":
            raise AttributeError("a line nobody thought of")
        return real(self, path, content, parser)

    monkeypatch.setattr(PythonAdapter, "parse_file", failing)
    with pytest.raises(AttributeError):                     # the tests are strict (conftest.py)
        parse.parse_source(b"", "odd.py")
    monkeypatch.delenv("REPO_INSIGHT_STRICT")
    report = index_repository(tmp_path, rebuild=True)
    assert [line.split(":")[0] for line in report.parse_errors] == ["odd.py"]
    with GraphStore.open(tmp_path) as store:
        assert store.get_node("good.fine") is not None
