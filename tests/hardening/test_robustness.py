"""Robustness: hostile or merely unlucky input must cost one file, never the run."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import anyio
import pytest

from repo_insight.indexer import index_repository
from repo_insight.mcp.workspace import Workspace
from repo_insight.store import GraphStore

OK = "def fine():\n    return 1\n"


def index(root: Path, files: dict[str, bytes | str]):
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
    (root / "ok.py").write_text(OK, encoding="utf-8")
    store = GraphStore.open(root)
    return store, index_repository(root, store)


class TestDeepNesting:
    """Generated and minified code nests thousands deep. It used to raise
    RecursionError and end the whole index run."""

    @pytest.mark.parametrize("name,source", [
        ("calls.py", "def f(x):\n    return " + "g(" * 3000 + "x" + ")" * 3000 + "\n"),
        ("lists.py", "def f():\n    return 1\nx = " + "[" * 5000 + "]" * 5000 + "\n"),
        ("calls.js", "function f(x){ return " + "g(" * 3000 + "x" + ")" * 3000 + "; }\n"),
        ("arrows.ts", "export const f = () => " + "(() => " * 1500 + "1" + ")()" * 1500 + ";\n"),
    ], ids=["python-calls", "python-lists", "js-calls", "ts-arrows"])
    def test_the_file_is_indexed_and_so_is_everything_else(self, tmp_path, name, source):
        store, report = index(tmp_path, {name: source})
        with store:
            assert store.get_node("ok.fine") is not None
            assert store.get_node(f"{Path(name).stem}.f") is not None

    def test_a_deeply_nested_function_still_gets_a_skeleton(self):
        from repo_insight.summarize.skeleton import build_code_skeleton

        source = "def f(x):\n    return " + "g(" * 3000 + "x" + ")" * 3000 + "\n"
        assert "def f" in build_code_skeleton(source, "python")


class TestFilesThatAreNotReallyCode:
    @pytest.mark.parametrize("name,data", [
        ("junk.py", os.urandom(100_000)),
        ("bad_utf8.py", b"def f():\n    return '\xff\xfe\xfa'\n"),
        ("nul.py", b"def f():\n    return 1\x00\x00\n"),
        ("empty.py", b""),
        ("windows.py", b"\xef\xbb\xbfdef f():\r\n    return 1\r\n"),
        ("only_comments.js", b"// nothing here\n/* at all */\n"),
        ("sp ace/unié 中.py".encode(), b"def f():\n    return 1\n"),
        pytest.param("quo'te\".py", b"def f():\n    return 1\n", marks=pytest.mark.skipif(
            sys.platform == "win32", reason="Windows file names cannot contain a double quote")),
    ], ids=["binary", "bad-utf8", "nul-bytes", "empty", "bom-crlf", "js-comments-only",
            "unicode-name", "quotes-in-name"])
    def test_they_never_stop_the_run(self, tmp_path, name, data):
        name = name.decode() if isinstance(name, bytes) else name
        store, report = index(tmp_path, {name: data})
        with store:
            assert store.get_node("ok.fine") is not None

    def test_oversized_and_minified_files_are_skipped_and_named(self, tmp_path):
        big = "function a(){return 1}" + ";var x=f(1,2,3)" * 200_000          # ~3 MB
        started = time.perf_counter()
        store, report = index(tmp_path, {"bundle.js": big, "lib.min.js": "function m(){}\n"})
        with store:
            assert time.perf_counter() - started < 5
            assert store.get_node("bundle.a") is None and store.get_node("lib.min.m") is None
            assert store.get_node("ok.fine") is not None
        assert len(report.skipped) == 2
        assert any("MB" in line for line in report.skipped) and any("minified" in line for line in report.skipped)

    @pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0,
                        reason="root can read anything; Windows has no chmod 000")
    def test_an_unreadable_file_is_reported_not_fatal(self, tmp_path):
        (tmp_path / "locked.py").write_text("def f(): pass\n", encoding="utf-8")
        os.chmod(tmp_path / "locked.py", 0)
        try:
            store, report = index(tmp_path, {})
            with store:
                assert store.get_node("ok.fine") is not None
            assert any("locked.py" in error for error in report.parse_errors)
        finally:
            os.chmod(tmp_path / "locked.py", 0o644)

    def test_a_symlink_loop_is_survived(self, tmp_path):
        os.symlink(tmp_path / "loop", tmp_path / "loop")
        store, _ = index(tmp_path, {})
        with store:
            assert store.get_node("ok.fine") is not None


class TestFilesChangingUnderTheIndexer:
    def test_a_file_deleted_between_listing_and_parsing(self, sample_repo, monkeypatch):
        import repo_insight.indexer as indexer

        real = indexer.parse_file
        victim = sample_repo / "app" / "models.py"

        def parse(path, root):
            if victim.exists() and path != victim:
                victim.unlink()
            return real(path, root)

        monkeypatch.setattr(indexer, "parse_file", parse)
        with GraphStore.open(sample_repo) as store:
            index_repository(sample_repo, store)
            assert store.get_node("app.db.query") is not None


class TestAnInterruptedRunLeavesTheOldIndex:
    """close() commits. A run that dies half-way used to commit its deletions
    without the insertions that were meant to replace them."""

    def test_a_failure_while_writing_changes_nothing(self, sample_repo, monkeypatch):
        with GraphStore.open(sample_repo) as store:
            index_repository(sample_repo, store)
            before = store.stats()["nodes"]
            login = store.get_node("app.auth.login").summary

        auth = sample_repo / "app" / "auth.py"
        auth.write_text(auth.read_text(encoding="utf-8") + "\n\ndef added():\n    pass\n", encoding="utf-8")

        def explode(self, edges):
            raise RuntimeError("disk full")

        monkeypatch.setattr(GraphStore, "upsert_edges", explode)
        with pytest.raises(RuntimeError, match="disk full"):
            with GraphStore.open(sample_repo) as store:
                index_repository(sample_repo, store)
        monkeypatch.undo()

        with GraphStore.open_existing(sample_repo) as store:
            assert store.stats()["nodes"] == before
            assert store.get_node("app.auth.login").summary == login
            # and the next run picks the change up normally
            index_repository(sample_repo, store)
            assert store.get_node("app.auth.added") is not None


def call(workspace: Workspace, name: str, arguments: dict | None = None) -> dict:
    return anyio.run(workspace.call, name, arguments or {})


class TestQueriesWhileIndexing:
    def test_answers_keep_coming_while_files_change(self, git_repo):
        workspace = Workspace(cwd=git_repo, embed=False, legacy_tools=True, stale_check_interval=0, refresh_wait=0)
        call(workspace, "start_here")
        errors = []
        for round_ in range(25):
            (git_repo / "app" / f"gen_{round_}.py").write_text(
                f"from app.db import query\n\ndef job_{round_}():\n    return query('x')\n", encoding="utf-8")
            for tool, arguments in (("search_code", {"query": "login"}),
                                    ("get_source", {"fqn": "app.db.query"}),
                                    ("who_calls", {"fqn": "app.db.query"})):
                result = call(workspace, tool, arguments)
                if "error" in result:
                    errors.append((round_, tool, result["error"]))
        assert errors == []
        # Files written while a refresh was running are picked up by the next call,
        # not by the run already under way: keep calling until nothing is left to do.
        state = workspace.state(git_repo.resolve())
        for _ in range(10):
            assert state.job.done.wait(30)
            finished = state.job
            call(workspace, "start_here")
            if state.job is finished:
                break
        callers = call(workspace, "who_calls", {"fqn": "app.db.query", "limit": 100})
        assert sum("job_" in hit["fqn"] for hit in callers["callers"]) == 25

    def test_two_servers_on_one_repository(self, git_repo):
        with GraphStore.open(git_repo) as store:
            index_repository(git_repo, store)
        results: list[dict] = []

        def hammer(tag):
            # Each server owns its connection on its own thread, as a real one does.
            workspace = Workspace(cwd=git_repo, embed=False, legacy_tools=True, stale_check_interval=0)
            for i in range(15):
                (git_repo / "app" / f"{tag}_{i}.py").write_text(f"def {tag}_{i}():\n    pass\n", encoding="utf-8")
                results.append(call(workspace, "search_code", {"query": "login"}))   # refreshes as it goes

        threads = [threading.Thread(target=hammer, args=(tag,)) for tag in ("alpha", "beta")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(120)
        assert [r["error"] for r in results if "error" in r] == []
        final = call(Workspace(cwd=git_repo, embed=False, legacy_tools=True, stale_check_interval=0, refresh_wait=120),
                     "search_code", {"query": "alpha"})
        assert "error" not in final and "index_note" not in final
        with GraphStore.open_existing(git_repo) as store:
            names = {node.name for node in store.iter_nodes(kind="function")}
        assert {f"alpha_{i}" for i in range(15)} | {f"beta_{i}" for i in range(15)} <= names
