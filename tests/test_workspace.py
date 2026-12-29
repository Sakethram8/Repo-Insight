"""Finding the repository a call is about, and keeping its index ready."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import anyio
import pytest

from repo_insight.mcp.workspace import RepoNotFound, Workspace, find_repo_root, unsafe_to_index
from repo_insight.store import store_path


def call(workspace: Workspace, name: str, arguments: dict | None = None) -> dict:
    return anyio.run(workspace.call, name, arguments or {})


def settle(workspace: Workspace, root: Path) -> None:
    job = workspace.state(root.resolve()).job
    if job is not None:
        assert job.done.wait(30)


def touch_later(path: Path, text: str) -> None:
    """Rewrite a file with an mtime safely after anything already indexed."""
    path.write_text(text, encoding="utf-8")
    future = time.time() + 5
    os.utime(path, (future, future))


def hold_index_runs(monkeypatch) -> threading.Event:
    """Make every index run wait until the returned event is set."""
    import repo_insight.mcp.workspace as module

    release = threading.Event()
    real = module.index_repository

    def gated(*args, **kwargs):
        assert release.wait(30)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "index_repository", gated)
    return release


@pytest.fixture
def gate(monkeypatch) -> threading.Event:
    return hold_index_runs(monkeypatch)


@pytest.fixture
def workspace(git_repo: Path) -> Workspace:
    return Workspace(cwd=git_repo, embed=False, legacy_tools=True, stale_check_interval=0)


class TestFindingTheRepository:
    def test_walks_up_to_the_git_checkout(self, git_repo):
        assert find_repo_root(git_repo / "app") == git_repo.resolve()

    def test_an_indexed_project_wins_over_an_outer_checkout(self, git_repo):
        inner = git_repo / "app"
        store_path(inner).parent.mkdir(parents=True)
        store_path(inner).touch()
        assert find_repo_root(inner / "auth.py") == inner.resolve()

    def test_nothing_found_outside_a_project(self, tmp_path):
        loose = tmp_path / "loose"
        loose.mkdir()
        found = find_repo_root(loose)
        # Only an ancestor of tmp_path (outside the test's control) could match.
        assert found is None or not found.is_relative_to(tmp_path)

    def test_the_repo_argument_wins(self, git_repo, tmp_path):
        store_path(git_repo).parent.mkdir()
        store_path(git_repo).touch()                 # a repository the user has set up
        workspace = Workspace(default_repo=tmp_path, cwd=tmp_path, embed=False, legacy_tools=True)
        assert workspace.resolve(str(git_repo / "app")) == git_repo.resolve()

    def test_a_relative_default_repo_is_taken_from_the_start_directory(self, git_repo):
        assert Workspace(".", cwd=git_repo).resolve() == git_repo.resolve()

    def test_start_directory_outside_a_project_is_reported(self, tmp_path, monkeypatch):
        loose = tmp_path / "loose"
        loose.mkdir()
        monkeypatch.setattr("repo_insight.mcp.workspace.find_repo_root", lambda start: None)
        workspace = Workspace(cwd=loose, embed=False, legacy_tools=True)
        with pytest.raises(RepoNotFound):
            workspace.resolve()
        result = call(workspace, "search_code", {"query": "login"})
        assert "not inside a git repository" in result["error"]
        assert "repo" in result["hint"]

    def test_a_missing_repo_argument_directory_is_reported(self, workspace, tmp_path):
        result = call(workspace, "search_code", {"query": "x", "repo": str(tmp_path / "nope")})
        assert "not a directory" in result["error"]

    def test_home_and_filesystem_root_are_never_indexed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        assert unsafe_to_index(tmp_path) and unsafe_to_index(Path("/"))
        result = call(Workspace(tmp_path, cwd=tmp_path, embed=False, legacy_tools=True), "search_code", {"query": "x"})
        assert "refusing" in result["error"]
        assert not store_path(tmp_path).exists()


class TestFirstUse:
    def test_an_unindexed_repository_answers_on_the_first_call(self, workspace, git_repo):
        assert not store_path(git_repo).exists()
        result = call(workspace, "search_code", {"query": "authenticate"})
        assert result["results"][0]["fqn"] == "app.auth.login"
        assert store_path(git_repo).exists()

    def test_a_slow_first_index_reports_progress_then_answers(self, git_repo, gate):
        workspace = Workspace(cwd=git_repo, embed=False, legacy_tools=True, first_index_wait=0)
        result = call(workspace, "get_source", {"fqn": "app.auth.login"})
        assert result["status"] == "indexing" and "error" not in result
        assert result["repo"] == str(git_repo.resolve())
        assert result["retry_after_seconds"] > 0 and result["stage"]
        # a second call while it runs joins the same job instead of starting another
        job = workspace.state(git_repo.resolve()).job
        assert call(workspace, "search_code", {"query": "x"})["status"] == "indexing"
        assert workspace.state(git_repo.resolve()).job is job
        gate.set()
        settle(workspace, git_repo)
        assert call(workspace, "get_source", {"fqn": "app.auth.login"})["fqn"] == "app.auth.login"

    def test_calls_while_a_first_index_runs_answer_quickly(self, git_repo, gate):
        # On a large repository every call used to wait the full first-index time.
        import time
        workspace = Workspace(cwd=git_repo, embed=False, legacy_tools=True, first_index_wait=1.0, follow_up_wait=0.1)
        started = time.monotonic()
        assert call(workspace, "search_code", {"query": "x"})["status"] == "indexing"
        assert time.monotonic() - started >= 0.9            # the starter waits its turn
        started = time.monotonic()
        assert call(workspace, "start_here", {})["status"] == "indexing"
        assert time.monotonic() - started < 0.5             # progress at once
        started = time.monotonic()
        assert call(workspace, "get_source", {"fqn": "app.auth.login"})["status"] == "indexing"
        assert time.monotonic() - started < 0.6             # a short wait, not the long one
        gate.set()
        settle(workspace, git_repo)

    def test_a_failed_index_is_reported(self, workspace, monkeypatch):
        def explode(*args, **kwargs):
            raise RuntimeError("disk on fire")
        monkeypatch.setattr("repo_insight.mcp.workspace.index_repository", explode)
        result = call(workspace, "search_code", {"query": "login"})
        assert "disk on fire" in result["error"]

    def test_the_repo_argument_reaches_a_second_repository(self, workspace, tmp_path):
        from tests.conftest import write_sample

        from repo_insight.indexer import index_repository
        from repo_insight.store import GraphStore

        other = write_sample(tmp_path / "other")
        (other / ".git").mkdir()
        (other / "app" / "extra.py").write_text("def only_in_other():\n    pass\n", encoding="utf-8")
        with GraphStore.open(other) as store:        # the user set this repository up
            index_repository(other, store)
        result = call(workspace, "get_source", {"fqn": "only_in_other", "repo": str(other)})
        assert result["fqn"] == "app.extra.only_in_other"
        assert "error" in call(workspace, "get_source", {"fqn": "only_in_other"})


class TestStaleness:
    def test_a_changed_file_is_picked_up(self, workspace, git_repo):
        call(workspace, "start_here")
        touch_later(git_repo / "app" / "db.py",
                    (git_repo / "app" / "db.py").read_text(encoding="utf-8") + "\n\ndef vacuum_tables():\n    pass\n")
        result = call(workspace, "get_source", {"fqn": "vacuum_tables"})
        assert result["fqn"] == "app.db.vacuum_tables"

    def test_a_new_file_is_picked_up(self, workspace, git_repo):
        call(workspace, "start_here")
        (git_repo / "app" / "cache.py").write_text("def warm_cache():\n    pass\n", encoding="utf-8")
        assert call(workspace, "get_source", {"fqn": "warm_cache"})["fqn"] == "app.cache.warm_cache"

    def test_a_slow_refresh_answers_from_the_old_index_with_a_note(self, git_repo, monkeypatch):
        workspace = Workspace(cwd=git_repo, embed=False, legacy_tools=True, stale_check_interval=0, refresh_wait=0)
        call(workspace, "start_here")
        release = hold_index_runs(monkeypatch)
        touch_later(git_repo / "app" / "db.py", (git_repo / "app" / "db.py").read_text(encoding="utf-8") + "\n")
        result = call(workspace, "get_source", {"fqn": "app.db.query"})
        assert result["fqn"] == "app.db.query"
        assert "refreshing" in result["index_note"]
        release.set()
        settle(workspace, git_repo)
        assert "index_note" not in call(workspace, "get_source", {"fqn": "app.db.query"})

    def test_nothing_changed_starts_no_refresh(self, workspace, git_repo):
        call(workspace, "start_here")
        first_job = workspace.state(git_repo.resolve()).job
        for _ in range(3):
            call(workspace, "search_code", {"query": "login"})
        assert workspace.state(git_repo.resolve()).job is first_job

    def test_checks_are_throttled(self, git_repo, monkeypatch):
        workspace = Workspace(cwd=git_repo, embed=False, legacy_tools=True, stale_check_interval=60)
        call(workspace, "start_here")
        state = workspace.state(git_repo.resolve())
        state.last_check = time.monotonic()
        monkeypatch.setattr(state, "changed_files", lambda indexed: pytest.fail("checked"))
        call(workspace, "search_code", {"query": "login"})

    def test_a_file_that_cannot_be_indexed_does_not_cause_endless_refreshes(
            self, workspace, git_repo, monkeypatch):
        import repo_insight.indexer as indexer

        real_parse = indexer.parse_file

        def picky_parse(path, root):
            if path.name == "broken.py":
                raise ValueError("unreadable")
            return real_parse(path, root)

        monkeypatch.setattr(indexer, "parse_file", picky_parse)
        (git_repo / "app" / "broken.py").write_text("def x(:\n", encoding="utf-8")
        call(workspace, "start_here")
        state = workspace.state(git_repo.resolve())
        first_job = state.job
        for _ in range(3):
            call(workspace, "search_code", {"query": "login"})
        assert state.job is first_job

    def test_a_touch_without_an_edit_refreshes_once_then_settles(self, workspace, git_repo):
        call(workspace, "start_here")
        settle(workspace, git_repo)                        # a slow machine is still finishing the first index
        state = workspace.state(git_repo.resolve())
        touch_later(git_repo / "app" / "db.py", (git_repo / "app" / "db.py").read_text(encoding="utf-8"))
        call(workspace, "search_code", {"query": "login"})
        refresh = state.job
        assert refresh.kind == "refresh"
        settle(workspace, git_repo)
        for _ in range(3):
            call(workspace, "search_code", {"query": "login"})
        assert state.job is refresh

    def test_an_existing_index_from_an_earlier_session_is_checked_against_the_store(
            self, git_repo):
        first = Workspace(cwd=git_repo, embed=False, legacy_tools=True)
        call(first, "start_here")
        settle(first, git_repo)
        (git_repo / "app" / "cache.py").write_text("def warm_cache():\n    pass\n", encoding="utf-8")
        later = Workspace(cwd=git_repo, embed=False, legacy_tools=True, stale_check_interval=0)
        assert call(later, "get_source", {"fqn": "warm_cache"})["fqn"] == "app.cache.warm_cache"



class TestEmbeddingsDoNotBlock:
    """The map is usable as soon as it is written; embeddings follow in the background."""

    def test_tools_answer_while_embeddings_are_made(self, git_repo, monkeypatch):
        from repo_insight import search as search_module
        release, started = threading.Event(), threading.Event()

        def slow_embed(self, *args, **kwargs):
            started.set()
            assert release.wait(30)
            return 0

        monkeypatch.setattr(search_module.Searcher, "embed_missing", slow_embed)
        workspace = Workspace(cwd=git_repo, embed=True, legacy_tools=True, first_index_wait=30, stale_check_interval=0)
        first = call(workspace, "start_here")
        assert started.wait(30)
        assert first.get("status") != "indexing" and "error" not in first
        later = call(workspace, "search_code", {"query": "anything"})
        assert "results" in later and "still being built" in later.get("index_note", "")
        release.set()
        settle(workspace, git_repo)
        assert "index_note" not in call(workspace, "search_code", {"query": "anything"})
