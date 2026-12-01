"""Memory and handles: a server runs for days, so nothing may grow with use."""

from __future__ import annotations

import gc
import os
import threading
import time
import tracemalloc
from pathlib import Path

import anyio
import pytest

from repo_insight.indexer import index_repository
from repo_insight.mcp import dispatch
from repo_insight.mcp.service import RepoInsightService
from repo_insight.mcp.workspace import Workspace
from repo_insight.store import GraphStore

FD_DIR = Path("/proc/self/fd")


def open_files() -> int:
    return len(list(FD_DIR.iterdir()))


def edit(repo: Path, round_: int) -> None:
    (repo / "app" / "churn.py").write_text(
        f"from app.db import query\n\ndef churn():\n    return query('{round_}')\n", encoding="utf-8")


class TestRepeatedIndexing:
    def test_memory_does_not_grow_with_each_refresh(self, sample_repo):
        with GraphStore.open(sample_repo) as store:
            for round_ in range(5):                      # warm caches, parsers, regexes
                edit(sample_repo, round_)
                index_repository(sample_repo, store)
            gc.collect()
            tracemalloc.start()
            baseline = tracemalloc.get_traced_memory()[0]
            for round_ in range(5, 45):
                edit(sample_repo, round_)
                index_repository(sample_repo, store)
            gc.collect()
            grown = tracemalloc.get_traced_memory()[0] - baseline
            tracemalloc.stop()
        assert grown < 400_000, f"{grown:,} bytes retained over 40 refreshes"

    @pytest.mark.skipif(not FD_DIR.exists(), reason="needs /proc")
    def test_no_file_handles_are_left_open(self, sample_repo):
        for round_ in range(3):
            with GraphStore.open(sample_repo) as store:
                edit(sample_repo, round_)
                index_repository(sample_repo, store)
        before = open_files()
        for round_ in range(3, 25):
            with GraphStore.open(sample_repo) as store:
                edit(sample_repo, round_)
                index_repository(sample_repo, store)
        assert open_files() <= before


class TestALongRunningServer:
    @pytest.mark.skipif(not FD_DIR.exists(), reason="needs /proc")
    def test_refreshes_leave_no_threads_or_handles_behind(self, git_repo):
        workspace = Workspace(cwd=git_repo, embed=False, legacy_tools=True, stale_check_interval=0)
        call = lambda name, arguments=None: anyio.run(workspace.call, name, arguments or {})
        call("start_here")
        state = workspace.state(git_repo.resolve())
        for round_ in range(3):
            edit(git_repo, round_)
            call("search_code", {"query": "login"})
            state.job.done.wait(30)
        threads, files = threading.active_count(), open_files()
        for round_ in range(3, 30):
            edit(git_repo, round_)
            call("search_code", {"query": "login"})
            state.job.done.wait(30)
        # A job's thread signals done just before it exits; give it a moment, or the
        # count can catch it on its way out (1 failure in 30 runs). A leaked thread
        # never exits, so this still fails on a real leak.
        deadline = time.monotonic() + 5
        while threading.active_count() > threads and time.monotonic() < deadline:
            time.sleep(0.05)
        assert threading.active_count() <= threads
        assert open_files() <= files + 1            # SQLite may hold its WAL file open

    def test_query_caches_are_bounded(self, indexed, sample_repo):
        service = RepoInsightService(sample_repo, store=indexed)
        for _ in range(3):
            for node in list(indexed.iter_nodes(kind="function")):
                dispatch("get_node", {"fqn": node.id}, service)
                dispatch("who_calls", {"fqn": node.id}, service)
        assert len(service.graph._node_cache) <= indexed.stats()["nodes"] + 5


class TestTheLocalRuntime:
    def test_the_ollama_log_is_closed_when_the_server_is_stopped(self, tmp_path):
        from tests.test_local import FakeOllama

        ollama = FakeOllama(running=False, log_dir=tmp_path / "logs")
        ollama.start(sleep=lambda seconds: None)
        log = ollama._log
        assert log is not None and not log.closed
        ollama.stop()
        assert log.closed and ollama._log is None
