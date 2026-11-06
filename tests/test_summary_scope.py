"""What a summary run sends, and how many requests it has in flight.

Found pricing a Django run (6 Nov 2026): 30,103 functions and classes queued, two
thirds of them tests, which search leaves out unless asked. Test code is now
skipped unless included. And one request at a time, 5,700 functions took ~2 hours.
"""
from __future__ import annotations

import json
import textwrap
import threading
import time

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from repo_insight.summarize import estimate_plan, summarize_repository
from repo_insight.summarize.llm import BackendError
from tests.test_hierarchy import write


class Recording:
    name, model = "test:recording", "claude-opus-5"

    def __init__(self, delay: float = 0.0, fail_on: str | None = None, fatal: bool = False):
        self.asked: list[str] = []
        self.delay, self.fail_on, self.fatal = delay, fail_on, fatal
        self.in_flight = self.most_in_flight = 0
        self.lock = threading.Lock()

    def complete_json(self, system, user, schema, max_tokens=4000):
        items = json.loads(user.split("\n\n", 1)[1])
        with self.lock:
            self.in_flight += 1
            self.most_in_flight = max(self.most_in_flight, self.in_flight)
            self.asked += [item["id"] for item in items]
        time.sleep(self.delay)
        with self.lock:
            self.in_flight -= 1
        if self.fail_on and any(item["id"].endswith(self.fail_on) for item in items):
            raise BackendError("boom", fatal=self.fatal)
        return {"summaries": [{"id": item["id"], "summary": f"Computes the {item['id'].rsplit('.', 1)[-1]} value"}
                              for item in items]}


def _repo(tmp_path, monkeypatch, functions: int = 3):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    code = "\n\n".join(f"def f{i}(x):\n    y = x + {i}\n    return y * 2" for i in range(functions))
    return write(tmp_path / "scope", {
        "pkg/__init__.py": "",
        "pkg/a.py": code + "\n",
        "tests/test_a.py": "from pkg.a import f0\n\n\ndef test_f0():\n    assert f0(1) == 4\n",
    })


def test_test_code_is_skipped_unless_included(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        plain = estimate_plan(store, repo, None, levels=("symbols",))["items"]
        with_tests = estimate_plan(store, repo, None, levels=("symbols",), include_tests=True)["items"]
        assert with_tests == plain + 1

        backend = Recording()
        summarize_repository(store, repo, backend, levels=("symbols",), include_edges=False)
        assert backend.asked and not any("test_" in node_id for node_id in backend.asked)

        summarize_repository(store, repo, backend, levels=("symbols",), include_edges=False,
                             include_tests=True)
        assert any(node_id.endswith("test_f0") for node_id in backend.asked)


def test_parallel_requests_store_every_batch(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch, functions=12)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        backend = Recording(delay=0.05)
        report = summarize_repository(store, repo, backend, levels=("symbols",), include_edges=False,
                                      batch_size=2, workers=4)
        assert report.nodes_summarized == 12 and not report.errors
        assert backend.most_in_flight > 1
        assert store.get_node("pkg.a.f7").summary == "Computes the f7 value"


def test_a_failed_batch_does_not_stop_the_others(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch, functions=8)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        backend = Recording(fail_on=".f3")
        report = summarize_repository(store, repo, backend, levels=("symbols",), include_edges=False,
                                      batch_size=1, workers=3)
        assert len(report.errors) == 1 and report.nodes_summarized == 7
        assert store.get_node("pkg.a.f3").summary is None


def test_a_fatal_error_stops_the_run(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch, functions=8)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        backend = Recording(fail_on=".f0", fatal=True)
        report = summarize_repository(store, repo, backend, levels=("symbols",), include_edges=False,
                                      batch_size=1, workers=3)
        assert report.stopped
