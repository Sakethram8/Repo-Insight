"""Scaling budgets on generated repositories. Opt-in: `pytest -m scale`.

These exist because indexing was quadratic twice over (a full-text-table scan per
summary, and a scan of every node per file) and nothing failed. The ratios below
fail if either kind of cost comes back; the absolute limits are loose on purpose.
"""

from __future__ import annotations

import statistics
import time

import pytest

from benchmarks.synthetic import generate
from repo_insight.indexer import index_repository
from repo_insight.mcp import dispatch
from repo_insight.mcp.service import RepoInsightService
from repo_insight.store import GraphStore

pytestmark = pytest.mark.scale


def timed_index(root) -> tuple[float, GraphStore]:
    store = GraphStore.open(root)
    started = time.perf_counter()
    index_repository(root, store)
    return time.perf_counter() - started, store


@pytest.fixture(scope="module")
def repos(tmp_path_factory):
    base = tmp_path_factory.mktemp("scale")
    return generate(base / "small", files=100), generate(base / "large", files=400)


def test_indexing_time_grows_in_line_with_the_repository(repos):
    small, large = repos
    t_small, store_small = timed_index(small)
    t_large, store_large = timed_index(large)
    store_small.close()
    store_large.close()
    # 4x the files. Linear is 4x; the old quadratic behaviour was 13x and more.
    assert t_large / t_small < 7, f"{t_small:.2f}s → {t_large:.2f}s"


def test_a_one_file_change_costs_a_fraction_of_a_full_index(repos):
    _, large = repos
    full, store = timed_index(large)
    with store:
        target = large / "pkg0" / "mod1.py"
        target.write_text(target.read_text(encoding="utf-8") + "\n\ndef added():\n    return 1\n", encoding="utf-8")
        started = time.perf_counter()
        report = index_repository(large, store)
        refresh = time.perf_counter() - started
    assert report.files_parsed < 30                       # the file, plus package __init__ files
    assert refresh < max(0.35 * full, 0.5), f"full {full:.2f}s, refresh {refresh:.2f}s"


def test_every_tool_answers_quickly_on_a_larger_repository(repos):
    _, large = repos
    _, store = timed_index(large)
    with store:
        service = RepoInsightService(large, store=store)
        dispatch("get_node", {"fqn": "pkg0.mod1.fn0"}, service)          # loads the graph
        functions = [row["id"] for row in store.conn.execute(
            "SELECT id FROM nodes WHERE kind = 'function' ORDER BY fan_in DESC LIMIT 25")]
        workload = {
            "search_code": [{"query": "combine and validate records"}] * 5,
            "get_node": [{"fqn": f} for f in functions],
            "who_calls": [{"fqn": f, "depth": 3} for f in functions],
            "explain_change": [{"fqn": f} for f in functions],
            "logic_flow": [{"fqn": f} for f in functions],
            "browse": [{}, {"path": "pkg0/"}, {"path": "pkg0.mod1"}],
            "module_map": [{}, {"module": "pkg0.mod1"}],
        }
        slow = {}
        for tool, calls in workload.items():
            times = []
            for arguments in calls:
                started = time.perf_counter()
                result = dispatch(tool, arguments, service)
                times.append(time.perf_counter() - started)
                assert "error" not in result, (tool, result)
            if statistics.median(times) > 0.25:
                slow[tool] = round(statistics.median(times), 3)
        assert slow == {}


def test_peak_memory_stays_in_proportion(repos, tmp_path):
    import json
    import subprocess
    import sys

    from benchmarks.scale import CHILD

    _, large = repos
    fresh = generate(tmp_path / "fresh", files=400)
    out = subprocess.run([sys.executable, "-c", CHILD, str(fresh)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    measured = json.loads(out.stdout.strip().splitlines()[-1])
    per_entry_kb = measured["peak_rss_mb"] * 1024 / measured["nodes"]
    assert measured["peak_rss_mb"] < 400 and per_entry_kb < 40, measured


def test_leaving_tests_out_of_search_costs_next_to_nothing(tmp_path):
    """The first version of the filter took 1.7 s a query on Django."""
    import time

    from repo_insight.indexer import index_repository
    from repo_insight.store import GraphStore

    (tmp_path / "pkg").mkdir()
    (tmp_path / "tests").mkdir()
    for i in range(60):
        (tmp_path / "pkg" / f"m{i}.py").write_text("".join(
            f'def handle_{i}_{j}(request):\n    """Handle the request and save the record."""\n    return request\n\n\n'
            for j in range(40)), encoding="utf-8")
        (tmp_path / "tests" / f"test_m{i}.py").write_text("".join(
            f'def test_handle_{i}_{j}():\n    """The request handler saves the record."""\n    assert True\n\n\n'
            for j in range(80)), encoding="utf-8")
    with GraphStore.open(tmp_path) as store:
        index_repository(tmp_path, store)
        timings = {}
        for include_tests in (True, False):
            started = time.perf_counter()
            for _ in range(5):
                rows = store.search_lexical("handle the request and save the record", 60, include_tests)
            timings[include_tests] = (time.perf_counter() - started) / 5
            assert len(rows) == 60
        assert timings[False] < max(0.15, 6 * timings[True]), timings
