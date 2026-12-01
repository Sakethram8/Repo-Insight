# benchmarks/scale.py
"""How Repo-Insight behaves as a repository grows: time, memory, response times.

    python -m benchmarks.scale PATH [PATH ...] [--json out.json] [--keep-index]

Indexing is measured in a child process, so its peak memory is its own and not
this process's. Tool response times are measured in-process against the fresh
index: a cold first call (which loads the graph), then p50 and p95 over a fixed,
seeded sample of symbols and queries.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

QUERIES = ["parse configuration file", "validate user input", "open database connection",
           "handle http request", "retry on timeout", "serialize to json", "render template",
           "compute checksum", "load settings from environment", "raise error when missing"]

CHILD = r"""
import json, resource, sys, time
from pathlib import Path
from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore, store_path
root = Path(sys.argv[1])
started = time.perf_counter()
with GraphStore.open(root) as store:
    report = index_repository(root, store)
    stats = store.stats()
# Measured after closing: until then much of the data is still in the write-ahead log.
stats["db_size_bytes"] = store_path(root).stat().st_size
print(json.dumps({
    "seconds": round(time.perf_counter() - started, 3),
    "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    "files": stats["files"], "nodes": stats["nodes"], "edges": stats["edges"],
    "parse_errors": len(report.parse_errors), "skipped": len(report.skipped),
    "db_mb": round(stats["db_size_bytes"] / 1e6, 1),
}))
"""


def index_in_child(root: Path) -> dict:
    result = subprocess.run([sys.executable, "-c", CHILD, str(root)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        return {"error": (result.stderr or result.stdout).strip().splitlines()[-1][:300]}
    return json.loads(result.stdout.strip().splitlines()[-1])


def timed(function, *args, **kwargs) -> tuple[float, object]:
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return (time.perf_counter() - started) * 1000, value


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]


def measure(root: Path, keep_index: bool = False, sample: int = 40) -> dict:
    from repo_insight.mcp import dispatch
    from repo_insight.mcp.service import RepoInsightService
    from repo_insight.mcp.workspace import RepoState
    from repo_insight.store import GraphStore, store_path
    from repo_insight.viewer import build_payload

    root = root.resolve()
    index_dir = store_path(root).parent
    if index_dir.exists() and not keep_index:
        shutil.rmtree(index_dir)
    result: dict = {"repo": root.name, "index": index_in_child(root)}
    if "error" in result["index"]:
        return result

    result["refresh_nothing_changed_s"] = index_in_child(root)["seconds"]
    victim = next(p for p in sorted(root.rglob("*.py")) if ".repo-insight" not in p.parts
                  and store_path(root).parent not in p.parents and p.stat().st_size > 200)
    original = victim.read_bytes()
    try:
        victim.write_bytes(original + b"\n\ndef _bench_added():\n    return 1\n")
        result["refresh_one_file_changed_s"] = index_in_child(root)["seconds"]
    finally:
        victim.write_bytes(original)
    index_in_child(root)

    service = RepoInsightService(root)
    cold, _ = timed(dispatch, "who_calls", {"fqn": "_bench_missing"}, service)   # loads the graph
    result["first_call_ms"] = round(cold, 1)

    rng = random.Random(11)
    functions = [row["id"] for row in service.store.conn.execute(
        "SELECT id FROM nodes WHERE kind = 'function' AND is_test = 0 ORDER BY fan_in DESC, id")]
    picks = functions[:sample // 2] + rng.sample(functions[sample // 2:],
                                                 min(sample // 2, max(0, len(functions) - sample // 2)))
    modules = [row["id"] for row in service.store.conn.execute(
        "SELECT id FROM nodes WHERE kind = 'module' ORDER BY id LIMIT 10")]
    folders = [row["id"] for row in service.store.conn.execute(
        "SELECT id FROM nodes WHERE kind = 'directory' ORDER BY child_count DESC LIMIT 5")]

    workload = {
        "search_code": [{"query": q} for q in QUERIES],
        "search_code (scoped)": [{"query": q, "scope": folders[0]} for q in QUERIES] if folders else [],
        "get_node": [{"fqn": f} for f in picks],
        "get_source": [{"fqn": f} for f in picks],
        "who_calls": [{"fqn": f, "depth": 3} for f in picks],
        "what_it_calls": [{"fqn": f, "depth": 3} for f in picks],
        "data_flow": [{"fqn": f} for f in picks],
        "logic_flow": [{"fqn": f} for f in picks],
        "explain_change": [{"fqn": f} for f in picks],
        "find_tests": [{"fqn": f} for f in picks],
        "path_between": [{"source": a, "target": b} for a, b in zip(picks, picks[1:])],
        "browse": [{}] + [{"path": f} for f in folders] + [{"path": m} for m in modules],
        "module_map": [{}] + [{"module": m} for m in modules],
        "index_status": [{}] * 3,
    }
    tools = {}
    for tool, calls in workload.items():
        if not calls:
            continue
        name = tool.split(" ")[0]
        times = [timed(dispatch, name, arguments, service)[0] for arguments in calls]
        tools[tool] = {"p50_ms": round(statistics.median(times), 1),
                       "p95_ms": round(percentile(times, 0.95), 1), "calls": len(times)}
    result["tools"] = tools

    state = RepoState(root, embed=False)
    indexed = service.store.file_index_times()
    result["staleness_check_ms"] = round(timed(state.changed_files, indexed)[0], 1)
    with GraphStore.open_existing(root) as store:
        result["viewer_payload_s"] = round(timed(build_payload, store)[0] / 1000, 2)
    if not keep_index:
        shutil.rmtree(index_dir, ignore_errors=True)
    return result


def table(results: list[dict]) -> str:
    lines = ["| repo | files | map entries | relationships | index | peak memory | map file | "
             "refresh, 1 file | refresh, none | staleness check | first call | slowest tool (p95) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in results:
        i = r["index"]
        if "error" in i:
            lines.append(f"| {r['repo']} | failed: {i['error']} |")
            continue
        slow = max(r["tools"].items(), key=lambda item: item[1]["p95_ms"])
        lines.append(f"| {r['repo']} | {i['files']:,} | {i['nodes']:,} | {i['edges']:,} | {i['seconds']:.1f} s | "
                     f"{i['peak_rss_mb']:.0f} MB | {i['db_mb']:.0f} MB | {r['refresh_one_file_changed_s']:.2f} s | "
                     f"{r['refresh_nothing_changed_s']:.2f} s | {r['staleness_check_ms']:.0f} ms | "
                     f"{r['first_call_ms']:.0f} ms | {slow[0]} {slow[1]['p95_ms']:.0f} ms |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--keep-index", action="store_true")
    args = parser.parse_args()
    results = []
    for path in args.paths:
        print(f"measuring {path} …", file=sys.stderr)
        results.append(measure(path, keep_index=args.keep_index))
    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(table(results))


if __name__ == "__main__":
    main()
