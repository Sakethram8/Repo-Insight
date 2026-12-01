"""How often `locate` points at the code a real fix changed: no agent, no model, free.

For each task (SWE-bench's JSONL format), the repository is checked out at the
task's base commit, the map is brought up to date incrementally, and `locate` is
asked about the problem statement. Recorded per task: the rank of the first file
and the first function the fix changed, and the map's view of each changed
function (is it a node, does an entry point reach it).

    python -m benchmarks.locate_eval --tasks tasks.jsonl --worktree /tmp/wt --out results.jsonl

The worktree is made (or reused) with `git worktree add`; tasks are visited in
history order so each step to the next base commit is small.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from benchmarks.agent.tasks import changed_lines, to_task

LIMIT = 10


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def _lines(span) -> range:
    start, end = span if isinstance(span, tuple) else (span, span)
    return range(start, end + 1)


def _first_rank(found: list[str], gold: set[str]) -> int | None:
    return next((i + 1 for i, item in enumerate(found) if item in gold), None)


def evaluate(row: dict, task, tree: Path) -> dict:
    from repo_insight.indexer import index_repository
    from repo_insight.mcp.reading import locate
    from repo_insight.mcp.service import RepoInsightService

    _git(tree, "checkout", "--quiet", "--force", "--detach", task.base_commit)
    _git(tree, "clean", "-fdq", "-e", ".repo-insight")
    started = time.perf_counter()
    report = index_repository(tree)
    index_seconds = time.perf_counter() - started
    gold_files = sorted(task.gold_files)
    service = RepoInsightService(tree)
    try:
        conn = service.store.conn
        # The changed functions, by the map itself so every language counts: the
        # innermost function or class around each line the fix removed or edited.
        gold_fns: list[str] = []
        for path, spans in changed_lines(row["patch"]).items():
            rows = conn.execute("SELECT id, start_line, end_line FROM nodes WHERE file_path = ? "
                                "AND kind IN ('function', 'class')", (path,)).fetchall()
            for line in sorted({line for span in spans for line in _lines(span)}):
                around = [r for r in rows if r["start_line"] <= line <= r["end_line"]]
                if around:
                    best = min(around, key=lambda r: r["end_line"] - r["start_line"])["id"]
                    if best not in gold_fns:
                        gold_fns.append(best)
        places = locate(service, task.problem_statement.strip(), limit=LIMIT).get("start_at", [])
        files = [place["file"].split(":", 1)[0] for place in places]
        fns = [place["fqn"] for place in places]
        health = []
        for gold in gold_fns:
            node = conn.execute(
                "SELECT n.language, n.is_test, rt.parent, rt.reason FROM nodes n "
                "LEFT JOIN reading_tree rt ON rt.node_id = n.id WHERE n.id = ?", (gold,)).fetchone()
            health.append({"function": gold, "language": node["language"],
                           "unreached": node["parent"] == "<unreached>",
                           "reason": node["reason"], "is_test": bool(node["is_test"])})
    finally:
        service.store.close()
    return {
        "task": task.instance_id, "gold_files": gold_files, "gold_functions": gold_fns,
        "located_files": files, "located_functions": fns,
        "file_rank": _first_rank(files, set(gold_files)),
        "function_rank": _first_rank(fns, set(gold_fns)),
        "gold_health": health, "index_seconds": round(index_seconds, 1),
        "files_reparsed": report.files_seen - report.files_unchanged,
    }


def summarize(results: list[dict]) -> dict:
    n = len(results)
    with_fns = [r for r in results if r["gold_functions"]]

    def hits(key: str, k: int, rows: list[dict]) -> int:
        return sum(1 for r in rows if r[key] is not None and r[key] <= k)

    health = [h for r in results for h in r["gold_health"]]
    return {
        "tasks": n,
        "file_top1": hits("file_rank", 1, results), "file_top3": hits("file_rank", 3, results),
        "file_top10": hits("file_rank", 10, results),
        "tasks_with_functions": len(with_fns),
        "function_top3": hits("function_rank", 3, with_fns),
        "function_top10": hits("function_rank", 10, with_fns),
        "file_mrr": round(sum(1 / r["file_rank"] for r in results if r["file_rank"]) / max(n, 1), 3),
        "gold_functions": len(health),
        "gold_unreached": sum(1 for h in health if h["unreached"]),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m benchmarks.locate_eval", description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", required=True, type=Path)
    p.add_argument("--worktree", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--limit", type=int)
    args = p.parse_args(argv)
    os.environ.setdefault("REPO_INSIGHT_EMBED_BACKEND", "none")

    rows = [json.loads(line) for line in args.tasks.read_text(encoding="utf-8").splitlines() if line.strip()]
    tasks = [(row, task) for row in rows if (task := to_task(row)) is not None][: args.limit]
    repo = Path(tasks[0][0]["repo"])
    order = {sha: i for i, sha in enumerate(
        _git(repo, "log", "--first-parent", "--format=%H", "-n", "5000").split()[::-1])}
    tasks.sort(key=lambda pair: order.get(pair[1].base_commit, 0))
    if not (args.worktree / ".git").exists():
        args.worktree.parent.mkdir(parents=True, exist_ok=True)
        _git(repo, "worktree", "add", "--detach", "--force", str(args.worktree), tasks[0][1].base_commit)

    results = []
    with args.out.open("w", encoding="utf-8") as out:
        for row, task in tasks:
            result = evaluate(row, task, args.worktree)
            results.append(result)
            out.write(json.dumps(result) + "\n")
            out.flush()
            print(f"{task.instance_id}: file rank {result['file_rank']}, function rank "
                  f"{result['function_rank']}, index {result['index_seconds']} s", flush=True)
    summary = summarize(results)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
