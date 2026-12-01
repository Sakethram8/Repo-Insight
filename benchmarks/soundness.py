# benchmarks/soundness.py
"""Is the map sound on a real repository? Two checks, both free and offline.

    python -m benchmarks.soundness REPO REV [REV ...] [--work DIR]

1. Every definition becomes a node. Python's own `ast` lists every class and
   function in each indexed .py file; each must be a node of the map (generated
   migrations, which the map skips, are left out).
2. Updating in place equals building afresh. A scratch worktree is checked out at
   the first REV and indexed; then each later REV is checked out and the map
   updated incrementally. The result is compared with a fresh build of the last
   REV, node for node and edge for edge.

On Django, 15 SWE-bench base commits (Nov 2026): every non-migration definition
present; after 14 updates, 41,561 nodes and 182,916 edges, no difference.
The repository itself is not touched: a detached worktree is added and removed.
"""
from __future__ import annotations

import argparse
import ast
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def _index(tree: Path, data: Path, rebuild: bool = False) -> float:
    env = {**os.environ, "REPO_INSIGHT_DATA_DIR": str(data), "REPO_INSIGHT_EMBED_BACKEND": "none"}
    start = time.perf_counter()
    subprocess.run([sys.executable, "-m", "repo_insight.cli", "index", str(tree), *(["--rebuild"] if rebuild else [])],
                   check=True, capture_output=True, env=env)
    return time.perf_counter() - start


def _db(data: Path) -> sqlite3.Connection:
    return sqlite3.connect(next(data.glob("maps/*/graph.db")))


def missing_definitions(tree: Path, data: Path) -> list[str]:
    """(file:line name) of every class or function `ast` finds and the map lacks."""
    conn = _db(data)
    files = [row[0] for row in conn.execute("SELECT path FROM files WHERE path LIKE '%.py'")]
    have = {(row[0], row[1]) for row in conn.execute(
        "SELECT file_path, start_line FROM nodes WHERE kind IN ('class', 'function')")}
    missing = []
    for rel in files:
        if "/migrations/" in f"/{rel}":
            continue
        try:
            tree_ = ast.parse((tree / rel).read_bytes())
        except (SyntaxError, ValueError, OSError):
            continue
        for node in ast.walk(tree_):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                lines = {node.lineno} | {d.lineno for d in node.decorator_list}
                if not any((rel, line) in have for line in lines):
                    missing.append(f"{rel}:{node.lineno} {node.name}")
    return missing


def _snapshot(data: Path) -> tuple[set, set]:
    conn = _db(data)
    nodes = set(conn.execute("SELECT id, kind, file_path, start_line, end_line FROM nodes"))
    edges = set(conn.execute("SELECT src, dst, kind, external, resolved FROM edges"))
    return nodes, edges


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("repo", type=Path)
    parser.add_argument("revs", nargs="+", help="revisions in order: the first is built, the rest replayed")
    parser.add_argument("--work", type=Path, help="scratch folder (default: a temporary one)")
    args = parser.parse_args(argv)
    work = args.work or Path(tempfile.mkdtemp(prefix="ri-soundness-"))
    tree = work / "tree"
    _git(args.repo, "worktree", "add", "--detach", "--force", str(tree), args.revs[0])
    try:
        live, fresh = work / "live", work / "fresh"
        print(f"build {args.revs[0][:10]}: {_index(tree, live, rebuild=True):.1f}s")
        for rev in args.revs[1:]:
            _git(tree, "checkout", "-q", "--detach", rev)
            print(f"update {rev[:10]}: {_index(tree, live):.1f}s")
        print(f"fresh build {args.revs[-1][:10]}: {_index(tree, fresh, rebuild=True):.1f}s")

        missing = missing_definitions(tree, fresh)
        print(f"\n1. definitions the map lacks: {len(missing)}")
        for item in missing[:10]:
            print("   ", item)
        (n_live, e_live), (n_fresh, e_fresh) = _snapshot(live), _snapshot(fresh)
        print(f"2. updated vs fresh: nodes {len(n_live)} / {len(n_fresh)}, edges {len(e_live)} / {len(e_fresh)}")
        diffs = [("nodes only updated", n_live - n_fresh), ("nodes only fresh", n_fresh - n_live),
                 ("edges only updated", e_live - e_fresh), ("edges only fresh", e_fresh - e_live)]
        for label, items in diffs:
            if items:
                print(f"   {label}: {len(items)}, e.g. {sorted(items)[:3]}")
        sound = not missing and not any(items for _, items in diffs)
        print("\nsound" if sound else "\nNOT sound")
        return 0 if sound else 1
    finally:
        _git(args.repo, "worktree", "remove", "--force", str(tree))
        if not args.work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
