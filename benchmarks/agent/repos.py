# benchmarks/agent/repos.py
"""Checkouts for benchmark tasks.

One partial clone per project, shared by all its tasks; one detached worktree
per task and arm, at the commit just before the fix. Only the treatment arm's
worktree gets a map, built before the agent's clock starts. Worktrees are made
when a task starts and removed when it ends, so disk use is bounded by how many
tasks run at once, not by the size of the benchmark (Django's map is 180 MB).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


def bench_dir() -> Path:
    """Where clones, worktrees and the dataset live: never inside this repository."""
    return Path(os.environ.get("REPO_INSIGHT_BENCH_DIR") or Path.home() / ".cache" / "repo-insight" / "bench")


_locks: dict[str, threading.RLock] = {}    # re-entrant: checkout() calls discard() and mirror()
_locks_guard = threading.Lock()


class CheckoutError(RuntimeError):
    pass


def source_url(repo: str) -> str:
    """'owner/name' means GitHub; a URL or an existing path is used as it is."""
    if "://" in repo or Path(repo).exists():
        return repo
    return f"https://github.com/{repo}.git"


def _git(*args: str, cwd: Path | None = None, timeout: int = 1800) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise CheckoutError(f"git {' '.join(args[:3])}…: {result.stderr.strip()[-300:]}")
    return result.stdout


def _lock(key: str) -> threading.RLock:
    with _locks_guard:
        return _locks.setdefault(key, threading.RLock())


def mirror(repo: str, root: Path | None = None) -> Path:
    """The shared clone for *repo*, made on first use. History without file
    contents: each checkout then fetches only the files that commit needs."""
    name = repo.rstrip("/").removesuffix(".git").replace("://", "_").replace("/", "__").strip("_")
    target = (root or bench_dir()) / "repos" / f"{name}.git"
    with _lock(str(target)):
        if not (target / "HEAD").exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f"  cloning {repo} …", file=sys.stderr)
            _git("clone", "--quiet", "--bare", "--filter=blob:none", source_url(repo), str(target))
    return target


def checkout(repo: str, commit: str, target: Path, root: Path | None = None) -> Path:
    """A clean detached worktree of *repo* at *commit*."""
    shared = mirror(repo, root)
    with _lock(str(shared)):
        discard(repo, target, root)
        try:
            _git("-C", str(shared), "cat-file", "-e", f"{commit}^{{commit}}")
        except CheckoutError:
            _git("-C", str(shared), "fetch", "--quiet", "--filter=blob:none", "origin", commit)
        target.parent.mkdir(parents=True, exist_ok=True)
        _git("-C", str(shared), "worktree", "add", "--quiet", "--detach", "--force", str(target), commit)
    return target


def discard(repo: str, target: Path, root: Path | None = None) -> None:
    shared = mirror(repo, root)
    with _lock(str(shared)):
        if target.exists():
            try:
                _git("-C", str(shared), "worktree", "remove", "--force", str(target))
            except CheckoutError:
                shutil.rmtree(target, ignore_errors=True)
        _git("-C", str(shared), "worktree", "prune")


def build_map(worktree: Path, embed: bool = False, summaries: str = "off",
              summary_limit: int | None = None) -> dict:
    """Index *worktree* the way a user would, in its own process. Returns timings.

    By default summaries stay the free kind (docstrings and generated outlines):
    that is what someone gets with no API key, and it is what the main arms
    measure. `summaries="local"` has a model on this machine write them, which is
    the written-summaries ablation. Either way it happens before the agent's clock.
    """
    started = time.perf_counter()
    command = [sys.executable, "-m", "repo_insight.cli", "index", str(worktree)]
    if not embed:
        command.append("--no-embed")
    result = subprocess.run(command, capture_output=True, text=True, timeout=3600, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise CheckoutError(f"index failed: {(result.stderr or result.stdout).strip()[-300:]}")
    info: dict = {"index_seconds": round(time.perf_counter() - started, 2)}

    if summaries != "off":
        began = time.perf_counter()
        command = [sys.executable, "-m", "repo_insight.cli", "summarize", str(worktree),
                   "--mode", summaries, "--yes"]
        if summary_limit:
            command += ["--limit", str(summary_limit)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=6 * 3600, encoding="utf-8", errors="replace")
        info["summarize_seconds"] = round(time.perf_counter() - began, 1)
        info["summarize_output"] = (result.stdout + result.stderr).strip()[-600:]
        if result.returncode != 0:
            raise CheckoutError(f"summarize --mode {summaries} failed: {info['summarize_output'][-300:]}")

    from repo_insight.store import GraphStore

    store = GraphStore.open_existing(worktree)
    try:
        stats = store.stats()
        written = {row[0] or "none": row[1] for row in store.conn.execute(
            "SELECT summary_source, COUNT(*) FROM nodes GROUP BY summary_source")}
    finally:
        store.close()
    info.update({"nodes": stats["nodes"], "edges": stats["edges"], "files": stats["files"],
                 "embedded": embed, "summaries": summaries, "summary_sources": written,
                 "map_mb": round(stats["db_size_bytes"] / 1e6, 1)})
    return info
