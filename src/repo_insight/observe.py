"""Calls seen running: `repo-insight observe -- <your test command>`.

Static analysis cannot see every call in Python: on Django's own suite, the map found
34% of the calls that actually ran, and a type checker (Pyright) 32%. The rest go
through operators (`__eq__`, `__getitem__`), dispatch, `getattr`, decorators and
registries. Running the tests once and recording caller -> callee settles them.

How: the command runs with a `sitecustomize` placed first on PYTHONPATH. Every Python
process it starts (forked workers too) runs cProfile, which records each caller ->
callee pair in C, and writes its table on exit. The tables are then mapped onto the
map's nodes by file and line and stored in `observed_calls`, apart from the edges, so
re-indexing keeps them. Nothing leaves the machine; only the user's own command runs.

Limits: Python only; threads other than each process's main thread are not profiled;
an existing sitecustomize is chained, not replaced.
"""
from __future__ import annotations

import bisect
import glob
import os
import pstats
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .store import GraphStore

_HOOK = '''\
# Written by repo-insight observe: profile this process, write the call table on exit.
import atexit, cProfile, os, signal, sys
from multiprocessing import util

_out = os.environ.get("REPO_INSIGHT_OBSERVE_DIR")
if _out:
    _prof = cProfile.Profile()

    def _dump(_prof=_prof, _out=_out):
        try:
            _prof.disable()
            _prof.dump_stats(os.path.join(_out, "prof.%d" % os.getpid()))
        except Exception:
            pass

    def _on_term(signum, frame, _dump=_dump):
        # Pool.terminate() and test-runner timeouts end workers with SIGTERM, which
        # skips exit handlers: write the table, then end as SIGTERM would have.
        _dump()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)

    def _in_worker(_p):
        # A multiprocessing worker clears the exit handlers it inherited: give it its own.
        util.Finalize(None, _dump, exitpriority=100)
        if signal.getsignal(signal.SIGTERM) in (signal.SIG_DFL, None):
            signal.signal(signal.SIGTERM, _on_term)

    atexit.register(_dump)
    util.Finalize(None, _dump, exitpriority=100)
    util.register_after_fork(_prof, _in_worker)
    _prof.enable()

# Chain to any sitecustomize this one shadows.
_here = os.path.dirname(os.path.abspath(__file__))
import importlib.machinery, importlib.util
_spec = importlib.machinery.PathFinder.find_spec(
    "sitecustomize", [p for p in sys.path if os.path.abspath(p or ".") != _here])
if _spec is not None and _spec.loader is not None:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
'''


@dataclass
class ObserveReport:
    returncode: int
    processes: int = 0
    pairs_seen: int = 0                 # distinct caller -> callee pairs inside the repo
    calls_stored: int = 0               # ... between two nodes of the map
    new_links: int = 0                  # not in the code's edges
    unmapped: int = 0
    notes: list[str] = field(default_factory=list)


def observe(store: GraphStore, command: list[str], cwd: str | Path | None = None) -> ObserveReport:
    """Run *command* with every Python process profiled; store the calls it made."""
    repo_root = Path(store.repo_root)
    with tempfile.TemporaryDirectory(prefix="ri-observe-") as tmp:
        hook_dir, out_dir = Path(tmp) / "hook", Path(tmp) / "out"
        hook_dir.mkdir()
        out_dir.mkdir()
        (hook_dir / "sitecustomize.py").write_text(_HOOK)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(hook_dir)] + [p for p in [env.get("PYTHONPATH")] if p])
        env["REPO_INSIGHT_OBSERVE_DIR"] = str(out_dir)
        returncode = subprocess.call(command, cwd=cwd, env=env)
        profiles = sorted(glob.glob(str(out_dir / "prof.*")))
        report = ObserveReport(returncode=returncode, processes=len(profiles))
        if not profiles:
            report.notes.append("no Python process was profiled: is the command a Python program?")
            return report
        pairs = _pairs(profiles, repo_root)
    report.pairs_seen = len(pairs)
    calls, report.unmapped = _to_nodes(store, pairs)
    static = {(r["src"], r["dst"]) for r in store.conn.execute(
        "SELECT src, dst FROM edges WHERE kind = 'CALLS' AND external = 0")}
    report.new_links = sum(1 for key in calls if key not in static)
    report.calls_stored = store.replace_observed_calls(calls, " ".join(command))
    return report


Key = tuple[str, int, str]                      # (file relative to the repo, first line, name)


def _pairs(profiles: list[str], repo_root: Path) -> dict[tuple[Key, Key], int]:
    root = str(repo_root.resolve()) + os.sep
    pairs: dict[tuple[Key, Key], int] = defaultdict(int)
    for path in profiles:
        try:
            stats = pstats.Stats(path).stats
        except Exception:
            continue
        for callee, (_, _, _, _, callers) in stats.items():
            if not callee[0].startswith(root):
                continue
            for caller, (_, ncalls, _, _) in callers.items():
                if caller[0].startswith(root):
                    pairs[((caller[0][len(root):], caller[1], caller[2]),
                           (callee[0][len(root):], callee[1], callee[2]))] += ncalls
    return pairs


def _to_nodes(store: GraphStore, pairs) -> tuple[dict[tuple[str, str], int], int]:
    """Map code objects to nodes: a function by its file and the span holding its first
    line; a lambda or comprehension to the function around it; module code to the module."""
    spans: dict[str, list[tuple[int, int, str, str]]] = defaultdict(list)
    modules: dict[str, str] = {}
    for row in store.conn.execute(
            "SELECT id, kind, name, file_path, start_line, end_line FROM nodes "
            "WHERE kind IN ('function', 'module')"):
        if row["kind"] == "module":
            modules[row["file_path"]] = row["id"]
        else:
            spans[row["file_path"]].append((row["start_line"], row["end_line"] or row["start_line"],
                                            row["id"], row["name"]))
    for items in spans.values():
        items.sort()
    starts = {fp: [s for s, _, _, _ in items] for fp, items in spans.items()}
    cache: dict[Key, str | None] = {}

    def node(key: Key) -> str | None:
        if key in cache:
            return cache[key]
        fp, line, name = key
        found = None
        if name == "<module>":
            found = modules.get(fp)
        else:
            anonymous = name.startswith("<")
            items = spans.get(fp, [])
            best = None
            # Up to 30 lines past *line*: a decorated function's code starts at its first
            # decorator, which may sit above the span the map gives it.
            for i in range(bisect.bisect_right(starts.get(fp, []), line + 30) - 1, -1, -1):
                s, e, node_id, node_name = items[i]
                holds = s <= line <= e or (not anonymous and node_name == name and 0 < s - line <= 30)
                if holds and (anonymous or node_name == name):
                    if best is None or e - s < best[1] - best[0]:
                        best = (s, e, node_id)
                if line - s > 5000:
                    break
            found = best[2] if best else None
        cache[key] = found
        return found

    calls: dict[tuple[str, str], int] = defaultdict(int)
    unmapped = 0
    for (caller, callee), n in pairs.items():
        src, dst = node(caller), node(callee)
        if src is None or dst is None:
            unmapped += 1
            continue
        if src != dst:
            calls[(src, dst)] += n
    return dict(calls), unmapped

