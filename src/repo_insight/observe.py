"""Calls seen running: `repo-insight observe -- <your test command>`. Python and Node.

Static analysis cannot see every call in Python: on Django's own suite, the map found
34% of the calls that actually ran, and a type checker (Pyright) 32%. The rest go
through operators (`__eq__`, `__getitem__`), dispatch, `getattr`, decorators and
registries. Running the tests once and recording caller -> callee settles them.

How: the command runs with a `sitecustomize` placed first on PYTHONPATH. Every Python
process it starts (forked workers too) runs cProfile, which records each caller ->
callee pair in C, and writes its table on exit. The tables are then mapped onto the
map's nodes by file and line and stored in `observed_calls`, apart from the edges, so
re-indexing keeps them. Nothing leaves the machine; only the user's own command runs.

Threads: Python 3.12+ profiles every thread; before 3.12 each new thread gets its
own profiler. An existing sitecustomize is chained, not replaced.

Node (JavaScript, TypeScript run through node, ts-node, tsx or a test runner on
node): NODE_OPTIONS preloads a script that starts V8's sampling profiler (every
50 us) and writes the call tree on exit. Every pair in it ran; calls shorter than
the interval can be missed, and worker threads are not sampled.
"""
from __future__ import annotations

import bisect
import glob
import json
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

    if sys.version_info < (3, 12):
        # Before 3.12 a profiler sees only the thread that enabled it (3.12's is built
        # on sys.monitoring and sees them all): give every new thread its own.
        import itertools, marshal, threading
        _live = {}
        _serial = itertools.count()         # thread idents are reused once a thread ends

        def _write_thread(prof, key, _out=_out):
            try:
                prof.snapshot_stats()
                with open(os.path.join(_out, "prof.%d.t%d" % (os.getpid(), key)), "wb") as handle:
                    marshal.dump(prof.stats, handle)
            except Exception:
                pass

        def _run(self, _original=threading.Thread.run):
            prof = cProfile.Profile()
            key = next(_serial)
            _live[key] = prof
            prof.enable()
            try:
                _original(self)
            finally:
                prof.disable()
                _live.pop(key, None)
                _write_thread(prof, key)

        def _dump_live():
            for key, prof in list(_live.items()):      # threads still running at exit
                _write_thread(prof, key)

        threading.Thread.run = _run
        atexit.register(_dump_live)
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

_NODE_HOOK = r"""// Written by repo-insight observe: sample this process's calls, write them on exit.
const dir = process.env.REPO_INSIGHT_OBSERVE_NODE_DIR;
if (dir) {
  try {
    const inspector = require("node:inspector");
    const fs = require("node:fs");
    const path = require("node:path");
    const session = new inspector.Session();
    session.connect();
    session.post("Profiler.enable");
    session.post("Profiler.setSamplingInterval", { interval: 50 });
    session.post("Profiler.start");
    process.on("exit", () => {
      // An in-process session answers synchronously, so this runs before exit.
      session.post("Profiler.stop", (error, result) => {
        if (!error && result && result.profile) {
          fs.writeFileSync(path.join(dir, `${process.pid}.cpuprofile`), JSON.stringify(result.profile));
        }
      });
    });
  } catch (error) {
    // Profiling must never stop the program.
  }
}
"""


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
        # Node: every process it starts preloads a script that samples its calls
        # (--cpu-prof itself is not allowed in NODE_OPTIONS).
        node_dir = out_dir / "node"
        node_dir.mkdir()
        (hook_dir / "ri-observe.cjs").write_text(_NODE_HOOK)
        env["REPO_INSIGHT_OBSERVE_NODE_DIR"] = str(node_dir)
        env["NODE_OPTIONS"] = " ".join(filter(None, [
            env.get("NODE_OPTIONS"), "--require", json.dumps(str(hook_dir / "ri-observe.cjs"))]))
        returncode = subprocess.call(command, cwd=cwd, env=env)
        profiles = sorted(glob.glob(str(out_dir / "prof.*")))
        node_profiles = sorted(glob.glob(str(node_dir / "*.cpuprofile")))
        report = ObserveReport(returncode=returncode,
                               processes=len({Path(p).name.split(".")[1] for p in profiles}) + len(node_profiles))
        if not profiles and not node_profiles:
            report.notes.append("no Python or Node process was profiled: does the command run either?")
            return report
        pairs = _pairs(profiles, repo_root)
        for (caller, callee), n in _node_pairs(node_profiles, repo_root).items():
            pairs[(caller, callee)] += n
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


def _node_pairs(profiles: list[str], repo_root: Path) -> dict[tuple[Key, Key], int]:
    """Caller -> callee from Node CPU profiles: each node of the sampled call tree is a
    function (file URL, 0-based first line, name) under its caller. Sampling misses
    calls shorter than the interval, so what is seen ran, and not everything that ran
    is seen."""
    from urllib.parse import unquote, urlparse
    root = str(repo_root.resolve()) + os.sep
    pairs: dict[tuple[Key, Key], int] = defaultdict(int)

    def key(frame: dict) -> Key | None:
        url = frame.get("url") or ""
        path = unquote(urlparse(url).path) if url.startswith("file:") else url
        if not path.startswith(root) or "/node_modules/" in path:
            return None
        return (path[len(root):], int(frame.get("lineNumber", -1)) + 1, frame.get("functionName") or "<anonymous>")

    for path in profiles:
        try:
            nodes = json.loads(Path(path).read_text()).get("nodes", [])
        except (OSError, ValueError):
            continue
        by_id = {node["id"]: node for node in nodes}
        for node in nodes:
            caller = key(node.get("callFrame", {}))
            if caller is None:
                continue
            for child_id in node.get("children", []):
                child = by_id.get(child_id)
                callee = key(child.get("callFrame", {})) if child else None
                if callee is not None and callee != caller:
                    pairs[(caller, callee)] += 1
    return pairs


def node_mapper(store: GraphStore):
    """A function from a code object's (file relative to the repo, first line, name) to its
    node: a function by the span holding its first line; a lambda or comprehension to the
    function around it; module code to the module. None when the map has nothing there."""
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
    return node


def _to_nodes(store: GraphStore, pairs) -> tuple[dict[tuple[str, str], int], int]:
    """Map code objects to nodes (see node_mapper)."""
    node = node_mapper(store)

    calls: dict[tuple[str, str], int] = defaultdict(int)
    unmapped = 0
    # Frames the map has no node for (an arrow function in a module-level handler
    # table, a lambda in a dict) are stepped over: their callers are linked to their
    # callees, so `dispatch -> <handler> -> slowSum` gives dispatch -> slowSum.
    into: dict[Key, list[tuple[Key, int]]] = defaultdict(list)
    out_of: dict[Key, list[tuple[Key, int]]] = defaultdict(list)
    for (caller, callee), n in pairs.items():
        src, dst = node(caller), node(callee)
        if src is not None and dst is not None:
            if src != dst:
                calls[(src, dst)] += n
            continue
        unmapped += 1
        if dst is None:
            into[callee].append((caller, n))
        if src is None:
            out_of[caller].append((callee, n))

    def mapped_callers(frame: Key, depth: int = 0) -> list[tuple[str, int]]:
        found = []
        for caller, n in into.get(frame, ()):
            src = node(caller)
            if src is not None:
                found.append((src, n))
            elif depth < 2:
                found += [(s, min(n, m)) for s, m in mapped_callers(caller, depth + 1)]
        return found

    for frame, callees in out_of.items():
        if node(frame) is not None:
            continue
        for callee, n in callees:
            dst = node(callee)
            if dst is None:
                continue
            for src, m in mapped_callers(frame):
                if src != dst:
                    calls[(src, dst)] += min(n, m)
    return dict(calls), unmapped

