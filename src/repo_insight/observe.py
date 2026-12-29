"""Calls seen running: `repo-insight observe -- <your test command>`. Python and Node.

Static analysis cannot see every call in Python: on Django's own suite, the map found
34% of the calls that actually ran, and a type checker (Pyright) 32%. The rest go
through operators (`__eq__`, `__getitem__`), dispatch, `getattr`, decorators and
registries. Running the tests once and recording caller -> callee settles them.

How (the recorders live with their languages, in languages/): the command runs
with a `sitecustomize` placed first on PYTHONPATH. Every Python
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
import os
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .paths import launchable
from .store import GraphStore, like_text

@dataclass
class ObserveReport:
    returncode: int
    processes: int = 0
    pairs_seen: int = 0                 # distinct caller -> callee pairs inside the repo
    calls_stored: int = 0               # ... between two nodes of the map (from this run)
    total_stored: int = 0               # total observed pairs now in the map
    merged: bool = False
    new_links: int = 0                  # not in the code's edges
    unmapped: int = 0
    notes: list[str] = field(default_factory=list)


def observe(store: GraphStore, command: list[str], cwd: str | Path | None = None, *,
            merge: bool = False, replace: bool = False) -> ObserveReport:
    """Run *command* with every recorder switched on (languages/); store the calls it made."""
    from .languages import registry
    from .languages.go import is_go_test_command
    repo_root = Path(store.repo_root)
    if is_go_test_command(command):
        return _observe_go(store, command, cwd, merge=merge, replace=replace)
    recorders = registry.recorders()
    with tempfile.TemporaryDirectory(prefix="ri-observe-") as tmp:
        hook_dir, out_dir = Path(tmp) / "hook", Path(tmp) / "out"
        hook_dir.mkdir()
        out_dir.mkdir()
        env = dict(os.environ)
        for recorder in recorders:
            recorder.prepare(hook_dir, out_dir, env)
        returncode = subprocess.call(launchable(command, env), cwd=cwd, env=env)
        report = ObserveReport(returncode=returncode)
        pairs: dict = defaultdict(int)
        for recorder in recorders:
            found, processes = recorder.pairs(out_dir, repo_root)
            report.processes += processes
            for key, n in found.items():
                pairs[key] += n
        if not report.processes:
            report.notes.append("no Python or Node process was profiled: does the command run either?")
            return report
    report.pairs_seen = len(pairs)
    calls, report.unmapped = _to_nodes(store, pairs)
    static = {(r["src"], r["dst"]) for r in store.conn.execute(
        "SELECT src, dst FROM edges WHERE kind = 'CALLS' AND external = 0")}
    report.new_links = sum(1 for key in calls if key not in static)
    report.calls_stored = len(calls)
    if merge and not replace:
        report.merged = True
        report.total_stored = store.merge_observed_calls(calls, " ".join(command))
    else:
        report.total_stored = store.replace_observed_calls(calls, " ".join(command))
    return report


def _is_full_go_suite(command: list[str]) -> bool:
    return any(arg in ("./...", "...", "all") for arg in command[2:])


def _go_package_test_ids(store: GraphStore, folders: set[str]) -> set[str]:
    found: set[str] = set()
    for folder in folders:
        prefix = like_text(folder + "/") if folder else ""
        rows = store.conn.execute(
            "SELECT id FROM nodes WHERE kind = 'function' AND is_test = 1 "
            "AND file_path LIKE ? ESCAPE '!' AND file_path NOT LIKE ? ESCAPE '!'",
            (prefix + "%!_test.go", prefix + "%/%"),
        )
        found.update(r["id"] for r in rows)
    return found


def _observe_go(store: GraphStore, command: list[str], cwd, *,
                merge: bool = False, replace: bool = False) -> ObserveReport:
    """`go test …`: each test run alone with -coverprofile; every function its covered
    blocks fall in is stored as reached by that test (a coverage link, labelled
    observed like a recorded call). Subpackage runs preserve other packages' coverage
    unless *replace* is set."""
    from .languages.go import covered_functions, go_modules, package_dir, run_go_tests, test_node
    repo_root = Path(store.repo_root)
    returncode, tests, _ = run_go_tests(command, repo_root, cwd=cwd)
    report = ObserveReport(returncode=returncode, processes=len(tests))
    if not tests:
        report.notes.append("no Go test ran: does the command reach any package with tests?")
        return report
    modules = go_modules(repo_root)
    calls: dict[tuple[str, str], int] = {}
    tested_folders: set[str] = set()
    for test in tests:
        folder = package_dir(test.package, modules)
        if folder is not None:
            tested_folders.add(folder)
        src = test_node(store, test, modules)
        if src is None:
            report.unmapped += 1
            continue
        for dst in covered_functions(store, test.covered):
            calls[(src, dst)] = 1
    report.pairs_seen = len(calls)
    static = {(r["src"], r["dst"]) for r in store.conn.execute(
        "SELECT src, dst FROM edges WHERE kind = 'CALLS' AND external = 0")}
    report.new_links = sum(1 for key in calls if key not in static)
    report.calls_stored = len(calls)
    use_scoped_merge = not replace and (merge or not _is_full_go_suite(command))
    if use_scoped_merge:
        report.merged = True
        clear_ids = _go_package_test_ids(store, tested_folders)
        report.total_stored = store.merge_observed_calls(
            calls, " ".join(command), clear_sources=clear_ids)
    else:
        report.total_stored = store.replace_observed_calls(calls, " ".join(command))
    return report


Key = tuple[str, int, str]                      # (file relative to the repo, first line, name)


def node_mapper(store: GraphStore):
    """A function from a code object's (file relative to the repo, first line, name) to its
    node: a function by the span holding its first line; a lambda or comprehension to the
    function around it; module code to the module. None when the map has nothing there."""
    spans: dict[str, list[tuple[int, int, str, str]]] = defaultdict(list)
    modules: dict[str, str] = {}
    test_modules: dict[str, str] = {}
    for row in store.conn.execute(
            "SELECT id, kind, name, file_path, start_line, end_line, is_test FROM nodes "
            "WHERE kind IN ('function', 'module')"):
        if row["kind"] == "module":
            modules[row["file_path"]] = row["id"]
            if row["is_test"]:
                test_modules[row["file_path"]] = row["id"]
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
            if found is None and anonymous:
                # In a test file an unnamed function outside every named one is a test
                # (`test("…", () => …)`): it is the file's code. Elsewhere it is stepped
                # over (a handler table's lambda links its caller to its callee).
                found = test_modules.get(fp)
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

