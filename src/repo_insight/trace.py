"""Where is the bug? `repo-insight trace --issue "..." -- <test command>`.

Run a reproduction (a failing test) together with tests near it that pass. Every test is
profiled on its own, so each function gets a spectrum: how many failing tests ran it and
how many passing ones did. A function the failing tests run and the passing ones rarely
do is suspicious (Ochiai: ef / sqrt(failing x (ef + ep))). That ranking is fused with
reading the issue (locate) by reciprocal rank.

Why both: on 202 Django tasks (SWE-bench Verified; the task's own new test as the
reproduction, its neighbours as passing tests), the function the real fix changed was
first 81 times and in the top three 112 times from the issue text alone; 29 / 54 from the
spectrum alone; 90 / 136 fused. Keeping only text results that the failing test ran was
worse (80 / 111): a fix often adds code the failing test never reached.

Tests are found in unittest (TestCase.run: Django's runner, unittest, nose-style) and
pytest (a plugin loaded through PYTEST_PLUGINS). Each finished test appends one line to a
file, so forked and pooled workers are covered. Python only.
"""
from __future__ import annotations

import glob
import json
import math
import os
import subprocess
import signal
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional

from .languages.base import repo_relative
from .paths import launchable
from .store import GraphStore

RRF_K = 60
SHOWN = 10

_STATE = '''\
# Written by repo-insight trace: one profile per test, one line per finished test.
import cProfile, json, os
DIR = os.environ.get("REPO_INSIGHT_TRACE_DIR")


def record(test_id, failed, prof):
    if not DIR:
        return
    try:
        prof.create_stats()
        line = json.dumps({"test": test_id, "failed": bool(failed),
                           "functions": [list(k) for k in prof.stats]})
        with open(os.path.join(DIR, "tests.%d.jsonl" % os.getpid()), "a") as handle:
            handle.write(line + "\\n")
    except Exception:
        pass
'''

_SITECUSTOMIZE = '''\
# Written by repo-insight trace: profile each unittest test on its own.
import os, sys
if os.environ.get("REPO_INSIGHT_TRACE_DIR"):
    import cProfile, unittest
    import ri_trace_state

    _run = unittest.TestCase.run

    def _traced_run(self, result=None, _run=_run):
        # Under pytest the "result" is pytest's own object: its plugin records the test.
        if result is None or not hasattr(result, "failures") or not hasattr(result, "errors"):
            return _run(self, result)
        before = len(result.failures) + len(result.errors)
        prof = cProfile.Profile()
        prof.enable()
        try:
            return _run(self, result)
        finally:
            prof.disable()
            ri_trace_state.record(self.id(), len(result.failures) + len(result.errors) > before, prof)

    unittest.TestCase.run = _traced_run

_here = os.path.dirname(os.path.abspath(__file__))
import importlib.machinery, importlib.util
_spec = importlib.machinery.PathFinder.find_spec(
    "sitecustomize", [p for p in sys.path if os.path.abspath(p or ".") != _here])
if _spec is not None and _spec.loader is not None:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
'''

_PYTEST_PLUGIN = '''\
# Written by repo-insight trace: profile each pytest test's call on its own.
import cProfile
import pytest
import ri_trace_state

_profiles = {}


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    prof = cProfile.Profile()
    _profiles[item.nodeid] = prof
    prof.enable()
    try:
        yield
    finally:
        prof.disable()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    if call.when == "call" and item.nodeid in _profiles:
        report = outcome.get_result()
        ri_trace_state.record(item.nodeid, report.failed, _profiles.pop(item.nodeid))
'''


@dataclass
class Suspect:
    id: str
    file: str
    summary: Optional[str]
    failing_ran: int                 # failing tests that ran it
    passing_ran: int                 # passing tests that ran it
    ochiai: float
    text_rank: Optional[int]         # where reading the issue put it (1-based)

    def to_dict(self) -> dict:
        data = {"fqn": self.id, "file": self.file, "ran_in_failing": f"{self.failing_ran}",
                "ran_in_passing": f"{self.passing_ran}", "suspicion": round(self.ochiai, 2)}
        if self.text_rank:
            data["issue_rank"] = self.text_rank
        if self.summary:
            data["summary"] = self.summary
        return data


@dataclass
class TraceReport:
    returncode: int
    tests: int = 0
    failing: list[str] = field(default_factory=list)
    suspects: list[Suspect] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    output: str = ""                 # the command's output, when captured
    not_started: str = ""            # why the command could not be started at all


OUTPUT_KEPT = 20_000


def _run(command: list[str], cwd, env: dict, capture: bool, timeout: Optional[float]
         ) -> tuple[int, str, bool]:
    """(exit code, output, timed out). Captured, the command reads nothing (an MCP server's
    stdin and stdout carry its protocol) and its whole process group goes on timeout."""
    command = launchable(command, env)
    if not capture and timeout is None:
        return subprocess.call(command, cwd=cwd, env=env), "", False
    kwargs = dict(cwd=cwd, env=env, start_new_session=True)
    if capture:
        kwargs.update(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    process = subprocess.Popen(command, **kwargs)
    try:
        out, _ = process.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, AttributeError):   # no killpg on Windows
            process.kill()
        out, _ = process.communicate()
        timed_out = True
    text = (out or b"").decode("utf-8", "replace") if capture else ""
    return (process.returncode if not timed_out else -9), text[-OUTPUT_KEPT:], timed_out


def trace(store: GraphStore, command: list[str], issue: Optional[str] = None,
          cwd: str | Path | None = None, shown: int = SHOWN, *, text: Optional[list[str]] = None,
          capture: bool = False, timeout: Optional[float] = None,
          env: Optional[Mapping[str, str]] = None) -> TraceReport:
    """Run *command* with every test profiled; rank where the failure most likely lives.

    *text* is a ranking from the issue already made (else locate makes one from *issue*);
    *capture* keeps the command's output in the report instead of passing it through;
    *env* is the environment the command starts from (default: this process's). The CLI
    passes its user's own; a command an agent wrote gets paths.child_env(), without keys."""
    from .observe import node_mapper
    repo_root = Path(store.repo_root).resolve()
    go_ran = _go_spectrum(store, command, repo_root, cwd, timeout, env)
    if isinstance(go_ran, TraceReport):
        return go_ran
    if go_ran is not None:
        return _rank(store, repo_root, go_ran, issue, text, shown, command)
    with tempfile.TemporaryDirectory(prefix="ri-trace-") as tmp:
        hook, out = Path(tmp) / "hook", Path(tmp) / "out"
        hook.mkdir()
        out.mkdir()
        (hook / "ri_trace_state.py").write_text(_STATE, encoding="utf-8")
        (hook / "sitecustomize.py").write_text(_SITECUSTOMIZE, encoding="utf-8")
        (hook / "ri_trace_pytest.py").write_text(_PYTEST_PLUGIN, encoding="utf-8")
        env = dict(os.environ if env is None else env)
        env["PYTHONPATH"] = os.pathsep.join([str(hook)] + [p for p in [env.get("PYTHONPATH")] if p])
        env["PYTEST_PLUGINS"] = ",".join([p for p in [env.get("PYTEST_PLUGINS")] if p] + ["ri_trace_pytest"])
        env["REPO_INSIGHT_TRACE_DIR"] = str(out)
        try:
            returncode, output, timed_out = _run(command, cwd, env, capture, timeout)
        except OSError as exc:
            return _not_started(command, exc.strerror or exc)
        records = []
        for path in sorted(glob.glob(str(out / "tests.*.jsonl"))):
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue
    relative = repo_relative(Path(repo_root))
    node = node_mapper(store)
    ran: dict[str, set[str]] = {}
    failed: dict[str, bool] = {}
    for rec in records:
        fns = set()
        for path, line, name in rec["functions"]:
            rel = relative(path)
            if rel is not None:
                found = node((rel, int(line), name))
                if found:
                    fns.add(found)
        ran[rec["test"]] = fns
        failed[rec["test"]] = rec["failed"]
    notes = [f"stopped after {timeout:.0f} s; only tests finished by then count"] if timed_out else []
    return _rank(store, repo_root, (returncode, output, ran, failed, notes), issue, text, shown, command)


def _not_started(command: list[str], why) -> TraceReport:
    message = f"could not run {command[0]}: {why}"
    return TraceReport(returncode=127, notes=[message], not_started=message)


def _go_spectrum(store, command, repo_root, cwd, timeout, env=None):
    """For `go test …`: each test's outcome, then the functions its own coverage ran."""
    from .languages.go import covered_functions, go_modules, is_go_test_command, run_go_tests
    if not is_go_test_command(command):
        return None
    try:
        returncode, tests, output = run_go_tests(command, repo_root, cwd=cwd, timeout=timeout,
                                                 env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        return _not_started(command, getattr(exc, "strerror", None) or exc)
    ran = {f"{t.package}.{t.name}": covered_functions(store, t.covered) for t in tests}
    failed = {f"{t.package}.{t.name}": t.failed for t in tests}
    return returncode, output[-OUTPUT_KEPT:], ran, failed, []


def _rank(store, repo_root, spectrum, issue, text, shown, command) -> TraceReport:
    returncode, output, ran, failed, notes = spectrum
    report = TraceReport(returncode=returncode, tests=len(ran), output=output, notes=list(notes))
    if not ran:
        report.notes.append("no test was seen: run tests through pytest, unittest or go test; "
                            "a test that imports what the fix adds cannot load yet")
        if not issue and not text:
            return report
    records = ran
    failing = [t for t, f in failed.items() if f]
    report.failing = failing
    if records and not failing:
        report.notes.append("no test failed: the reproduction should fail before the fix")
    ef: dict[str, int] = defaultdict(int)
    ep: dict[str, int] = defaultdict(int)
    for test, fns in ran.items():
        for fn in fns:
            (ef if failed[test] else ep)[fn] += 1
    is_test = {r[0] for r in store.conn.execute("SELECT id FROM nodes WHERE is_test = 1")}
    ochiai = {fn: ef[fn] / math.sqrt(len(failing) * (ef[fn] + ep[fn]))
              for fn in ef if fn not in is_test and failing}
    spectrum = sorted(ochiai, key=lambda f: (-ochiai[f], f))
    text = list(text or [])
    if issue and not text:
        from .mcp.reading import locate
        from .mcp.service import RepoInsightService
        service = RepoInsightService(repo_root, store=store)
        text = [p["fqn"] for p in locate(service, issue, limit=50).get("start_at", [])]
    score: dict[str, float] = defaultdict(float)
    for order in (text, spectrum):
        for i, fn in enumerate(order):
            score[fn] += 1 / (RRF_K + i + 1)
    ranked = sorted(score, key=lambda f: -score[f])[:shown]
    nodes = store.get_nodes(ranked)
    for fn in ranked:
        n = nodes.get(fn)
        report.suspects.append(Suspect(
            id=fn, file=f"{n.file_path}:{n.start_line}" if n else "", summary=n.summary if n else None,
            failing_ran=ef.get(fn, 0), passing_ran=ep.get(fn, 0), ochiai=ochiai.get(fn, 0.0),
            text_rank=text.index(fn) + 1 if fn in text else None))
    store.set_meta("trace_command", json.dumps(command))
    store.set_meta("trace_failing", json.dumps(failing[:50]))
    store.commit()
    return report
