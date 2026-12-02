# mcp/workflow.py
"""The three tools agents are offered: one call per question, plain text back.

    debug_context       an issue → the likeliest functions, each with its evidence, one
                        hop of callers and callees, and the test most about it. Read-only.
    trace_failing_test  the same, after running a failing test command with every test
                        profiled. It runs a command, so it is a tool of its own: a host
                        that approves tools by name never lets "always allow" on the
                        read-only search approve running commands too.
    inspect_symbol      one function or class: its source, and on request its callers and tests

Why so few: with five tools the descriptions cost ~650 tokens on every turn (the
original nineteen, ~2,000), agents chose plain search over locate, and never ran trace
(bench runs, Nov 2026).

Every suspect says how the map knows it:
    [runtime-trace]  it ran in a failing test
    [static-call]    the issue names it, names a function it calls, or names its file
    [inferred]       only its words or meaning are close to the issue's: check it
"""
from __future__ import annotations

import shlex
from typing import TYPE_CHECKING

from ..summarize.skeleton import extract_source
from .reading import STRUCTURE_SOURCES, _node, _resolve, rank_issue

if TYPE_CHECKING:
    from .service import RepoInsightService

TRACE_TIMEOUT = 120          # seconds a failing-test command may run
NEIGHBOURS = 3               # callers and callees shown per suspect
SOURCE_LINES = 400           # longer bodies are cut: inspect a method instead
OUTPUT_LINES = 15            # lines of a failing command's output shown

LEGEND = ("evidence: runtime-trace = ran in a failing test; static-call = the issue names it, "
          "a function it calls, or its file; inferred = similar words only, check it")


def _where(node) -> str:
    return f"{node.file_path}:{node.start_line}" if node is not None and node.file_path else "?"


def _test_id(node) -> str:
    """A runnable id: `tests/test_auth.py::TestAuth::test_x`, `./internal/store:TestFind`."""
    if node.language in ("python", "go") and node.qualname:
        from ..affected import _runnable
        return _runnable(node)
    return f"{node.id} ({_where(node)})"


def _top_test(service: "RepoInsightService", node_id: str) -> str:
    hits = service.graph.tests_reaching(node_id, limit=1)
    return _test_id(hits[0].node) if hits and hits[0].node is not None else "-"


def _callers(service: "RepoInsightService", node_id: str, limit: int) -> list[str]:
    out = []
    for hit in service.graph.blast_radius(node_id, max_depth=1):
        if hit.node is None or hit.node.is_test:
            continue
        out.append(f"{hit.id} ({_where(hit.node)})" + (f" [{hit.link}]" if hit.link != "code" else ""))
        if len(out) >= limit:
            break
    return out


def _callees(service: "RepoInsightService", node_id: str, limit: int) -> list[str]:
    edges = sorted((e for e in service.graph.out.get(node_id, ())
                    if e.kind in ("CALLS", "INITS") and not e.external),
                   key=lambda e: (e.first_seq is None, e.first_seq or 0))
    names = []
    for edge in edges:
        if edge.dst not in names and service.graph.node(edge.dst) is not None:
            names.append(edge.dst)
        if len(names) >= limit:
            break
    return names


def _evidence(node_id: str, sources: dict[str, set[str]], ran_failing: dict[str, int]) -> str:
    if ran_failing.get(node_id):
        return "runtime-trace"
    if sources.get(node_id, set()) & set(STRUCTURE_SOURCES):
        return "static-call"
    return "inferred"


def _max_results(value) -> int:
    return max(1, min(int(value), 10))


def debug_context(service: "RepoInsightService", issue_text: str, max_results: int = 5) -> str:
    """Where an issue's bug likely is, from the issue alone. Runs nothing."""
    max_results = _max_results(max_results)
    ordered, sources, _ = rank_issue(service, issue_text, limit=max(max_results, 10))
    return _suspects(service, [], ordered, sources, {}, max_results)


def trace_failing_test(service: "RepoInsightService", issue_text: str, failing_test_cmd: str,
                       max_results: int = 5) -> str:
    """Run *failing_test_cmd* with every test profiled, then rank what the failing tests
    ran together with the issue's words."""
    from ..paths import child_env
    from ..trace import trace
    max_results = _max_results(max_results)
    try:
        command = shlex.split(failing_test_cmd or "")
    except ValueError as exc:
        return f"error: could not read failing_test_cmd: {exc}"
    if not command:
        return "error: failing_test_cmd is empty"
    ordered, sources, _ = rank_issue(service, issue_text, limit=max(max_results, 10))
    # The command came from an agent: it starts without the server's keys and tokens.
    report = trace(service.store, command, cwd=service.repo_root, shown=max_results,
                   text=ordered[:50], capture=True, timeout=TRACE_TIMEOUT, env=child_env())
    # TODO(#4): this is the worker thread's own service (workspace.py SLOW_TOOLS), so
    # the event-loop service's caches are not dropped. Harmless while trace writes only
    # meta keys; if trace ever stores graph or observed-call data, invalidate the main
    # service too (e.g. bump RepoState._generation after a slow tool).
    service.invalidate()                         # trace stored what it ran
    failing = report.failing
    lines = [f"trace: {report.tests} tests ran, {len(failing)} failed"
             + (": " + ", ".join(failing[:3]) + (" …" if len(failing) > 3 else "") if failing else "")]
    lines += [f"note: {note}" for note in report.notes]
    if report.output and (failing or not report.tests):
        tail = [line for line in report.output.splitlines() if line.strip()][-OUTPUT_LINES:]
        lines += ["output (last lines):"] + ["  " + line[:200] for line in tail]
    ranked, ran_failing = ordered, {}
    if report.suspects:
        ranked = [s.id for s in report.suspects]
        ran_failing = {s.id: s.failing_ran for s in report.suspects}
    return _suspects(service, lines, ranked, sources, ran_failing, max_results)


def _suspects(service: "RepoInsightService", lines: list[str], ranked: list[str],
              sources: dict[str, set[str]], ran_failing: dict[str, int], max_results: int) -> str:
    ranked = [n for n in ranked if _node(service, n) is not None][:max_results]
    if not ranked:
        lines.append("no suspects: try the words the code would use, or trace_failing_test "
                     "with a failing test command")
        return "\n".join(lines)

    lines.append("# suspects: evidence | symbol | file:line | top test")
    for i, node_id in enumerate(ranked, 1):
        node = _node(service, node_id)
        lines.append(f"{i}. [{_evidence(node_id, sources, ran_failing)}] | {node_id} | "
                     f"{_where(node)} | {_top_test(service, node_id)}")
        if node.summary:
            lines.append(f"   {node.summary[:120]}")
        callers = _callers(service, node_id, NEIGHBOURS)
        if callers:
            lines.append("   callers: " + ", ".join(callers))
        callees = _callees(service, node_id, NEIGHBOURS)
        if callees:
            lines.append("   calls: " + ", ".join(callees))
    lines.append(LEGEND)
    return "\n".join(lines)


def inspect_symbol(service: "RepoInsightService", symbol_id: str, include_source: bool = True,
                   include_callers: bool = False, include_tests: bool = False) -> str:
    node_id, error = _resolve(service, symbol_id)
    if error or node_id is None:
        did = (error or {}).get("did_you_mean")
        return (f"error: '{symbol_id}' is not in the map; "
                + (f"did you mean: {', '.join(did)}" if did else
                   "call debug_context with words from the issue to find it"))
    node = _node(service, node_id)
    head = f"{node_id} | {node.kind} | " + (f"{node.file_path}:{node.start_line}-{node.end_line}"
                                           if node.file_path else "?")
    lines = [head]
    if node.summary:
        lines.append(node.summary[:200])
    tracked = node.kind in ("function", "class")
    untracked = f"only tracked for functions and classes (this is a {node.kind})"
    if include_callers:
        callers = _callers(service, node_id, 10) if tracked else None
        lines.append("callers: " + (untracked if not tracked else
                                    ", ".join(callers) if callers else "none in the map"))
    if include_tests:
        tests = [_test_id(hit.node) for hit in service.graph.tests_reaching(node_id, limit=5)
                 if hit.node is not None] if tracked else None
        lines.append("tests: " + (untracked if not tracked else
                                  ", ".join(tests) if tests else "none reach it in the map"))
    if include_source:
        source = extract_source(node, service.repo_root, max_lines=SOURCE_LINES) \
            if node.file_path else None
        if source is None:
            lines.append(f"(could not read {node.file_path})")
        else:
            # Each line with its number in the file, so an edit can be anchored without
            # reading the file again.
            first = max(node.start_line or 1, 1)
            lines += [f"{first + i}: {line}" for i, line in enumerate(source.splitlines())]
            total = (node.end_line or first) - first + 1
            if total > SOURCE_LINES:
                lines.append(f"… {total - SOURCE_LINES} more lines; inspect one of its methods")
    return "\n".join(lines)
