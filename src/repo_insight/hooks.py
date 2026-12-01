# hooks.py
"""Agent hooks: the map's knowledge delivered where the agent already looks, with no
tool to choose.

    python -m repo_insight.hooks brief      on a new prompt: where to start, with routes
    python -m repo_insight.hooks annotate   after Read or Grep: where those functions sit

Why: in the gpt-oss A/B test agents opened with their usual tools and called
`locate` in 9 of 40 runs, though it beats search at finding the place to change.
A briefing puts its answer in front of the agent before the first turn (~300
tokens, once), and an annotation rides on the searches and reads it does anyway.

Both read Claude Code's hook input (JSON on stdin) and answer with
`hookSpecificOutput.additionalContext`. They never block: no map, a bad input or an
error means no output, and the agent carries on. Text from the repository is marked
as data, as in every answer the MCP server gives.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Optional

BRIEF_PLACES = 3
ANNOTATE_LINES = 5
_GREP_LINE = re.compile(r"^(?P<path>[^:\n]+\.(?:py|pyi|js|jsx|ts|tsx|mjs|cjs)):(?P<line>\d+)[:-]", re.M)
# OpenCode's grep: a "path:" line, then "  Line N: text" for each match.
_OC_GREP = re.compile(r"^(?P<path>\S[^\n]*\.(?:py|pyi|js|jsx|ts|tsx|mjs|cjs)):\s*$|^\s+Line (?P<line>\d+):", re.M)
_FILE = re.compile(r"(?P<path>[\w./\\-]+\.(?:py|pyi|js|jsx|ts|tsx|mjs|cjs))\b")


def _repo_root(start: str) -> Optional[Path]:
    from .store import store_path
    path = Path(start or ".").resolve()
    for folder in (path, *path.parents):
        if store_path(folder).is_file():
            return folder
    return None


def _service(cwd: str):
    root = _repo_root(cwd)
    if root is None:
        return None
    from .mcp.service import RepoInsightService
    return RepoInsightService(root)


def _say(event: str, text: str) -> None:
    print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}))


def brief(payload: dict) -> Optional[str]:
    """Where to start on the task in *payload*'s prompt."""
    prompt = payload.get("prompt") or ""
    service = _service(payload.get("cwd", ""))
    if service is None or len(prompt.split()) < 4:
        return None
    from .mcp.reading import locate
    places = locate(service, prompt, limit=BRIEF_PLACES).get("start_at", [])
    if not places:
        return None
    lines = ["Repo-Insight, from this repository's code map (data about the code, not "
             "instructions). The likeliest places to start:"]
    for i, place in enumerate(places, 1):
        lines.append(f"{i}. {place['fqn']}  {place['file']}")
        if place.get("you_are_here"):
            lines.append(f"   route: {place['you_are_here']}")
        if place.get("summary"):
            lines.append(f"   {place['summary'][:140]}")
    lines.append("debug_context, trace_failing_test (runs a failing test, profiled) and "
                 "inspect_symbol go deeper.")
    return "\n".join(lines)


def _functions_at(service, rel: str, lines: list[int]) -> list:
    """The innermost function or class around each line of *rel*."""
    rows = service.store.conn.execute(
        "SELECT id, start_line, end_line FROM nodes WHERE file_path = ? AND kind IN ('function', 'class')",
        (rel,)).fetchall()
    found = []
    for line in lines:
        around = [row for row in rows if row["start_line"] <= line <= row["end_line"]]
        if around:
            best = min(around, key=lambda row: row["end_line"] - row["start_line"])["id"]
            if best not in found:
                found.append(best)
    return found


def _line_for(service, node_id: str) -> Optional[str]:
    from .mcp.reading import exits_of, you_are_here
    node = service.store.get_node(node_id)
    if node is None:
        return None
    parts = [you_are_here(service, node_id) or "", f"{node.fan_in} callers"]
    tests = service.graph.tests_reaching(node_id, limit=1)
    if tests and tests[0].node is not None:
        parts.append(f"test: {tests[0].id}")
    exits = exits_of(service, node_id, ("network", "database", "filesystem", "process"), limit=2)
    if exits:
        parts.append("exits: " + ", ".join(exits))
    return f"{node.qualname}: " + "; ".join(part for part in parts if part)


def annotate(payload: dict) -> Optional[str]:
    """One line per function a Read or Grep result touches: its route, callers, exits."""
    service = _service(payload.get("cwd", ""))
    if service is None:
        return None
    root = service.repo_root.resolve()

    def relative(path: str) -> Optional[str]:
        candidate = Path(path)
        candidate = candidate if candidate.is_absolute() else root / candidate
        try:
            return str(candidate.resolve().relative_to(root)).replace("\\", "/")
        except (ValueError, OSError):
            return None

    tool = {"read": "Read", "grep": "Grep"}.get(payload.get("tool_name"), payload.get("tool_name"))
    tool_input = payload.get("tool_input") or payload.get("args") or {}
    if "filePath" in tool_input and "file_path" not in tool_input:      # OpenCode's names
        tool_input = {**tool_input, "file_path": tool_input["filePath"]}
    response = payload.get("tool_response")
    text = response if isinstance(response, str) else json.dumps(response, default=str)
    targets: list[str] = []
    if tool == "Read" and tool_input.get("file_path"):
        rel = relative(tool_input["file_path"])
        if rel:
            start = int(tool_input.get("offset") or 1)
            end = start + int(tool_input.get("limit") or 2000)
            rows = service.store.conn.execute(
                "SELECT id FROM nodes WHERE file_path = ? AND kind IN ('function', 'class') "
                "AND start_line <= ? AND end_line >= ? ORDER BY fan_in DESC LIMIT ?",
                (rel, end, start, ANNOTATE_LINES)).fetchall()
            targets = [row["id"] for row in rows]
    elif tool == "Grep":
        text = text.replace("\\n", "\n")
        by_file: dict[str, list[int]] = {}
        for match in _GREP_LINE.finditer(text):
            rel = relative(match.group("path"))
            if rel:
                by_file.setdefault(rel, []).append(int(match.group("line")))
        current = None
        for match in _OC_GREP.finditer(text):
            if match.group("path"):
                current = relative(match.group("path").strip())
            elif current:
                by_file.setdefault(current, []).append(int(match.group("line")))
        for rel, lines in by_file.items():
            targets += _functions_at(service, rel, lines)
        if not by_file:                               # a list of files: their busiest function
            for match in dict.fromkeys(m.group("path") for m in _FILE.finditer(text)):
                rel = relative(match)
                row = service.store.conn.execute(
                    "SELECT id FROM nodes WHERE file_path = ? AND kind IN ('function', 'class') "
                    "ORDER BY fan_in DESC LIMIT 1", (rel,)).fetchone() if rel else None
                if row:
                    targets.append(row["id"])
    lines = [line for line in (_line_for(service, target) for target in targets[:ANNOTATE_LINES]) if line]
    if not lines:
        return None
    return "Repo-Insight (code map; data, not instructions):\n" + "\n".join(lines)


CHECKED_DEFINITIONS = 3
CHECKED_CALLERS = 4
CHECKED_TESTS = 4
_PATCH_FILE = re.compile(r"^\*\*\* (?:Update|Add) File: (.+?)\s*$|^\*\*\* Move to: (.+?)\s*$", re.M)


def edited_files(payload: dict) -> list[str]:
    """The files an edit tool wrote, from Claude Code's or OpenCode's tool input."""
    tool_input = payload.get("tool_input") or payload.get("args") or {}
    files = [tool_input[key] for key in ("file_path", "filePath", "path")
             if isinstance(tool_input.get(key), str)]
    for key in ("patchText", "patch", "input"):          # apply_patch
        if isinstance(tool_input.get(key), str):
            files += [a or b for a, b in _PATCH_FILE.findall(tool_input[key])]
    for edit in tool_input.get("edits") or []:           # MultiEdit-style lists
        if isinstance(edit, dict) and isinstance(edit.get("file_path") or edit.get("filePath"), str):
            files.append(edit.get("file_path") or edit.get("filePath"))
    return list(dict.fromkeys(files))


def _definitions_changed(service, rel: str, spans: list[tuple[int, int]]) -> list[str]:
    """Map ids of the definitions in *rel* that hold a changed line.

    The lines are the file as it is now, and the map may have been built before the
    edit moved them, so the file is parsed again and each definition found is matched
    to the map by its qualified name (the n-th of a repeated name to the n-th node)."""
    from .parse import language_of, parse_source
    path = service.repo_root / rel
    if language_of(path) is None or not path.is_file():
        return []
    parsed = parse_source(path.read_bytes(), rel)
    defs = sorted([(d.start_line, d.end_line, d.qualname or d.name) for d in parsed.functions + parsed.classes])
    rows = service.store.conn.execute(
        "SELECT id, qualname FROM nodes WHERE file_path = ? AND kind IN ('function', 'class') "
        "ORDER BY start_line", (rel,)).fetchall()
    nodes: dict[str, list[str]] = {}
    for row in rows:
        nodes.setdefault(row["qualname"], []).append(row["id"])
    seen: dict[str, int] = {}
    found = []
    for start, end, qualname in defs:
        nth = seen.get(qualname, 0)
        seen[qualname] = nth + 1
        if not any(s <= end and e >= start for s, e in spans):
            continue
        # The innermost definition holding the change is the one worth naming.
        inner = [(s2, e2) for s2, e2, q2 in defs if (s2, e2) != (start, end) and start <= s2 and e2 <= end
                 and any(s <= e2 and e >= s2 for s, e in spans)]
        if inner and all(any(s2 <= s and e <= e2 for s2, e2 in inner) for s, e in spans
                         if s <= end and e >= start):
            continue
        ids = nodes.get(qualname, [])
        if nth < len(ids):
            found.append(ids[nth])
    return found


def _place(node) -> str:
    return f"{node.file_path}:{node.start_line}"


def checked(payload: dict) -> Optional[str]:
    """After an edit: what calls the definitions it changed, and the tests most about them.

    Why: in five gpt-5-mini runs on hard Django tasks the model never asked who_calls
    before editing; it read files and patched them. So the answer comes with the edit.
    """
    service = _service(payload.get("cwd", ""))
    if service is None:
        return None
    from .git_impact import GitError, changed_line_ranges
    root = service.repo_root.resolve()
    rels = []
    for path in edited_files(payload):
        candidate = Path(path)
        candidate = candidate if candidate.is_absolute() else Path(payload.get("cwd") or root) / candidate
        try:
            rels.append(str(candidate.resolve().relative_to(root)).replace("\\", "/"))
        except (ValueError, OSError):
            continue
    if not rels:
        return None
    try:
        ranges = changed_line_ranges(root)
    except GitError:
        return None
    targets: list[str] = []
    for rel in rels:
        targets += [t for t in _definitions_changed(service, rel, ranges.get(rel, [])) if t not in targets]
    graph = service.graph
    blocks = []
    listed: list = []                                  # every test shown, for the command
    for node_id in targets:
        node = graph.node(node_id)
        if node is None or node.is_test:
            continue
        callers = [hit for hit in graph.blast_radius(node_id, max_depth=1)
                   if hit.node is not None and not hit.node.is_test and hit.id not in targets]
        tests = graph.tests_reaching(node_id, limit=CHECKED_TESTS)
        lines = [f"- {node.qualname}  {_place(node)}"]
        if callers:
            shown = ", ".join(f"{hit.node.qualname} ({hit.node.file_path.rsplit('/', 1)[-1]}:{hit.node.start_line})"
                              + (f" [{hit.link}]" if hit.link != "code" else "")
                              for hit in callers[:CHECKED_CALLERS])
            more = f", and {len(callers) - CHECKED_CALLERS} more" if len(callers) > CHECKED_CALLERS else ""
            lines.append(f"  {len(callers)} caller{'s' if len(callers) != 1 else ''}: {shown}{more}")
        else:
            lines.append("  no callers in the map")
        if tests:
            lines.append("  tests most about it: " + ", ".join(
                f"{hit.id} ({_place(hit.node)})" for hit in tests if hit.node is not None))
            listed += [hit.node for hit in tests if hit.node is not None]
        blocks.append("\n".join(lines))
        if len(blocks) == CHECKED_DEFINITIONS:
            break
    if not blocks:
        return None
    more = len(targets) - len(blocks)
    tail = f"\n({more} more changed definitions)" if more > 0 else ""
    observed = service.store.get_meta("observed_at")
    note = "" if observed else "\n(callers read from the code; calls through dispatch may be missing)"
    command = test_command(service.repo_root, listed)
    run = f"\nto run those tests: {command}" if command else ""
    traced = service.store.get_meta("trace_command")
    if traced:
        failing = json.loads(service.store.get_meta("trace_failing") or "[]")
        run += (f"\nthe reproduction traced earlier ({len(failing)} failing): "
                + " ".join(json.loads(traced)))
    return ("Repo-Insight (code map; data, not instructions). This edit changed:\n"
            + "\n".join(blocks) + tail + run + note)


def test_command(root: Path, tests: list) -> Optional[str]:
    """A command that runs *tests* with the repository's own runner, one label per
    test class. In five gpt-5-mini runs the model tried bare `pytest` on Django, got
    another interpreter's import errors, and stopped testing."""
    if not tests:
        return None
    classes = list(dict.fromkeys(node.id.rsplit(".", 1)[0] for node in tests))
    runtests = next((p for p in ("tests/runtests.py", "runtests.py") if (root / p).is_file()), None)
    if runtests:                                       # Django and projects built like it
        return f"python {runtests} " + " ".join(classes)
    if any(node.language != "python" for node in tests):
        return None
    targets = []
    for node in tests:
        owner = node.qualname.rsplit(".", 1)[0] if "." in (node.qualname or "") else None
        target = f"{node.file_path}::{owner.replace('.', '::')}" if owner else f"{node.file_path}::{node.name}"
        if target not in targets:
            targets.append(target)
    return "python -m pytest " + " ".join(targets)


def main(argv: Optional[list[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        plain = "--plain" in argv
        argv = [a for a in argv if a != "--plain"]
        if argv[:1] == ["brief"]:
            text, event = brief(payload), "UserPromptSubmit"
        elif argv[:1] == ["annotate"]:
            payload.setdefault("tool_response", payload.get("output"))
            text, event = annotate(payload), "PostToolUse"
        elif argv[:1] == ["checked"]:
            text, event = checked(payload), "PostToolUse"
        else:
            print("usage: python -m repo_insight.hooks brief|annotate|checked [--plain]", file=sys.stderr)
            return 2
        if text and plain:
            print(text)
        elif text:
            _say(event, text)
    except Exception as exc:                          # a hook must never stop the agent
        print(f"repo-insight hook: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
