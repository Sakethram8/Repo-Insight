# affected.py
"""`repo-insight test --diff`: the tests your change can affect, best first.

    git diff -U0 <base> (+ untracked files)  →  changed lines
    → the definitions holding them (re-parsed, so moved lines still match the map)
    → what calls them, up to --depth hops (code links, and calls seen running the tests)
    → the tests among those, ranked: the tests most about each changed function first
      (the same ranking who_calls uses), then the rest nearest first

A definition the change deleted is not in the map any more; the tests of whatever still
refers to it are selected (git_impact.deleted_definitions).

A change outside any function (imports, constants) selects the test modules that
import that module. A changed test is selected itself. Files that are not code
select nothing.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .git_impact import Deleted, GitError, _git, _Versions, check_revision, deleted_definitions
from .indexer import _marked_test
from .languages.typed import TYPED
from .parse import language_of
from .paths import launchable

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


@dataclass
class SelectedTest:
    id: str                      # map id of the test function
    file: str
    runnable: str                # pytest node id, or the map id for other runners
    reason: str                  # what made it selected


@dataclass
class Selection:
    base: str
    changed_files: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)          # definitions the diff touches
    deleted: list[Deleted] = field(default_factory=list)      # ... and those it removed
    affected: int = 0                                          # what calls them, within depth
    tests: list[SelectedTest] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"base": self.base, "changed_files": self.changed_files, "changed": self.changed,
                "deleted": [item.to_dict() for item in self.deleted], "affected": self.affected,
                "tests": [{"id": t.id, "file": t.file, "run": t.runnable, "reason": t.reason}
                          for t in self.tests],
                "notes": self.notes}


def changed_lines(root: Path, base: str = "HEAD") -> dict[str, list[tuple[int, int]]]:
    """{file: [(start, end), ...]}: the working tree against *base*, untracked files whole."""
    check_revision(base)
    out = _git(root, "diff", "--unified=0", "--no-color", "--no-renames", "--end-of-options", base, "--")
    ranges: dict[str, list[tuple[int, int]]] = {}
    current: Optional[str] = None
    old: Optional[str] = None
    for line in out.splitlines():
        if line.startswith("--- "):
            old = line[6:].strip() if line.startswith("--- a/") else None
        elif line.startswith("+++ "):
            current = line[6:].strip() if line.startswith("+++ b/") else None
            if current:
                ranges.setdefault(current, [])
            elif old:
                ranges[old] = []                 # deleted: all of it, as the map knows it
        elif line.startswith("@@") and current:
            match = _HUNK.match(line)
            if match:
                start, length = int(match.group(1)), int(match.group(2) or 1)
                ranges[current].append((max(start, 1), max(start + length - 1, start, 1)))
    for path in _git(root, "ls-files", "--others", "--exclude-standard").splitlines():
        if path.strip():
            ranges[path.strip()] = [(1, 10 ** 9)]
    return ranges


def is_test_case(node) -> bool:
    """What a runner collects: in Python a test* function in a test file, not nested
    (helpers and fixtures are not tests); in JavaScript and TypeScript the test file
    itself, since `test("…", () => …)` callbacks have no names."""
    if not node.is_test:
        return False
    if node.language == "go":                    # go test runs Test*, Fuzz* and Example* functions
        return node.kind == "function" and "." not in (node.qualname or "") \
            and node.name.startswith(("Test", "Fuzz", "Example"))
    if node.language in TYPED and node.language != "ruby":      # @Test, [Fact], #[test], TEST(…), testFoo()
        return node.kind == "function" and (_marked_test(node.decorators) or node.name.lower().startswith("test"))
    if node.language != "python":
        return node.kind == "module"
    return node.kind == "function" and "<locals>" not in (node.qualname or "") \
        and node.name.startswith("test")


def _runnable(node) -> str:
    if node.language == "go":                    # ./internal/store:TestFind
        folder = Path(node.file_path).parent.as_posix()
        return f"./{folder}:{node.name}" if folder != "." else f".:{node.name}"
    if node.kind == "module":
        return node.file_path
    if node.language == "python" and node.qualname:
        return f"{node.file_path}::{node.qualname.replace('.', '::')}"
    return node.id


def select_tests(service, base: str = "HEAD", depth: int = 2, per_function: int = 15) -> Selection:
    """The tests the working tree's change against *base* can affect."""
    from .hooks import _definitions_changed
    store, graph, root = service.store, service.graph, service.repo_root
    selection = Selection(base=base)
    ranges = changed_lines(root, base)
    selection.changed_files = sorted(ranges)

    changed: list[str] = []
    modules: list[str] = []
    versions = _Versions(root, base)
    selection.deleted = [item for item in deleted_definitions(store, root, base)
                         if item.used_by or not item.is_test]
    for rel, spans in sorted(ranges.items()):
        if language_of(Path(rel)) is None:
            continue
        on_disk = (root / rel).is_file()
        for node_id in _definitions_changed(service, rel, spans) if on_disk else []:
            node = graph.node(node_id)
            if node_id not in changed and not (node and versions.unchanged(rel, node.qualname)):
                changed.append(node_id)
        if on_disk and _outside_definitions(service, rel, spans):
            module = store.conn.execute("SELECT id FROM nodes WHERE file_path = ? AND kind = 'module'",
                                        (rel,)).fetchone()
            if module:
                modules.append(module["id"])
    selection.changed = changed

    chosen: dict[str, SelectedTest] = {}

    def take(node, reason: str) -> None:
        if node is not None and is_test_case(node) and node.id not in chosen:
            chosen[node.id] = SelectedTest(node.id, node.file_path, _runnable(node), reason)

    # 1. Tests the change edits itself (a JavaScript test file is one test: its cases
    #    are unnamed callbacks).
    for module in modules + [r["id"] for rel in ranges for r in store.conn.execute(
            "SELECT id FROM nodes WHERE file_path = ? AND kind = 'module' AND is_test = 1 "
            "AND language != 'python'", (rel,))]:
        take(graph.node(module), "edited")
    for node_id in changed:
        node = graph.node(node_id)
        if node is not None and node.is_test:
            if node.kind == "class":
                for child in graph.out.get(node_id, ()):
                    if child.kind == "CONTAINS":
                        take(graph.node(child.dst), "edited")
            take(node, "edited")
    # 2. The tests most about each changed function, as who_calls ranks them.
    reached: list[tuple[int, str, str]] = []
    affected: set[str] = set()
    for node_id in changed:
        node = graph.node(node_id)
        if node is None or is_test_case(node):     # a helper in a test file has callers too
            continue
        for hit in graph.tests_reaching(node_id, max_depth=depth, limit=per_function):
            take(hit.node, f"tests {_short(node_id)}" + (f" ({hit.link})" if hit.link != "code" else ""))
        for hit in graph.blast_radius(node_id, max_depth=depth):
            affected.add(hit.id)
            if hit.node is not None and hit.node.is_test:
                reached.append((hit.distance, hit.id, node_id))
    for item in selection.deleted:
        for user in item.used_by:
            node = graph.node(user)
            if node is None:
                continue
            if node.is_test:
                reached.append((1, user, item.id))
            else:
                affected.add(user)
                for hit in graph.tests_reaching(user, max_depth=depth, limit=per_function):
                    take(hit.node, f"tests {_short(user)}, which uses deleted {_short(item.id)}")
            for hit in graph.blast_radius(user, max_depth=depth - 1) if depth > 1 else ():
                affected.add(hit.id)
                if hit.node is not None and hit.node.is_test:
                    reached.append((hit.distance + 1, hit.id, item.id))
            if node.kind == "module":            # it imports the missing name: nothing in it runs
                for row in store.conn.execute("SELECT id FROM nodes WHERE module = ? AND is_test = 1 "
                                              "ORDER BY start_line", (user,)):
                    reached.append((1, row["id"], item.id))
    gone = {item.id for item in selection.deleted}
    # 3. Every other test that reaches a changed function within depth, nearest first.
    for _, test_id, target in sorted(reached):
        take(graph.node(test_id), f"{'uses deleted' if target in gone else 'calls'} {_short(target)}")
    # 4. Code outside any function changed: the test modules importing that module.
    for module in modules:
        for row in store.conn.execute(
                "SELECT e.src FROM edges e JOIN nodes n ON n.id = e.src "
                "WHERE e.kind = 'IMPORTS' AND e.dst = ? AND n.is_test = 1", (module,)):
            for child in store.conn.execute(
                    "SELECT id FROM nodes WHERE file_path = (SELECT file_path FROM nodes WHERE id = ?) "
                    "AND kind = 'function' AND is_test = 1 ORDER BY start_line", (row["src"],)):
                take(graph.node(child["id"]), f"imports {_short(module)}")
    selection.affected = len({a for a in affected if not (graph.node(a) and graph.node(a).is_test)})
    selection.tests = list(chosen.values())

    if not changed and not modules and not selection.deleted:
        selection.notes.append("no code changed")
    elif not store.conn.execute("SELECT 1 FROM observed_calls LIMIT 1").fetchone():
        selection.notes.append("links from the code only; `repo-insight observe -- <your test command>` "
                               "adds calls seen running, for code reached through dispatch")
    return selection


def _short(node_id: str) -> str:
    return node_id.rsplit(".", 2)[-2] + "." + node_id.rsplit(".", 1)[-1] if node_id.count(".") >= 2 else node_id


def _outside_definitions(service, rel: str, spans: list[tuple[int, int]]) -> bool:
    """Whether a changed line sits outside every function and class of *rel*."""
    from .parse import parse_source
    try:
        parsed = parse_source((service.repo_root / rel).read_bytes(), rel)
    except OSError:
        return False
    defs = [(d.start_line, d.end_line) for d in parsed.functions + parsed.classes]
    for start, end in spans:
        end = min(end, start + 10_000)
        for line in range(start, end + 1):
            if not any(s <= line <= e for s, e in defs):
                return True
    return False


def python_for(root: Path) -> str:
    """The repository's own interpreter: its virtualenv if it has one, else the active
    one, else `python` on PATH."""
    import os
    for folder in (".venv", "venv", "env"):
        for candidate in (root / folder / "bin" / "python", root / folder / "Scripts" / "python.exe"):
            if candidate.is_file():
                return str(candidate)
    active = os.environ.get("VIRTUAL_ENV")
    for candidate in ((Path(active) / "bin" / "python", Path(active) / "Scripts" / "python.exe") if active else ()):
        if candidate.is_file():
            return str(candidate)
    return "python"


def run_command(root: Path, tests: list[SelectedTest]) -> Optional[list[str]]:
    """The command that runs *tests* with the repository's runner (pytest, runtests.py, or
    go test), or None when there is no one runner for them (JavaScript runners vary)."""
    if not tests:
        return None
    go = [t for t in tests if t.file.endswith("_test.go")]
    if go and len(go) == len(tests):              # one go test run: every package, one -run pattern
        packages = list(dict.fromkeys(t.runnable.rsplit(":", 1)[0] for t in go))
        names = sorted({t.runnable.rsplit(":", 1)[1] for t in go})
        return ["go", "test", "-run", "^(" + "|".join(names) + ")$", *packages]
    if any(not t.runnable.split("::")[0].endswith(".py") for t in tests):
        return None
    runtests = next((p for p in ("tests/runtests.py", "runtests.py") if (root / p).is_file()), None)
    if runtests:                                 # Django and projects built like it
        labels = list(dict.fromkeys(t.id.rsplit(".", 1)[0] for t in tests))
        return [python_for(root), runtests, *labels]
    return [python_for(root), "-m", "pytest", *dict.fromkeys(t.runnable for t in tests)]


def run_tests(root: Path, command: list[str]) -> int:
    return subprocess.call(launchable(command), cwd=root)


__all__ = ["Selection", "SelectedTest", "is_test_case", "changed_lines", "select_tests", "run_command", "run_tests",
           "GitError"]
