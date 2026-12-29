# git_impact.py
"""Git-aware impact analysis.

The v1 version worked at file granularity: any change to a file put every caller
of every function in it at risk. This one reads the diff hunks, so a one-line
change to one method implicates only that method's callers.

    git diff --unified=0 → changed line ranges → nodes overlapping them
                         → blast radius of exactly those nodes

What the diff deleted is no longer in the map, so it is found the other way round:
definitions in the base version of a file and not in the new one, and whoever still
refers to them (`deleted_definitions`).

It also says when an edit changes *behaviour* rather than just text: each changed
function is parsed at the diff's base and at its new version, and their logic
flows compared — a call added or removed, a condition that now guards a call
differently, or the same steps in a new order. The index can't answer this on
its own, because it always reflects the working tree.
"""

from __future__ import annotations

import logging
import posixpath
import re
import subprocess
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Optional

from .graph import CodeGraph
from .model import Node, ParsedFile
from .parse import language_of, parse_source
from .paths import inside
from .store import GraphStore

logger = logging.getLogger(__name__)

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


class GitError(RuntimeError):
    """Raised when git is unavailable or the ref cannot be read."""


def _git(repo_root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True, text=True, timeout=60, check=False, encoding="utf-8", errors="replace"
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GitError(f"git failed: {exc}") from exc
    if result.returncode != 0:
        raise GitError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout


_REVISION = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./@^~{}\-]*$")


def check_revision(ref: str) -> None:
    """Refuse anything git could read as an option rather than a revision.

    Refs arrive from coding agents. `--output=FILE` as a "ref" makes git write
    a file; other options run programs. A revision never starts with a dash and
    needs none of the characters refused here.
    """
    for part in re.split(r"\.{2,3}", ref):
        if not _REVISION.match(part) or len(part) > 200:
            raise GitError(f"'{ref}' is not a valid revision")


def diff_range(ref: Optional[str]) -> list[str]:
    """Translate a ref into git diff arguments.

    None or "working" diffs the working tree against HEAD — the state an agent
    is usually in, mid-edit.
    """
    if ref in (None, "", "working"):
        return ["HEAD"]
    check_revision(ref)
    if ".." in ref:
        return [ref]
    return [f"{ref}~1", ref]


def changed_line_ranges(repo_root: Path, ref: Optional[str] = None) -> dict[str, list[tuple[int, int]]]:
    """{file_path: [(start_line, end_line), ...]} for the given ref."""
    output = _git(repo_root, "diff", "--unified=0", "--no-color", "--end-of-options",
                  *diff_range(ref), "--")
    ranges: dict[str, list[tuple[int, int]]] = {}
    current: Optional[str] = None

    for line in output.splitlines():
        if line.startswith("+++ b/"):
            current = line[6:].strip()
            ranges.setdefault(current, [])
        elif line.startswith("@@") and current:
            match = _HUNK.match(line)
            if match:
                start = int(match.group(1))
                length = int(match.group(2) or 1)
                if length == 0:            # pure deletion — flag the seam
                    ranges[current].append((max(start, 1), max(start, 1)))
                else:
                    ranges[current].append((start, start + length - 1))
    return {path: spans for path, spans in ranges.items() if spans}


def changed_nodes(store: GraphStore, repo_root: Path,
                  ref: Optional[str] = None) -> list[tuple[Node, list[tuple[int, int]]]]:
    """Nodes whose body overlaps a changed hunk."""
    result: list[tuple[Node, list[tuple[int, int]]]] = []
    for file_path, spans in changed_line_ranges(repo_root, ref).items():
        for node in store.iter_nodes(file_path=file_path):
            if node.kind == "module":
                continue
            hits = [
                (start, end) for start, end in spans
                if not (end < node.start_line or start > node.end_line)
            ]
            if hits:
                result.append((node, hits))
    return result


def _revisions(ref: Optional[str]) -> tuple[str, Optional[str]]:
    """(base revision, new revision); None for new means the working tree."""
    if ref in (None, "", "working"):
        return "HEAD", None
    check_revision(ref)
    if ".." in ref:
        base, _, new = ref.partition("..")
        return base.rstrip("."), new.lstrip(".") or None
    return f"{ref}~1", ref


def _source_at(repo_root: Path, revision: Optional[str], path: str) -> Optional[bytes]:
    if revision is None:
        target = inside(repo_root, path)
        try:
            return target.read_bytes() if target is not None else None
        except OSError:
            return None
    try:
        result = subprocess.run(["git", "-C", str(repo_root), "show", "--end-of-options",
                                 f"{revision}:{path}"],
                                capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _steps(parsed: ParsedFile, qualname: str) -> list[tuple]:
    """A function's steps as (kind, what, guard, blocks, handler, deferred), in source order."""
    raw = [(c.line, c.column, "CALLS", c.callee_expr, c.flow)
           for c in parsed.calls if c.caller_qualname == qualname]
    raw += [(w.line, w.column, "MUTATES", w.target, w.flow)
            for w in parsed.attr_writes if w.writer_qualname == qualname]
    raw += [(e.line, e.column, e.kind, e.target, e.flow)
            for e in parsed.exits if e.owner_qualname == qualname]
    raw.sort(key=lambda item: (item[0], item[1]))
    return [(kind, what, flow.guard, tuple(flow.blocks), flow.handler, flow.deferred)
            for _, _, kind, what, flow in raw]


def _describe(step: tuple) -> dict:
    kind, what, guard, blocks, handler, deferred = step
    entry: dict = {"kind": kind, "step": what or kind.lower()}
    if guard:
        entry["guard"] = guard
    if blocks:
        entry["context"] = list(blocks)
    if handler:
        entry["handler"] = handler
    if deferred:
        entry["deferred"] = True
    return entry


def compare_steps(old: list[tuple], new: list[tuple]) -> dict:
    """What changed between two versions of a function's logic flow.

    The two step sequences are aligned first, so unchanged runs match exactly.
    What is left over is paired by (kind, target) in order: a pair whose
    conditions differ is a condition change, an identical pair means the step
    moved, and anything unpaired was added or removed.
    """
    matcher = SequenceMatcher(a=old, b=new, autojunk=False)
    old_left: list[tuple] = []
    new_left: dict[tuple, list[tuple]] = {}
    new_order: list[tuple] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        old_left.extend(old[i1:i2])
        for step in new[j1:j2]:
            new_left.setdefault(step[:2], []).append(step)
            new_order.append(step)

    changes, removed, moved = [], [], False
    for step in old_left:
        candidates = new_left.get(step[:2])
        if not candidates:
            removed.append(_describe(step))
            continue
        counterpart = candidates.pop(0)
        new_order.remove(counterpart)
        if step[2:] != counterpart[2:]:
            changes.append({"step": step[1] or step[0].lower(), "kind": step[0],
                            "was": _describe(step), "now": _describe(counterpart)})
        else:
            moved = True

    result: dict = {}
    if new_order:
        result["steps_added"] = [_describe(step) for step in new_order]
    if removed:
        result["steps_removed"] = removed
    if changes:
        result["condition_changes"] = changes
    if moved:
        result["reordered"] = True
    return result


@dataclass
class Deleted:
    """A definition the diff removed, and what in the map still refers to it."""
    id: str
    kind: str                                    # function | class
    file: str
    is_test: bool = False
    used_by: list[str] = field(default_factory=list)      # node ids, callers first

    def to_dict(self) -> dict:
        return {"fqn": self.id, "kind": self.kind, "file": self.file, "still_used_by": self.used_by}


def _definitions(parsed: Optional[ParsedFile]) -> dict[str, str]:
    """{qualified name: kind}, without what is defined inside a function."""
    if parsed is None:
        return {}
    return {d.qualname or d.name: kind for kind, defs in (("function", parsed.functions), ("class", parsed.classes))
            for d in defs if "<locals>" not in (d.qualname or "")}


def deleted_definitions(store: GraphStore, repo_root: Path, base: str, new: Optional[str] = None,
                        diff: Optional[list[str]] = None) -> list[Deleted]:
    """Functions and classes that exist at *base* and not at *new* (None: the working
    tree), outermost only, each with the nodes that still refer to it.

    The map follows the working tree, so a deleted definition has no node any more; a
    reference to it is kept as an external link to its old id. (A map not yet refreshed
    still has the node, and its callers are found the same way.) A name that moved, with
    its callers updated, therefore shows no users."""
    from .config import exclude_patterns
    from .indexer import _is_test_path
    from .parse import compile_excludes
    listed = _git(repo_root, "diff", "--name-only", "-z", "--no-renames", "--diff-filter=MD",
                  "--end-of-options", *(diff if diff is not None else [base]), "--")
    left_out = compile_excludes(exclude_patterns(repo_root))
    paths = [p for p in listed.split("\0") if p and language_of(p) is not None and not left_out(p)]
    found: list[Deleted] = []
    module_ids: dict[str, str] = {}
    for path in paths:
        source = _source_at(repo_root, base, path)
        if source is None:
            continue
        now = _source_at(repo_root, new, path)
        if now is None and path.endswith(".py"):     # p.py became p/__init__.py, or the reverse
            twin = path[:-len("/__init__.py")] + ".py" if path.endswith("/__init__.py") else path[:-3] + "/__init__.py"
            now = _source_at(repo_root, new, twin)
        after = parse_source(now, path) if now is not None else None
        still = _definitions(after)
        gone = {name: kind for name, kind in _definitions(parse_source(source, path)).items()
                if name not in still and not _still_bound(after, now, name)}
        if not gone:
            continue
        if not module_ids:
            module_ids = _module_ids(store, paths)
        for name, kind in gone.items():
            if any(name.startswith(outer + ".") for outer in gone):
                continue                         # its class went too
            item = Deleted(f"{module_ids[path]}.{name}", kind, path, _is_test_path(path))
            node = store.get_node(item.id)
            if node is not None and node.file_path != path:
                continue                         # another file now defines the same id
            item.used_by = _still_using(store, repo_root, item, module_ids[path], name, now is None)
            found.append(item)
    return found


def _still_bound(after: Optional[ParsedFile], source: Optional[bytes], name: str) -> bool:
    """The definition went, the name did not: `from .new_home import name`, `name = other`."""
    if after is None or source is None:
        return False
    if any(name in (imp.alias, imp.imported_name) for imp in after.imports if not imp.scope):
        return True
    last = re.escape(name.rsplit(".", 1)[-1]).encode()
    indent = rb"[ \t]+" if "." in name else rb"(?:export[ ]+)?(?:(?:const|let|var)[ ]+)?"
    return re.search(rb"^" + indent + last + rb"[ \t]*(?:=[^=]|:)", source, re.M) is not None


def _module_ids(store: GraphStore, paths: list[str]) -> dict[str, str]:
    """The module id of each path, as the indexer names it, deleted files included."""
    from .resolve import module_ids
    known = [row["path"] for row in store.conn.execute("SELECT path FROM files")]
    ids = module_ids({*known, *paths})
    return {path: ids[path] for path in paths}


def _still_using(store: GraphStore, repo_root: Path, item: Deleted, module: str, name: str,
                 file_gone: bool) -> list[str]:
    conn = store.conn
    users: dict[str, None] = {}
    escaped = re.sub(r"([\\%_])", r"\\\1", item.id)
    for row in conn.execute(
            "SELECT src FROM edges WHERE kind NOT IN ('CONTAINS', 'IMPORTS', 'DEPENDS_ON') "
            "AND (dst = ? OR dst LIKE ? ESCAPE '\\') ORDER BY count DESC, src", (item.id, escaped + ".%")):
        users[row["src"]] = None
    # The same file, or a file of the same Go package, uses the bare name.
    folder = posixpath.dirname(item.file)
    for row in conn.execute(
            "SELECT e.src, n.file_path FROM edges e JOIN nodes n ON n.id = e.src "
            "WHERE e.external = 1 AND e.dst = ? AND e.kind != 'IMPORTS' ORDER BY e.src", (name,)):
        same_package = item.file.endswith(".go") and row["file_path"].endswith(".go") \
            and posixpath.dirname(row["file_path"]) == folder
        if row["file_path"] == item.file or same_package:
            users[row["src"]] = None
    if file_gone and not item.file.endswith((".py", ".pyi", ".go")):
        users.update(dict.fromkeys(_relative_users(store, item.file, name)))
    if "." in name:                              # a method: nobody imports it by name
        return [user for user in users if user != item.id]
    # Modules that import it: an import of a missing name fails before any call does.
    seen = {_module_of(store, user) for user in users}
    for row in conn.execute(
            "SELECT DISTINCT e.src, n.file_path FROM edges e JOIN nodes n ON n.id = e.src "
            "WHERE e.kind = 'IMPORTS' AND e.dst = ? ORDER BY e.src", (module,)):
        if row["src"] in seen or row["src"] == module:
            continue
        if _imports_name(repo_root, row["file_path"], module, name):
            users[row["src"]] = None
    return [user for user in users if user != item.id and not user.startswith(item.id + ".")]


def _module_of(store: GraphStore, node_id: str) -> str:
    node = store.get_node(node_id)
    return (node.module or node.id) if node is not None else ""


def _relative_users(store: GraphStore, path: str, name: str) -> list[str]:
    """Who calls *name* through `./x`, a specifier that no longer leads to a file."""
    target = posixpath.splitext(path)[0]
    stems = {target, target[:-len("/index")] if target.endswith("/index") else target}
    found = []
    for row in store.conn.execute(
            "SELECT e.src, e.dst, n.file_path FROM edges e JOIN nodes n ON n.id = e.src "
            "WHERE e.external = 1 AND e.kind != 'IMPORTS' AND e.dst LIKE '.%' ORDER BY e.src"):
        specifier, _, called = row["dst"].rpartition("/")
        stem, _, called = called.partition(".")
        where = posixpath.normpath(posixpath.join(posixpath.dirname(row["file_path"]), specifier, stem))
        if where in stems and (called == name or called.startswith(name + ".") or called.endswith("." + name)):
            found.append(row["src"])
    return found


def _imports_name(repo_root: Path, path: str, module: str, name: str) -> bool:
    source = _source_at(repo_root, None, path)
    if source is None:
        return False
    for imp in parse_source(source, path).imports:
        if imp.imported_name != name:
            continue
        said = imp.module                        # as written, or by path: src.app.db for app.db
        if said.startswith(".") or said == module or said.endswith("." + module) or module.endswith("." + said):
            return True
    return False


class _Versions:
    """The files of a diff at both ends, to tell an edit from a neighbour's.

    A pure deletion leaves git only a line number: the line above it, often the end of
    the function before. That function's text is the same, so it did not change."""

    def __init__(self, repo_root: Path, base: str, new: Optional[str] = None):
        self.repo_root, self.base, self.new = repo_root, base, new
        self._texts: dict[tuple[Optional[str], str], dict[str, list[bytes]]] = {}

    def _of(self, revision: Optional[str], path: str) -> dict[str, list[bytes]]:
        key = (revision, path)
        if key not in self._texts:
            texts: dict[str, list[bytes]] = {}
            source = _source_at(self.repo_root, revision, path)
            if source is not None and language_of(path) is not None:
                lines = source.splitlines()
                parsed = parse_source(source, path)
                for d in parsed.functions + parsed.classes:
                    texts.setdefault(d.qualname or d.name, []).append(
                        b"\n".join(lines[d.start_line - 1:d.end_line]))
            self._texts[key] = texts
        return self._texts[key]

    def unchanged(self, path: str, qualname: Optional[str]) -> bool:
        before = self._of(self.base, path).get(qualname or "")
        return before is not None and before == self._of(self.new, path).get(qualname or "")


def behaviour_changes(repo_root: Path, changed: list[tuple[Node, list[tuple[int, int]]]],
                      ref: Optional[str] = None) -> list[dict]:
    """Changed functions whose logic flow differs from the diff's base version."""
    base, new = _revisions(ref)
    parsed: dict[tuple[Optional[str], str], Optional[ParsedFile]] = {}

    def parse_at(revision: Optional[str], path: str) -> Optional[ParsedFile]:
        key = (revision, path)
        if key not in parsed:
            source = _source_at(repo_root, revision, path)
            parsed[key] = parse_source(source, path) if source is not None else None
        return parsed[key]

    found = []
    for node, _ in changed:
        if node.kind != "function" or language_of(node.file_path) is None:
            continue
        before, after = parse_at(base, node.file_path), parse_at(new, node.file_path)
        if before is None or after is None:
            continue
        if not any(f.qualname == node.qualname for f in before.functions):
            continue                               # a new function: nothing to compare with
        difference = compare_steps(_steps(before, node.qualname), _steps(after, node.qualname))
        if difference:
            found.append({"fqn": node.id, **difference})
    return found


def diff_impact(store: GraphStore, repo_root: str | Path, ref: Optional[str] = None,
                depth: int = 3, graph: Optional[CodeGraph] = None) -> dict:
    """What this change touches, and what could break because of it."""
    repo_root = Path(repo_root)
    graph = graph or CodeGraph(store)

    base, new = _revisions(ref)
    versions = _Versions(repo_root, base, new)
    changed = [(node, spans) for node, spans in changed_nodes(store, repo_root, ref)
               if node.kind not in ("function", "class") or not versions.unchanged(node.file_path, node.qualname)]
    deleted = [item for item in deleted_definitions(store, repo_root, base, new, diff_range(ref))
               if item.used_by or not item.is_test]
    if not changed and not deleted:
        return {"ref": ref or "working tree", "changed": [], "deleted": [], "at_risk": [],
                "note": "no indexed functions or classes overlap this diff"}

    changed_ids = {node.id for node, _ in changed}
    at_risk: dict[str, dict] = {}

    def risk(node_id: str, node: Optional[Node], distance: int, path: str, because: str) -> None:
        entry = at_risk.setdefault(node_id, {"fqn": node_id, "distance": distance,
                                             "because_of": [], "path": path})
        if because not in entry["because_of"]:
            entry["because_of"].append(because)
        entry["distance"] = min(entry["distance"], distance)
        if node is not None:
            entry["file"] = f"{node.file_path}:{node.start_line}"
            entry["is_test"] = node.is_test
            if node.summary:
                entry["summary"] = node.summary

    for node, _ in changed:
        for hit in graph.blast_radius(node.id, max_depth=depth):
            if hit.id not in changed_ids:      # changed together; not a surprise
                risk(hit.id, hit.node, hit.distance, hit.path_str(), node.id)
    for item in deleted:                       # its users are at risk even if the diff touched them
        for user in item.used_by:
            risk(user, graph.node(user), 1, f"{user} → {item.id} (deleted)", item.id)
            for hit in graph.blast_radius(user, max_depth=depth - 1) if depth > 1 else ():
                risk(hit.id, hit.node, hit.distance + 1, f"{hit.path_str()} → {item.id} (deleted)", item.id)

    ranked = sorted(at_risk.values(), key=lambda item: (item["distance"], item["fqn"]))
    return {
        "ref": ref or "working tree",
        "changed": [
            {
                "fqn": node.id,
                "kind": node.kind,
                "file": f"{node.file_path}:{node.start_line}",
                "summary": node.summary,
                "changed_lines": [f"{start}-{end}" for start, end in spans],
                "callers": node.fan_in,
            }
            for node, spans in sorted(changed, key=lambda item: item[0].id)
        ],
        "deleted": [item.to_dict() for item in deleted],
        "behaviour_changes": behaviour_changes(repo_root, changed, ref),
        "at_risk": ranked,
        "at_risk_count": len(ranked),
        "tests_affected": [item["fqn"] for item in ranked if item.get("is_test")],
    }


__all__ = ["diff_impact", "deleted_definitions", "Deleted", "changed_nodes", "changed_line_ranges", "GitError"]
