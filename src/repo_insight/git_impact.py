# git_impact.py
"""Git-aware impact analysis.

The v1 version worked at file granularity: any change to a file put every caller
of every function in it at risk. This one reads the diff hunks, so a one-line
change to one method implicates only that method's callers.

    git diff --unified=0 → changed line ranges → nodes overlapping them
                         → blast radius of exactly those nodes

It also says when an edit changes *behaviour* rather than just text: each changed
function is parsed at the diff's base and at its new version, and their logic
flows compared — a call added or removed, a condition that now guards a call
differently, or the same steps in a new order. The index can't answer this on
its own, because it always reflects the working tree.
"""

from __future__ import annotations

import logging
import re
import subprocess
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

    changed = changed_nodes(store, repo_root, ref)
    if not changed:
        return {"ref": ref or "working tree", "changed": [], "at_risk": [],
                "note": "no indexed functions or classes overlap this diff"}

    changed_ids = {node.id for node, _ in changed}
    at_risk: dict[str, dict] = {}

    for node, _ in changed:
        for hit in graph.blast_radius(node.id, max_depth=depth):
            if hit.id in changed_ids:
                continue                       # changed together; not a surprise
            entry = at_risk.setdefault(hit.id, {
                "fqn": hit.id,
                "distance": hit.distance,
                "because_of": [],
                "path": hit.path_str(),
            })
            entry["because_of"].append(node.id)
            entry["distance"] = min(entry["distance"], hit.distance)
            if hit.node is not None:
                entry["file"] = f"{hit.node.file_path}:{hit.node.start_line}"
                entry["is_test"] = hit.node.is_test
                if hit.node.summary:
                    entry["summary"] = hit.node.summary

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
        "behaviour_changes": behaviour_changes(repo_root, changed, ref),
        "at_risk": ranked,
        "at_risk_count": len(ranked),
        "tests_affected": [item["fqn"] for item in ranked if item.get("is_test")],
    }


__all__ = ["diff_impact", "changed_nodes", "changed_line_ranges", "GitError"]
