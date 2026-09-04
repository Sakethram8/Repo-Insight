# git_impact.py
"""Git-aware impact analysis.

The v1 version worked at file granularity: any change to a file put every caller
of every function in it at risk. This one reads the diff hunks, so a one-line
change to one method implicates only that method's callers.

    git diff --unified=0 → changed line ranges → nodes overlapping them
                         → blast radius of exactly those nodes
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import Iterable, Optional

from .graph import CodeGraph
from .model import Node
from .store import GraphStore

logger = logging.getLogger(__name__)

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


class GitError(RuntimeError):
    """Raised when git is unavailable or the ref cannot be read."""


def _git(repo_root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True, text=True, timeout=60, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GitError(f"git failed: {exc}") from exc
    if result.returncode != 0:
        raise GitError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout


def diff_range(ref: Optional[str]) -> list[str]:
    """Translate a ref into git diff arguments.

    None or "working" diffs the working tree against HEAD — the state an agent
    is usually in, mid-edit.
    """
    if ref in (None, "", "working"):
        return ["HEAD"]
    if ".." in ref:
        return [ref]
    return [f"{ref}~1", ref]


def changed_line_ranges(repo_root: Path, ref: Optional[str] = None) -> dict[str, list[tuple[int, int]]]:
    """{file_path: [(start_line, end_line), ...]} for the given ref."""
    output = _git(repo_root, "diff", "--unified=0", "--no-color", *diff_range(ref))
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
        "at_risk": ranked,
        "at_risk_count": len(ranked),
        "tests_affected": [item["fqn"] for item in ranked if item.get("is_test")],
    }


__all__ = ["diff_impact", "changed_nodes", "changed_line_ranges", "GitError"]
