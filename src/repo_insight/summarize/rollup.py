# summarize/rollup.py
"""Roll-up summaries: modules, folders and the repository, from what they contain.

Each level is summarized from the summaries one level down, never from raw code,
so the cost follows the number of modules and folders rather than the amount of
code. Order matters and is bottom-up: modules, then folders deepest first, then
the repository — so every request sees its children's final text.

A folder's or the repository's summary is stored with the child summaries it was
written from (its basis). build_hierarchy keeps it, marked stale, while fewer
than STALE_FRACTION of those change; beyond that the generated outline replaces
it and it is queued here again.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Optional

from ..hierarchy import HEURISTIC, REPO_ID, children_digest
from ..model import Node
from ..paths import inside
from ..store import GraphStore, _row_to_node
from .quality import check_summary

if TYPE_CHECKING:
    from . import SummaryReport, _Budget
    from .llm import SummaryBackend

README_CHARS = {"directory": 1200, "repo": 2500}
MAX_CHILDREN = 40


def pending_rollups(store: GraphStore, levels: Iterable[str],
                    include_documented: bool = False) -> dict[str, list[Node]]:
    """Modules, folders and the repo whose summary is missing or only generated.

    A module qualifies only if it defines something (a module that merely
    re-exports is described well enough by its outline), and one with a
    docstring only when *include_documented*.
    """
    levels = tuple(levels)
    weak = "(summary IS NULL OR summary = '' OR summary_source = 'heuristic'"
    weak += " OR summary_source = 'docstring')" if include_documented else ")"
    pending: dict[str, list[Node]] = {"modules": [], "folders": [], "repo": []}
    if "modules" in levels:
        pending["modules"] = [_row_to_node(row) for row in store.conn.execute(
            f"SELECT * FROM nodes WHERE kind = 'module' AND is_test = 0 AND {weak} "
            "AND EXISTS (SELECT 1 FROM nodes c WHERE c.parent = nodes.id "
            "AND c.kind IN ('class', 'function')) ORDER BY id")]
    if "folders" in levels:
        pending["folders"] = [_row_to_node(row) for row in store.conn.execute(
            f"SELECT * FROM nodes WHERE kind = 'directory' AND {weak} ORDER BY depth DESC, id")]
    if "repo" in levels:
        pending["repo"] = [_row_to_node(row) for row in store.conn.execute(
            f"SELECT * FROM nodes WHERE kind = 'repo' AND {weak}")]
    return pending


def summarize_rollups(store: GraphStore, repo_root: Path, backend: "SummaryBackend", *,
                      levels: Iterable[str], include_documented: bool, batch_size: int,
                      budget: "_Budget", report: "SummaryReport",
                      progress: Optional[Callable[[str], None]] = None) -> int:
    from . import ROLLUP_SYSTEM, _TEXT_SCHEMA, run_batches

    say = progress or (lambda message: None)
    levels = tuple(levels)
    model = getattr(backend, "model", None)
    written = 0

    def ask(batch: list[Node], previous: Optional[dict[str, str]] = None) -> tuple[dict, dict]:
        """One request. Returns {id: summary} accepted and {id: reason} rejected."""
        items = [_describe(store, repo_root, node) for node in batch]
        for item in items:
            if previous and item["id"] in previous:
                item["previous_attempt_rejected_because"] = previous[item["id"]]
        user = ("Summarize each item. Return one entry per id, using the id verbatim.\n\n"
                + json.dumps(items, indent=1)[:60000])
        data = backend.complete_json(ROLLUP_SYSTEM, user, _TEXT_SCHEMA,
                                     max_tokens=min(16000, 300 * len(batch) + 1000))
        replies = [entry for entry in data.get("summaries", []) if isinstance(entry, dict)]
        by_id = {node.id: node for node in batch}
        if len(batch) == 1 and len(replies) == 1:
            # The repository's id is "<repo>", which small models rewrite; with one
            # item there is nothing else the reply can be about.
            replies[0]["id"] = batch[0].id
        accepted, rejected = {}, {}
        for entry in replies:
            node = by_id.get(entry.get("id", ""))
            if node is None:
                continue
            summary = (entry.get("summary") or "").strip()
            problem = check_summary(summary, node)
            if problem:
                rejected[node.id] = problem
            else:
                accepted[node.id] = summary
        return accepted, rejected

    def send(batch: list[Node]) -> None:
        nonlocal written
        accepted, rejected = ask(batch)
        if rejected:
            # Small models like to open with "Contains …"; told why that was refused,
            # they usually get it right the second time. A second refusal keeps the
            # heuristic summary, which is at least true.
            again, rejected = ask([node for node in batch if node.id in rejected], rejected)
            accepted.update(again)
            report.rejected += len(rejected)
        for node in batch:
            summary = accepted.get(node.id)
            if summary is None:
                continue
            if node.kind == "module":
                store.set_summary(node.id, summary, source="llm", model=model,
                                  body_hash=node.body_hash)
            else:
                digest, basis = children_digest(store, node.id)
                store.conn.execute("UPDATE nodes SET body_hash = ? WHERE id = ?", (digest, node.id))
                store.set_summary(node.id, summary, source="llm", model=model,
                                  body_hash=digest, basis=basis)
            written += 1
        store.commit()

    # Pending folders are fetched after modules are written, and one depth at a
    # time, so each folder's request carries its children's new summaries.
    if "modules" in levels:
        modules = pending_rollups(store, ("modules",), include_documented)["modules"]
        run_batches(modules, batch_size, send, report, budget, "modules", say, commit=store.commit)
    if "folders" in levels and not report.stopped:
        folders = pending_rollups(store, ("folders",), include_documented)["folders"]
        for depth in sorted({node.depth for node in folders}, reverse=True):
            if report.stopped:
                break
            current = {node.id for node in folders if node.depth == depth}
            fresh = [node for node in pending_rollups(store, ("folders",), include_documented)["folders"]
                     if node.id in current]
            run_batches(fresh, batch_size, send, report, budget, f"folders at depth {depth}", say,
                        commit=store.commit)
    if "repo" in levels and not report.stopped:
        run_batches(pending_rollups(store, ("repo",), include_documented)["repo"], 1, send,
                    report, budget, "repository", say, commit=store.commit)
    return written


def _describe(store: GraphStore, repo_root: Path, node: Node) -> dict:
    """What one module, folder or repo holds, as the model sees it."""
    children = [_row_to_node(row) for row in store.conn.execute(
        "SELECT n.* FROM edges e JOIN nodes n ON n.id = e.dst "
        "WHERE e.src = ? AND e.kind = 'CONTAINS' "
        "ORDER BY n.is_test, n.fan_in DESC, n.start_line", (node.id,))]
    item: dict = {"id": node.id, "kind": {"directory": "folder"}.get(node.kind, node.kind),
                  "name": node.name}
    if node.kind == "module":
        item["file"] = node.file_path
        if node.docstring:
            item["docstring"] = node.docstring.strip()[:300]
        imports = sorted(e.dst for e in store.edges_from(node.id, ["IMPORTS"]) if not e.external)
        if imports:
            item["imports"] = imports[:10]
    else:
        item["path"] = node.file_path or "."
        folder = inside(repo_root, node.file_path or ".")
        readme = _readme(folder, README_CHARS[node.kind]) if folder is not None else None
        if readme:
            item["readme"] = readme
        if node.kind == "directory":
            depends = sorted(store.edges_from(node.id, ["DEPENDS_ON"]), key=lambda e: -e.count)
            if depends:
                item["depends_on"] = [e.dst.removeprefix("dir:") for e in depends[:5]]
        else:
            languages = store.conn.execute(
                "SELECT language, COUNT(*) AS n FROM files GROUP BY language ORDER BY n DESC").fetchall()
            item["languages"] = {row["language"]: row["n"] for row in languages}

    item["contains"] = []
    for child in children[:MAX_CHILDREN]:
        entry = {"name": child.name, "kind": {"directory": "folder"}.get(child.kind, child.kind)}
        if child.kind == "function":
            entry["signature"] = child.signature()
        if child.summary and child.summary_source != HEURISTIC:
            entry["summary"] = child.summary
        elif child.summary:
            entry["outline"] = child.summary
        if child.fan_in:
            entry["callers"] = child.fan_in
        if child.is_test:
            entry["test"] = True
        item["contains"].append(entry)
    if len(children) > MAX_CHILDREN:
        item["more"] = len(children) - MAX_CHILDREN
    return item


def _readme(folder: Path, limit: int) -> Optional[str]:
    for name in ("README.md", "README.rst", "README.txt", "README"):
        path = inside(folder, name)              # a README symlinked out of the repo is not ours
        if path is not None and path.is_file():
            try:
                return path.read_text(encoding="utf-8", errors="replace")[:limit]
            except OSError:
                return None
    return None


__all__ = ["pending_rollups", "summarize_rollups"]
