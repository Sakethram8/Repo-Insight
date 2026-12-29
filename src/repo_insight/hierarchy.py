# hierarchy.py
"""The levels above a module: directories and the repository itself.

    <repo>                          repo        the root
    └─ dir:src/app                  directory   a folder holding indexed source
       └─ app.auth                  module      (from the indexer)
          └─ app.auth.Session       class
             └─ …Session.check      function

Rebuilt in full after every index run. It is derived from module paths and the
edge table in one pass, so it can never drift from them. Summaries on these
nodes survive the rebuild the same way symbol summaries do: through the body
hash, which for an aggregate is a digest of its children and their summaries.

A folder that holds no source of its own and has exactly one subfolder is
folded into that subfolder (`src` → `src/app`), so browsing never stops at a
level with nothing to choose between.

Two things are computed here besides the tree:

  DEPENDS_ON  folder → sibling folder, weighted by the imports, calls and value
              reads that cross between them. Pairs are counted at the level where
              the two paths diverge, which is the level `browse` shows them.
  heuristic   summaries for modules, folders and the repo that nobody has
              written a better summary for — built from names, sizes and what is
              most used, so the map is readable before any LLM runs.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Optional

from .model import Edge, Node
from .store import GraphStore

logger = logging.getLogger(__name__)

REPO_ID = "<repo>"
DIR_PREFIX = "dir:"
HEURISTIC = "heuristic"
MAX_SUMMARY_CHARS = 200
# A written folder or repo summary is kept (marked stale) while fewer than this
# share of its children's summaries changed since it was written, and no child
# was added or removed. Beyond that, the generated outline replaces it and the
# next summarize run writes a new one.
STALE_FRACTION = 0.2

# Edges that make one folder depend on another.
_DEPENDENCY_KINDS = ("IMPORTS", "CALLS", "READS", "MUTATES", "INHERITS")
_LANGUAGE_NAMES = {"python": "Python", "javascript": "JavaScript", "typescript": "TypeScript",
                   "go": "Go", "c": "C", "cpp": "C++", "java": "Java", "csharp": "C#", "rust": "Rust", "php": "PHP",
                   "ruby": "Ruby", "kotlin": "Kotlin", "swift": "Swift"}


def dir_id(path: str) -> str:
    return DIR_PREFIX + path


def is_aggregate(node_id: str) -> bool:
    """Repo and directory nodes, which exist only to organise the others."""
    return node_id == REPO_ID or node_id.startswith(DIR_PREFIX)


@dataclass
class HierarchyReport:
    directories: int = 0
    depends_on: int = 0
    heuristic_summaries: int = 0


def build_hierarchy(store: GraphStore, repo_root: str | Path, commit: bool = True) -> HierarchyReport:
    """Rebuild the repo and directory levels, their edges, depths and summaries.

    The indexer passes commit=False: its whole write is one transaction."""
    report = HierarchyReport()
    modules = {node.id: node for node in store.light_nodes(["module"])}
    symbols = store.light_nodes(["class", "function"])

    # -- the folder tree -----------------------------------------------------
    module_dir = {mid: _parent_dir(node.file_path) for mid, node in modules.items()}
    direct_modules: dict[str, list[str]] = defaultdict(list)
    subdirs: dict[str, set[str]] = defaultdict(set)
    for mid, path in module_dir.items():
        direct_modules[path].append(mid)
        while path:
            parent = _parent_dir(path)
            subdirs[parent].add(path)
            path = parent

    all_dirs = set(subdirs) | set(direct_modules)
    all_dirs.discard("")
    kept = {path for path in all_dirs
            if direct_modules.get(path) or len(subdirs.get(path, ())) != 1}

    def kept_parent(path: str) -> str:
        """Id of the nearest kept ancestor folder, or the repo."""
        path = _parent_dir(path)
        while path and path not in kept:
            path = _parent_dir(path)
        return dir_id(path) if path else REPO_ID

    # -- nodes and containment ------------------------------------------------
    repo_name = Path(repo_root).resolve().name or "repository"
    aggregates: dict[str, Node] = {
        REPO_ID: Node(id=REPO_ID, kind="repo", name=repo_name, file_path="", language="",
                      qualname=""),
    }
    for path in sorted(kept):
        parent = kept_parent(path)
        parent_path = aggregates[parent].file_path if parent in aggregates else _path_of(parent)
        name = path[len(parent_path) + 1:] if parent_path else path
        aggregates[dir_id(path)] = Node(id=dir_id(path), kind="directory", name=name,
                                        file_path=path, qualname=path, parent=parent,
                                        language="")

    contains: list[Edge] = []
    children: dict[str, list[str]] = defaultdict(list)
    for node_id, node in aggregates.items():
        if node.parent:
            children[node.parent].append(node_id)
    module_parent: dict[str, str] = {}
    for mid, path in module_dir.items():
        parent = dir_id(path) if path else REPO_ID
        module_parent[mid] = parent
        children[parent].append(mid)
    for parent, kids in children.items():
        for kid in sorted(kids):
            contains.append(Edge(src=parent, dst=kid, kind="CONTAINS", file_path=""))

    # A symbol whose recorded parent is not a node (the parser misnames classes
    # defined inside functions) is adopted by its module, so everything stays
    # reachable from the root. The edge carries the file, so reparsing that file
    # clears it along with the node.
    known = set(modules) | {symbol.id for symbol in symbols}
    adopted = [symbol for symbol in symbols
               if symbol.parent not in known and symbol.module in modules]
    for symbol in adopted:
        symbol.parent = symbol.module
        contains.append(Edge(src=symbol.module, dst=symbol.id, kind="CONTAINS",
                             file_path=symbol.file_path, line=symbol.start_line))

    # -- what lives under each folder ------------------------------------------
    chain_cache: dict[str, list[str]] = {}

    def chain(node_id: str) -> list[str]:
        """Aggregate ancestors of a module or folder, repo first."""
        if node_id not in chain_cache:
            parent = module_parent.get(node_id) or aggregates[node_id].parent
            chain_cache[node_id] = (chain(parent) if parent else []) + ([parent] if parent else [])
        return chain_cache[node_id]

    languages: dict[str, Counter] = defaultdict(Counter)
    for mid, node in modules.items():
        for ancestor in chain(mid):
            languages[ancestor][node.language] += 1
    for node_id, node in aggregates.items():
        if languages[node_id]:
            node.language = languages[node_id].most_common(1)[0][0]

    most_used: dict[str, list[tuple[int, str]]] = defaultdict(list)
    by_module: dict[str, list[Node]] = defaultdict(list)
    for symbol in symbols:
        by_module[symbol.module].append(symbol)
        if (symbol.is_test or symbol.fan_in == 0 or symbol.module not in modules
                or symbol.name.startswith("_")):
            continue
        for owner in chain(symbol.module):
            _keep_top(most_used[owner], (symbol.fan_in, symbol.qualname or symbol.name), 3)

    # -- DEPENDS_ON between sibling folders ------------------------------------
    module_of = {symbol.id: symbol.module for symbol in symbols}
    module_of.update({mid: mid for mid in modules})
    weights: Counter = Counter()
    marks = ",".join("?" * len(_DEPENDENCY_KINDS))
    for edge in store.conn.execute(
            f"SELECT src, dst, count FROM edges WHERE external = 0 AND kind IN ({marks})",
            _DEPENDENCY_KINDS):
        src, dst = module_of.get(edge["src"]), module_of.get(edge["dst"])
        if not src or not dst or src == dst:
            continue
        a, b = chain(src) + [src], chain(dst) + [dst]
        split = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if split is None:
            continue
        if a[split].startswith(DIR_PREFIX) and b[split].startswith(DIR_PREFIX):
            weights[(a[split], b[split])] += edge["count"]
    depends = [Edge(src=s, dst=d, kind="DEPENDS_ON", file_path="", count=w)
               for (s, d), w in sorted(weights.items())]
    report.depends_on = len(depends)
    depends_out: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for edge in depends:
        depends_out[edge.src].append((edge.count, edge.dst))

    # -- write -----------------------------------------------------------------
    stale = [row["id"] for row in store.conn.execute(
        "SELECT id FROM nodes WHERE kind IN ('repo', 'directory')")
        if row["id"] not in aggregates]
    if stale:
        store._delete_nodes(stale)
    store.conn.execute("DELETE FROM edges WHERE kind = 'DEPENDS_ON'")
    store.conn.execute("DELETE FROM edges WHERE kind = 'CONTAINS' "
                       "AND (src = ? OR src LIKE 'dir:%')", (REPO_ID,))
    store.conn.executemany("UPDATE nodes SET parent = ? WHERE id = ?",
                           [(parent, mid) for mid, parent in module_parent.items()]
                           + [(symbol.parent, symbol.id) for symbol in adopted])

    # Summaries go bottom-up so each level's digest sees its children's final text.
    rows = {row["id"]: row for row in store.conn.execute(
        "SELECT id, summary, summary_source, summary_body_hash, summary_model, summary_basis "
        "FROM nodes WHERE kind IN ('module', 'repo', 'directory')")}
    existing = {node_id: (row["summary"], row["summary_source"], row["summary_body_hash"])
                for node_id, row in rows.items()}
    summaries: dict[str, Optional[str]] = {mid: existing.get(mid, (None,))[0] for mid in modules}

    heuristic_writes: list[tuple[str, str, str]] = []   # (id, summary, body_hash)
    kept_stale: list[tuple] = []                       # written roll-ups kept despite changes
    for mid, node in modules.items():
        current, source, _ = existing.get(mid, (None, None, None))
        if current and source != HEURISTIC:
            continue
        text = _module_summary(by_module.get(mid, []), store, mid)
        summaries[mid] = text
        if text and text != current:
            heuristic_writes.append((mid, text, node.body_hash))

    ordered = sorted(aggregates.values(), key=lambda n: (-len(chain(n.id)), n.id))
    for node in ordered:
        kids = sorted(children.get(node.id, []))
        node.body_hash = _digest([(kid, summaries.get(kid) or "") for kid in kids])
        current, source, summary_hash = existing.get(node.id, (None, None, None))
        # A written summary stands while what it describes is unchanged, or
        # changed only a little since it was written (STALE_FRACTION). The upsert
        # below clears it otherwise, and the heuristic takes its place.
        if current and source != HEURISTIC:
            if summary_hash == node.body_hash:
                summaries[node.id] = current
                continue
            row = rows[node.id]
            now = summary_basis(kids, summaries)
            changed = _changed_fraction(row["summary_basis"], now)
            if changed is not None and changed < STALE_FRACTION:
                summaries[node.id] = current
                kept_stale.append((node.id, current, source, row["summary_model"],
                                   node.body_hash, json.loads(row["summary_basis"])))
                continue
        text = (_repo_summary(store, aggregates, children, most_used[node.id])
                if node.kind == "repo" else
                _directory_summary(node, children.get(node.id, []), aggregates, modules,
                                   most_used[node.id], depends_out[node.id]))
        summaries[node.id] = text
        if text and not (text == current and summary_hash == node.body_hash):
            heuristic_writes.append((node.id, text, node.body_hash))

    store.upsert_nodes(aggregates.values())
    store.upsert_edges(contains + depends)
    for node_id, text, body_hash in heuristic_writes:
        store.set_summary(node_id, text[:MAX_SUMMARY_CHARS], source=HEURISTIC, body_hash=body_hash)
    for node_id, text, source, model, body_hash, basis in kept_stale:
        store.set_summary(node_id, text, source=source, model=model, body_hash=body_hash, basis=basis)
        store.mark_summary_stale(node_id)
    report.heuristic_summaries = len(heuristic_writes)
    report.directories = len(aggregates) - 1

    _update_depths(store)
    if commit:
        store.commit()
    return report


def adopt_orphans(store: GraphStore, paths: list[str]) -> int:
    """The adoption build_hierarchy does, for the symbols of *paths* only: a symbol
    whose recorded parent is not a node goes under its module. Lets an index run
    that skips the full pass (nothing structural changed) leave the same tree."""
    conn = store.conn
    symbols = []
    for start in range(0, len(paths), 400):
        chunk = paths[start:start + 400]
        symbols += conn.execute(
            "SELECT id, parent, module, file_path, start_line FROM nodes "
            f"WHERE kind IN ('class', 'function') AND file_path IN ({','.join('?' * len(chunk))})",
            chunk).fetchall()
    wanted = sorted({row["parent"] for row in symbols if row["parent"]} | {row["module"] for row in symbols})
    existing: set[str] = set()
    for start in range(0, len(wanted), 400):
        chunk = wanted[start:start + 400]
        existing |= {row["id"] for row in conn.execute(
            f"SELECT id FROM nodes WHERE id IN ({','.join('?' * len(chunk))})", chunk)}
    orphans = [row for row in symbols if row["parent"] not in existing and row["module"] in existing]
    conn.executemany("UPDATE nodes SET parent = ? WHERE id = ?",
                     [(row["module"], row["id"]) for row in orphans])
    store.upsert_edges([Edge(src=row["module"], dst=row["id"], kind="CONTAINS",
                             file_path=row["file_path"], line=row["start_line"]) for row in orphans])
    return len(orphans)


# ---------------------------------------------------------------------------
# Depth and child counts, for every node
# ---------------------------------------------------------------------------


def _update_depths(store: GraphStore) -> None:
    kids: dict[str, list[str]] = defaultdict(list)
    for row in store.conn.execute("SELECT src, dst FROM edges WHERE kind = 'CONTAINS'"):
        kids[row["src"]].append(row["dst"])

    depth = {REPO_ID: 0}
    frontier = [REPO_ID]
    while frontier:
        following = []
        for node_id in frontier:
            for kid in kids.get(node_id, ()):
                if kid not in depth:
                    depth[kid] = depth[node_id] + 1
                    following.append(kid)
        frontier = following

    store.conn.execute("UPDATE nodes SET depth = 0, child_count = 0")
    store.conn.executemany("UPDATE nodes SET depth = ?, child_count = ? WHERE id = ?",
                           [(d, len(kids.get(node_id, ())), node_id)
                            for node_id, d in depth.items()])


# ---------------------------------------------------------------------------
# Heuristic summaries
# ---------------------------------------------------------------------------


def _module_summary(members: list[Node], store: GraphStore, module_id: str) -> Optional[str]:
    classes = [n for n in members if n.kind == "class" and n.parent == module_id]
    functions = [n for n in members if n.kind == "function" and n.parent == module_id]
    parts = []
    if classes:
        parts.append(_named("class", "classes", [n.name for n in _by_use(classes)]))
    if functions:
        parts.append(_named("function", "functions", [n.name for n in _by_use(functions)]))
    if not parts:
        imports = sorted({e.dst for e in store.edges_from(module_id, ["IMPORTS"]) if not e.external})
        if not imports:
            return None
        return _clip("Re-exports from " + ", ".join(imports[:3]) + (" …" if len(imports) > 3 else ""))
    return _clip("; ".join(parts))


def _directory_summary(node: Node, kids: list[str], aggregates: dict[str, Node],
                       modules: dict[str, Node], top: list[tuple[int, str]],
                       depends: list[tuple[int, str]]) -> Optional[str]:
    module_names = sorted(modules[k].name for k in kids if k in modules)
    folder_names = sorted(aggregates[k].name for k in kids if k in aggregates)
    parts = []
    if module_names:
        parts.append(_named("module", "modules", module_names))
    if folder_names:
        parts.append(_named("folder", "folders", folder_names))
    if top:
        parts.append("most used: " + ", ".join(name for _, name in sorted(top, reverse=True)))
    if depends:
        names = [aggregates[target].name for _, target in sorted(depends, reverse=True)[:3]
                 if target in aggregates]
        parts.append("depends on " + ", ".join(names))
    return _clip("; ".join(parts)) if parts else None


def _repo_summary(store: GraphStore, aggregates: dict[str, Node],
                  children: dict[str, list[str]], top: list[tuple[int, str]]) -> Optional[str]:
    files = store.conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    if not files:
        return None
    langs = [(_LANGUAGE_NAMES.get(row["language"], row["language"]), row["n"]) for row in
             store.conn.execute("SELECT language, COUNT(*) AS n FROM files "
                                "GROUP BY language ORDER BY n DESC")]
    parts = [f"{files} source files (" + ", ".join(f"{name} {n}" for name, n in langs) + ")"]
    folders = sorted(aggregates[k].name for k in children.get(REPO_ID, []) if k in aggregates)
    if folders:
        parts.append("top level: " + ", ".join(folders[:5]) + (" …" if len(folders) > 5 else ""))
    if top:
        parts.append("most used: " + ", ".join(name for _, name in sorted(top, reverse=True)))
    return _clip("; ".join(parts))


def _named(singular: str, plural: str, names: list[str], limit: int = 4) -> str:
    label = singular if len(names) == 1 else f"{len(names)} {plural}"
    shown = ", ".join(names[:limit]) + (" …" if len(names) > limit else "")
    return f"{label} {shown}"


def _by_use(nodes: list[Node]) -> list[Node]:
    """Public names first, then the most called."""
    return sorted(nodes, key=lambda n: (n.name.startswith("_"), -n.fan_in, n.start_line))


def _keep_top(heap: list[tuple[int, str]], item: tuple[int, str], size: int) -> None:
    if any(name == item[1] for _, name in heap):
        return
    if len(heap) < size:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def summary_basis(kids: Iterable[str], summaries: dict[str, Optional[str]]) -> dict[str, str]:
    """{child id: short hash of its summary} — what a roll-up summary was written from."""
    return {kid: hashlib.sha1((summaries.get(kid) or "").encode("utf-8", errors="replace"))
            .hexdigest()[:12] for kid in kids}


def children_digest(store: GraphStore, node_id: str) -> tuple[str, dict[str, str]]:
    """(body hash, basis) of a folder or repo node from its children as stored now.

    Matches what build_hierarchy computes, so a roll-up written here is seen as
    current by the next index run."""
    summaries = {row["dst"]: row["summary"] for row in store.conn.execute(
        "SELECT edges.dst, nodes.summary FROM edges LEFT JOIN nodes ON nodes.id = edges.dst "
        "WHERE edges.src = ? AND edges.kind = 'CONTAINS'", (node_id,))}
    kids = sorted(summaries)
    return _digest([(kid, summaries.get(kid) or "") for kid in kids]), summary_basis(kids, summaries)


def _changed_fraction(basis_json: Optional[str], now: dict[str, str]) -> Optional[float]:
    """Share of children whose summary changed since *basis*; None when a child was
    added or removed, or there is no basis to compare with."""
    if not basis_json:
        return None
    basis = json.loads(basis_json)
    if set(basis) != set(now) or not now:
        return None
    return sum(1 for kid in now if basis[kid] != now[kid]) / len(now)


def _clip(text: str) -> str:
    return text if len(text) <= MAX_SUMMARY_CHARS else text[:MAX_SUMMARY_CHARS - 1].rstrip() + "…"


def _digest(items: Iterable[tuple[str, str]]) -> str:
    hasher = hashlib.sha1()
    for key, value in items:
        hasher.update(f"{key}\0{value}\n".encode("utf-8", errors="replace"))
    return hasher.hexdigest()[:16]


def _parent_dir(path: str) -> str:
    parent = str(PurePosixPath(path).parent)
    return "" if parent == "." else parent


def _path_of(node_id: str) -> str:
    return node_id[len(DIR_PREFIX):] if node_id.startswith(DIR_PREFIX) else ""


__all__ = ["build_hierarchy", "HierarchyReport", "REPO_ID", "DIR_PREFIX", "dir_id",
           "is_aggregate", "HEURISTIC", "STALE_FRACTION", "children_digest", "summary_basis"]
