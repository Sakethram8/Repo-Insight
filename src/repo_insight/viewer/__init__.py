# viewer/__init__.py
"""Build the interactive browser map.

The layout is computed here rather than in the browser. Two reasons: a force
simulation over thousands of nodes is what makes web graph views crawl, and a
nested layout reads far better than a hairball. It follows the containment tree
bottom-up: functions sit in their module's disc, and each folder packs its
modules and subfolders into a disc of its own, placing the most connected
neighbours side by side. Discs never overlap, and the same repo always draws the
same way. Zoomed out, the page shows only folders and the dependencies between them.

It also carries the reading tree (reading_tree.py), so a person can walk the
code the way an agent does: "Start here" lists the entry points; picking one plays
its story step by step on the map; any function shows its route from an entry
point ("you are here"). Stories are computed here, with the same `walk` the agents
use, over the nodes the page shows; the page only plays them.

Output is one self-contained HTML file: no server, no CDN, no build step.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Optional


from ..reading_tree import ENTRY_ORDER, GUESSED_LINKS, ROOT as TREE_ROOT, SHARED, UNREACHED, place, walk
from ..store import GraphStore

logger = logging.getLogger(__name__)

_TEMPLATE = Path(__file__).with_name("template.html")
_PLACEHOLDER = "/*__GRAPH_DATA__*/"

# Edge kinds worth drawing, in draw order (later kinds paint on top).
_VISIBLE_EDGE_KINDS = (
    "IMPORTS", "CONTAINS", "CALLS", "REFERS", "READS", "MUTATES", "RETURNS", "ACCEPTS",
    "RAISES", "INHERITS", "DEPENDS_ON",
)
ENTRIES_PER_KIND = 8
ENTRY_WALK = {"max_nodes": 60, "max_depth": 6}    # an entry point's story: kept whole on the map
NODE_WALK = {"max_nodes": 30, "max_depth": 4}     # any other function's, over what the map shows
EFFECT_EXITS = ("network", "database", "filesystem", "process")
# Walk step flags, as bits.
IF, SEEN, GUESS, IMPLIED = 1, 2, 4, 8
FOLDER_PADDING = 26.0   # space between a folder's contents and its drawn edge
GAP = 14.0              # space between neighbouring discs inside a folder
ROOT = "<repo>"


def build_viewer(store: GraphStore, output_path: str | Path, *,
                 max_nodes: int = 2500, max_modules: Optional[int] = None,
                 repo_name: str = "repository") -> Path:
    """Write the interactive map for *store* to *output_path*."""
    payload = build_payload(store, max_nodes=max_nodes, max_modules=max_modules,
                            repo_name=repo_name)
    html = _TEMPLATE.read_text(encoding="utf-8")
    if _PLACEHOLDER not in html:
        raise RuntimeError("viewer template is missing its data placeholder")

    data = _script_safe(json.dumps(payload, separators=(",", ":"), default=str))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html.replace(_PLACEHOLDER, data), encoding="utf-8")
    return output_path


def _script_safe(data: str) -> str:
    """JSON that cannot end the <script> it sits in, whatever the repository says.

    `</script>` in a docstring would otherwise close the tag and run what follows.
    These escapes are still valid JSON and decode to the original characters.
    """
    return (data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def build_payload(store: GraphStore, *, max_nodes: int = 2500,
                  max_modules: Optional[int] = None,
                  repo_name: str = "repository") -> dict:
    """Assemble nodes, edges, layout and metadata for the page."""
    entries = _entry_points(store)
    must: set[str] = set()
    for group in entries:
        for item in group["top"]:
            must.add(item["id"])
            must.update(step.node_id for step in walk(store, item["id"], **ENTRY_WALK))
    all_dirs = list(store.iter_nodes(kind="directory"))
    all_modules = list(store.iter_nodes(kind="module"))
    tests_only = _tests_only(all_dirs + all_modules)
    kept = _select_nodes(store, max_nodes, must, max_modules=max_modules,
                         all_dirs=all_dirs, all_modules=all_modules)
    kept_ids = {node.id for node in kept}

    edges = [
        edge for edge in store.all_edges(list(_VISIBLE_EDGE_KINDS))
        if not edge.external and edge.src in kept_ids and edge.dst in kept_ids
        and edge.src != edge.dst
    ]

    folders = [node for node in kept if node.kind == "directory"]
    modules_shown = sum(1 for node in kept if node.kind == "module")
    positions, radii = _layout(kept, edges)
    stats = store.stats()

    index = {node.id: i for i, node in enumerate(kept)}
    reading = _reading(store, kept, index, entries)
    node_payload = []
    for node in kept:
        (x, y), r = positions[node.id], radii.get(node.id, 0.0)
        node_payload.append({
            "id": node.id,
            "n": node.name,
            "k": node.kind,
            "m": node.module,
            "f": node.file_path,
            "l": node.start_line,
            "s": node.summary or "",
            "ss": node.summary_source or "",
            **({"fl": node.flow_summary} if node.flow_summary else {}),
            "sig": node.signature() if node.kind == "function" else node.name,
            "in": node.fan_in,
            "out": node.fan_out,
            "t": 1 if tests_only.get(node.id, node.is_test) else 0,
            "lang": node.language,
            "p": node.parent or "",
            "d": node.depth,
            "x": round(x, 1),
            "y": round(y, 1),
            **({"r": round(r, 1), "c": node.child_count} if node.kind == "directory" else {}),
            **reading["per_node"].get(node.id, {}),
        })

    edge_payload = [
        {
            "s": edge.src, "t": edge.dst, "k": edge.kind,
            "d": edge.detail or "", "w": edge.summary or "",
            **({"n": edge.count} if edge.kind == "DEPENDS_ON" else {}),
            **({"c": 1} if edge.conditional else {}),
        }
        for edge in edges
        # A class named in a type annotation is a REFERS edge too; only a function
        # handed on as a value (a callback, a view) is worth a line.
        if edge.kind != "REFERS" or (index.get(edge.dst) is not None
                                     and kept[index[edge.dst]].kind == "function")
    ]

    return {
        "repo": repo_name,
        "nodes": node_payload,
        "edges": edge_payload,
        "modules": sorted({node.module for node in kept if node.module}),
        "start": reading["start"],
        "walks": reading["walks"],
        "stats": {
            "files": stats["files"],
            "directories": len(folders),
            "modules_total": len(all_modules),
            "modules_shown": modules_shown,
            "nodes_total": stats["nodes"],
            "nodes_shown": len(node_payload),
            "edges_total": stats["edges"],
            "edges_shown": len(edge_payload),
            "summarized": stats["summarized"],
            "summarized_edges": stats["summarized_edges"],
            "languages": stats["languages"],
            "edge_kinds": stats["edge_kinds"],
        },
    }


def _select_nodes(store: GraphStore, max_nodes: int, must: set[str] = frozenset(), *,
                  max_modules: Optional[int] = None,
                  all_dirs: Optional[list] = None,
                  all_modules: Optional[list] = None) -> list:
    """Keep folders and modules (capping low-activity leaf modules on monorepos), the
    entry points and their stories (*must*), and the most connected classes and functions."""
    dirs = list(store.iter_nodes(kind="directory")) if all_dirs is None else all_dirs
    modules = list(store.iter_nodes(kind="module")) if all_modules is None else all_modules
    others = [n for n in store.iter_nodes() if n.kind in ("class", "function")]

    module_budget = (max(1, int(max_modules)) if max_modules is not None
                     else max(200, int(max_nodes * 0.6)))
    if len(modules) <= module_budget:
        structure = dirs + modules
        others.sort(key=lambda n: (n.id not in must, -(n.fan_in * 2 + n.fan_out), n.is_test, n.id))
        budget = max(max_nodes - len(structure), sum(1 for n in others if n.id in must))
        return structure + others[:budget]

    # Monorepo cap: never drop a module that holds an entry-point story step (*must*).
    must_symbols = [n for n in others if n.id in must]
    must_modules = {n.module for n in must_symbols if n.module} | {m.id for m in modules if m.id in must}
    score: dict[str, int] = defaultdict(int)
    for sym in others:
        if sym.module:
            score[sym.module] += sym.fan_in * 2 + sym.fan_out
    for row in store.conn.execute(
            "SELECT src, dst, count FROM edges WHERE kind = 'IMPORTS' AND external = 0"):
        score[row["src"]] += row["count"]
        score[row["dst"]] += row["count"] * 2
    ranked_modules = sorted(
        modules,
        key=lambda m: (m.id not in must_modules, m.is_test, -(score[m.id] + m.fan_in * 2 + m.fan_out), m.id),
    )
    kept_modules = ranked_modules[:max(module_budget, len(must_modules))]
    kept_module_ids = {m.id for m in kept_modules}

    # Keep only folders that hold at least one kept module in their subtree.
    dir_by_id = {d.id: d for d in dirs}
    active_dirs: set[str] = set()
    for mod in kept_modules:
        parent = mod.parent
        while parent in dir_by_id and parent not in active_dirs:
            active_dirs.add(parent)
            parent = dir_by_id[parent].parent
    kept_dirs = [d for d in dirs if d.id in active_dirs]

    eligible = [n for n in others if not n.module or n.module in kept_module_ids]
    eligible.sort(key=lambda n: (n.id not in must, -(n.fan_in * 2 + n.fan_out), n.is_test, n.id))
    symbol_budget = max(max_nodes - len(kept_dirs) - len(kept_modules),
                        len(must_symbols), max_nodes // 4)
    return kept_dirs + kept_modules + eligible[:symbol_budget]


def _has_tree(store: GraphStore) -> bool:
    return store.conn.execute("SELECT 1 FROM reading_tree LIMIT 1").fetchone() is not None


def _entry_points(store: GraphStore) -> list[dict]:
    """Entry points by kind, each ranked by how much code its routes lead to."""
    if not _has_tree(store):
        return []
    conn = store.conn
    reach = {row["origin"]: row["n"] for row in conn.execute(
        "SELECT origin, count(*) AS n FROM reading_tree WHERE origin IS NOT NULL GROUP BY origin")}
    why = {}
    for row in conn.execute("SELECT node_id, kind, evidence FROM boundaries "
                            "WHERE direction = 'entry' AND kind != 'test'"):
        why.setdefault((row["node_id"], row["kind"]), row["evidence"])
    by_kind: dict[str, list[str]] = defaultdict(list)
    for row in conn.execute("SELECT node_id, role FROM reading_tree WHERE parent = ?", (TREE_ROOT,)):
        by_kind[row["role"]].append(row["node_id"])
    groups = []
    for kind in ENTRY_ORDER:
        members = sorted(by_kind.get(kind, ()), key=lambda n: (-reach.get(n, 0), n))
        if members:
            groups.append({"kind": kind, "count": len(members), "top": [
                {"id": node_id, "leads": reach.get(node_id, 1), "why": why.get((node_id, kind), "")}
                for node_id in members[:ENTRIES_PER_KIND]]})
    return groups


def _reading(store: GraphStore, kept: list, index: dict[str, int], entries: list[dict]) -> dict:
    """The reading tree, shaped for the page.

    per_node   "rt" its route from an entry point: node indexes, or a short name for a
               step not on the map; "rg" which steps are guesses; "rk" how the route
               starts ("cli", or "unreached: why"); "ex" its exits; "role" if it is an
               entry point
    walks      node index → its story: [node index, depth, flags, calls left off the map]
    start      the entry points, the shared shelf and what nothing reaches
    """
    result: dict = {"per_node": {}, "walks": {}, "start": None}
    if not _has_tree(store):
        return result
    conn = store.conn
    kept_ids = set(index)
    entry_ids = {item["id"] for group in entries for item in group["top"]}
    roles = {row["node_id"]: row["role"] for row in conn.execute(
        "SELECT node_id, role FROM reading_tree WHERE role IS NOT NULL")}
    reasons = {row["node_id"]: row["reason"] for row in conn.execute(
        "SELECT node_id, reason FROM reading_tree WHERE role = 'probable'")}
    exits: dict[str, list[str]] = defaultdict(list)
    for row in conn.execute("SELECT node_id, kind, target FROM boundaries WHERE direction = 'exit' "
                            "ORDER BY node_id, line"):
        if row["kind"] in EFFECT_EXITS and len(exits[row["node_id"]]) < 4:
            exits[row["node_id"]].append(f"{row['kind']}: {row['target']}")

    def label(node_id: str) -> str:
        return ".".join(node_id.rsplit(".", 2)[-2:])

    for node in kept:
        if node.kind not in ("function", "class"):
            continue
        info: dict = {}
        where = place(store, node.id)
        if where is not None:
            info["rt"] = [index[step] if step in kept_ids else label(step) for step in where.route]
            guesses = [i + 1 for i, link in enumerate(where.links) if link in GUESSED_LINKS]
            if guesses:
                info["rg"] = guesses
            info["rk"] = (roles.get(where.route[0]) or "entry") if where.reached else (
                "unreached: " + (reasons.get(where.route[0]) or "nothing reaches it"))
        if node.id in roles and roles[node.id] != "probable":
            info["role"] = roles[node.id]
        if exits.get(node.id):
            info["ex"] = exits[node.id]       # not "x": that is the node's position
        result["per_node"][node.id] = info

        steps = walk(store, node.id, within=kept_ids,
                     **(ENTRY_WALK if node.id in entry_ids else NODE_WALK))
        if len(steps) > 1 or steps[0].hidden:
            result["walks"][index[node.id]] = [
                [index[step.node_id], step.depth,
                 (IF if step.conditional else 0) | (SEEN if step.seen else 0)
                 | (GUESS if step.how in GUESSED_LINKS else 0)
                 | (IMPLIED if step.how and step.how not in GUESSED_LINKS else 0),
                 step.hidden]
                for step in steps]

    total = conn.execute("SELECT count(*) FROM reading_tree").fetchone()[0]
    unreached = conn.execute("SELECT COALESCE(sum(subtree), 0) FROM reading_tree WHERE parent = ?",
                             (UNREACHED,)).fetchone()[0]
    shared = [{"i": index[row["node_id"]], "holds": row["subtree"]} for row in conn.execute(
        "SELECT node_id, subtree FROM reading_tree WHERE parent = ? ORDER BY subtree DESC LIMIT 12",
        (SHARED,)) if row["node_id"] in index][:5]
    result["start"] = {
        "entries": [{"kind": group["kind"], "count": group["count"],
                     "top": [{"i": index[item["id"]], "leads": item["leads"], "why": item["why"]}
                             for item in group["top"] if item["id"] in index]}
                    for group in entries],
        "shared": shared,
        "unreached": {"n": unreached, "of": total},
    }
    return result


def _layout(nodes: list, edges: list) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
    """Positions for every node, and the radius of each folder and module disc."""
    by_id = {node.id: node for node in nodes}
    members: dict[str, list] = defaultdict(list)          # module → its classes and functions
    children: dict[str, list[str]] = defaultdict(list)    # folder or root → folders and modules
    for node in nodes:
        if node.kind in ("class", "function"):
            members[node.module].append(node)
        elif node.kind in ("module", "directory"):
            parent = node.parent if node.parent in by_id else ROOT
            children[parent].append(node.id)

    radii: dict[str, float] = {}
    for node in nodes:
        if node.kind == "module":
            radii[node.id] = 12.0 * math.sqrt(max(len(members[node.id]) + 1, 1)) + 6.0

    weights = _sibling_weights(nodes, edges, by_id)

    offsets: dict[str, tuple[float, float]] = {}          # child → centre relative to its container

    def pack(container: str) -> float:
        kids = sorted(children.get(container, []))
        for kid in kids:
            if kid not in radii:
                radii[kid] = pack(kid)
        placed = _pack_discs(kids, radii, weights.get(container, {}))
        offsets.update(placed)
        if not placed:
            return FOLDER_PADDING
        return max(math.hypot(x, y) + radii[kid] for kid, (x, y) in placed.items()) + FOLDER_PADDING

    pack(ROOT)

    positions: dict[str, tuple[float, float]] = {}

    def place(container: str, cx: float, cy: float) -> None:
        for kid in children.get(container, []):
            dx, dy = offsets[kid]
            positions[kid] = (cx + dx, cy + dy)
            place(kid, cx + dx, cy + dy)

    place(ROOT, 0.0, 0.0)

    for module_id, group in members.items():
        if module_id not in positions:
            continue
        cx, cy = positions[module_id]
        radius = radii[module_id] - 6.0
        group.sort(key=lambda n: (-n.fan_in, n.id))
        for j, node in enumerate(group, start=1):
            # Phyllotaxis: even spacing without clumping, and stable across runs.
            angle = j * 2.399963229728653
            distance = radius * math.sqrt((j + 0.5) / (len(group) + 1))
            positions[node.id] = (cx + distance * math.cos(angle), cy + distance * math.sin(angle))

    for node in nodes:
        positions.setdefault(node.id, (0.0, 0.0))
    return positions, {k: v for k, v in radii.items() if by_id.get(k) and by_id[k].kind == "directory"}


def _sibling_weights(nodes: list, edges: list, by_id: dict) -> dict[str, dict[tuple[str, str], float]]:
    """For each container, how strongly each pair of its children is connected."""
    container_of = {node.id: (node.parent if node.parent in by_id else ROOT)
                    for node in nodes if node.kind in ("module", "directory")}
    module_of = {node.id: node.module for node in nodes if node.kind in ("class", "function")}

    def chain(node_id: str) -> list[str]:
        path = []
        while node_id in container_of:
            path.append(node_id)
            node_id = container_of[node_id]
        return [ROOT] + path[::-1]

    weights: dict[str, dict[tuple[str, str], float]] = defaultdict(lambda: defaultdict(float))
    for edge in edges:
        if edge.kind in ("CONTAINS", "DEPENDS_ON"):
            continue
        a = chain(module_of.get(edge.src, edge.src))
        b = chain(module_of.get(edge.dst, edge.dst))
        split = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if split is None or split == 0:
            continue
        key = tuple(sorted((a[split], b[split])))
        weights[a[split - 1]][key] += edge.count
    return weights


def _pack_discs(ids: list[str], radii: dict[str, float],
                weights: dict[tuple[str, str], float]) -> dict[str, tuple[float, float]]:
    """Place discs around the origin without overlap, neighbours by connection.

    Greedy: the best-connected disc goes in the middle; each next one is the disc
    most connected to those already placed, set down touching one of them at the
    free spot closest to its connections (or to the middle, if it has none).
    """
    if not ids:
        return {}
    link: dict[str, dict[str, float]] = defaultdict(dict)
    for (a, b), w in weights.items():
        link[a][b] = link[a].get(b, 0.0) + w
        link[b][a] = link[b].get(a, 0.0) + w

    remaining = set(ids)
    first = min(ids, key=lambda i: (-sum(link[i].values()), -radii[i], i))
    placed: dict[str, tuple[float, float]] = {first: (0.0, 0.0)}
    remaining.discard(first)
    # How strongly each unplaced disc is tied to the placed ones, kept up to date
    # as discs go down instead of re-summed each time.
    pull: dict[str, float] = defaultdict(float)
    for other, w in link[first].items():
        pull[other] += w

    # Overlap checks only look at nearby grid cells.
    cell = 2 * max(radii[i] for i in ids) + GAP
    grid: dict[tuple[int, int], list[str]] = defaultdict(list)
    key = lambda x, y: (math.floor(x / cell), math.floor(y / cell))
    grid[key(0.0, 0.0)].append(first)
    frontier = {first}

    def free(x: float, y: float, r: float) -> bool:
        gx, gy = key(x, y)
        for cx in (gx - 1, gx, gx + 1):
            for cy in (gy - 1, gy, gy + 1):
                for other in grid.get((cx, cy), ()):
                    px, py = placed[other]
                    if math.hypot(x - px, y - py) < radii[other] + r + GAP - 1e-6:
                        return False
        return True

    while remaining:
        best = max(remaining, key=lambda i: (pull[i], radii[i], i))
        remaining.discard(best)
        r = radii[best]
        partners = [(w, placed[p]) for p, w in link[best].items() if p in placed]
        if partners:
            total = sum(w for w, _ in partners)
            target = (sum(w * x for w, (x, _) in partners) / total,
                      sum(w * y for w, (_, y) in partners) / total)
        else:
            target = (0.0, 0.0)

        # Try spots touching the frontier discs nearest the target. A disc with
        # no free spot left around it leaves the frontier for good, so the search
        # always reaches real gaps at the edge of the cluster.
        spot, spot_cost = None, math.inf
        while spot is None:
            anchors = sorted(frontier, key=lambda p: math.hypot(placed[p][0] - target[0],
                                                                placed[p][1] - target[1]))[:12]
            for anchor in anchors:
                ax, ay = placed[anchor]
                reach = radii[anchor] + r + GAP
                room = False
                for step in range(24):
                    angle = step * math.pi / 12
                    x, y = ax + reach * math.cos(angle), ay + reach * math.sin(angle)
                    if not free(x, y, r):
                        continue
                    room = True
                    cost = math.hypot(x - target[0], y - target[1]) + 0.35 * math.hypot(x, y)
                    if cost < spot_cost:
                        spot, spot_cost = (x, y), cost
                if not room:
                    frontier.discard(anchor)
        placed[best] = spot
        frontier.add(best)
        grid[key(*spot)].append(best)
        for other, w in link[best].items():
            if other in remaining:
                pull[other] += w

    # Centre the group on the origin so the container disc fits it tightly.
    cx = sum(x for x, _ in placed.values()) / len(placed)
    cy = sum(y for _, y in placed.values()) / len(placed)
    return {i: (x - cx, y - cy) for i, (x, y) in placed.items()}


def _tests_only(nodes: list) -> dict[str, bool]:
    """A folder counts as tests when every module under it is a test module."""
    by_id = {node.id: node for node in nodes}
    verdict: dict[str, bool] = {}
    for node in nodes:
        if node.kind != "module":
            continue
        folder = node.parent
        seen = set()
        while folder in by_id and by_id[folder].kind == "directory" and folder not in seen:
            seen.add(folder)
            verdict[folder] = verdict.get(folder, True) and node.is_test
            folder = by_id[folder].parent
    return verdict


__all__ = ["build_viewer", "build_payload"]
