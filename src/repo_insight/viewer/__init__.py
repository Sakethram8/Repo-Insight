# viewer/__init__.py
"""Build the interactive browser map.

The layout is computed here rather than in the browser. Two reasons: a force
simulation over thousands of nodes is what makes web graph views crawl, and a
module-clustered layout reads far better than a hairball — functions sit inside
their module's disc, so the picture matches how people think about the code.

Output is one self-contained HTML file: no server, no CDN, no build step.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from ..store import GraphStore

logger = logging.getLogger(__name__)

_TEMPLATE = Path(__file__).with_name("template.html")
_PLACEHOLDER = "/*__GRAPH_DATA__*/"

# Edge kinds worth drawing, in draw order (later kinds paint on top).
_VISIBLE_EDGE_KINDS = (
    "IMPORTS", "CONTAINS", "CALLS", "READS", "MUTATES", "RETURNS", "ACCEPTS",
    "RAISES", "INHERITS",
)


def build_viewer(store: GraphStore, output_path: str | Path, *,
                 max_nodes: int = 2500, repo_name: str = "repository") -> Path:
    """Write the interactive map for *store* to *output_path*."""
    payload = build_payload(store, max_nodes=max_nodes, repo_name=repo_name)
    html = _TEMPLATE.read_text(encoding="utf-8")
    if _PLACEHOLDER not in html:
        raise RuntimeError("viewer template is missing its data placeholder")

    data = json.dumps(payload, separators=(",", ":"), default=str)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html.replace(_PLACEHOLDER, data), encoding="utf-8")
    return output_path


def build_payload(store: GraphStore, *, max_nodes: int = 2500,
                  repo_name: str = "repository") -> dict:
    """Assemble nodes, edges, layout and metadata for the page."""
    kept = _select_nodes(store, max_nodes)
    kept_ids = {node.id for node in kept}

    edges = [
        edge for edge in store.all_edges(list(_VISIBLE_EDGE_KINDS))
        if not edge.external and edge.src in kept_ids and edge.dst in kept_ids
        and edge.src != edge.dst
    ]

    positions = _layout(kept, edges)
    stats = store.stats()

    node_payload = []
    for node in kept:
        x, y = positions[node.id]
        node_payload.append({
            "id": node.id,
            "n": node.name,
            "k": node.kind,
            "m": node.module,
            "f": node.file_path,
            "l": node.start_line,
            "s": node.summary or "",
            "ss": node.summary_source or "",
            "sig": node.signature() if node.kind == "function" else node.name,
            "in": node.fan_in,
            "out": node.fan_out,
            "t": 1 if node.is_test else 0,
            "lang": node.language,
            "x": round(x, 1),
            "y": round(y, 1),
        })

    edge_payload = [
        {
            "s": edge.src, "t": edge.dst, "k": edge.kind,
            "d": edge.detail or "", "w": edge.summary or "",
        }
        for edge in edges
    ]

    return {
        "repo": repo_name,
        "nodes": node_payload,
        "edges": edge_payload,
        "modules": sorted({node.module for node in kept if node.module}),
        "stats": {
            "files": stats["files"],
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


def _select_nodes(store: GraphStore, max_nodes: int) -> list:
    """Keep every module, then the most connected classes and functions."""
    modules = list(store.iter_nodes(kind="module"))
    others = [n for n in store.iter_nodes() if n.kind != "module"]
    others.sort(key=lambda n: (-(n.fan_in * 2 + n.fan_out), n.is_test, n.id))
    budget = max(max_nodes - len(modules), 0)
    return modules + others[:budget]


def _layout(nodes: list, edges: list) -> dict[str, tuple[float, float]]:
    """Module-clustered layout: modules laid out by their dependencies, then
    each module's members arranged inside its own disc."""
    members: dict[str, list] = defaultdict(list)
    for node in nodes:
        members[node.module or node.id].append(node)

    module_ids = sorted(members)
    index = {module: i for i, module in enumerate(module_ids)}

    weights = np.zeros((len(module_ids), len(module_ids)), dtype=np.float32)
    node_module = {node.id: (node.module or node.id) for node in nodes}
    for edge in edges:
        src = index.get(node_module.get(edge.src, ""))
        dst = index.get(node_module.get(edge.dst, ""))
        if src is None or dst is None or src == dst:
            continue
        weights[src, dst] += 1.0
        weights[dst, src] += 1.0

    centers = _force_layout(weights, sizes=np.array(
        [max(len(members[m]), 1) for m in module_ids], dtype=np.float32))

    positions: dict[str, tuple[float, float]] = {}
    for i, module in enumerate(module_ids):
        group = sorted(members[module], key=lambda n: (n.kind != "module", -n.fan_in, n.id))
        radius = 12.0 * math.sqrt(len(group))
        cx, cy = float(centers[i, 0]), float(centers[i, 1])
        for j, node in enumerate(group):
            if node.kind == "module":
                positions[node.id] = (cx, cy)
                continue
            # Phyllotaxis: even spacing without clumping, and stable across runs.
            angle = j * 2.399963229728653
            distance = radius * math.sqrt((j + 0.5) / max(len(group), 1))
            positions[node.id] = (cx + distance * math.cos(angle),
                                  cy + distance * math.sin(angle))
    return positions


def _force_layout(weights: np.ndarray, sizes: np.ndarray, iterations: int = 400,
                  seed: int = 7) -> np.ndarray:
    """Small vectorized spring layout over the module graph.

    Module counts are in the hundreds, so the O(n²) form is fine and gives a
    deterministic result — the same repo always draws the same way.
    """
    count = weights.shape[0]
    if count == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if count == 1:
        return np.zeros((1, 2), dtype=np.float32)

    rng = np.random.default_rng(seed)
    positions = rng.normal(scale=200.0, size=(count, 2)).astype(np.float32)
    scale = 90.0 + 26.0 * np.sqrt(sizes)
    temperature = 320.0

    for step in range(iterations):
        delta = positions[:, None, :] - positions[None, :, :]
        distance = np.sqrt((delta ** 2).sum(-1)) + 1e-3
        np.fill_diagonal(distance, np.inf)

        repulsion = (delta / distance[..., None] ** 2) * (scale[:, None, None] * 260.0)
        attraction = -delta * (weights[..., None] * 0.0055)
        force = (repulsion + attraction).sum(axis=1)

        force -= positions * 0.012                      # keep the drawing bounded
        magnitude = np.linalg.norm(force, axis=1, keepdims=True) + 1e-6
        positions += (force / magnitude) * np.minimum(magnitude, temperature)
        temperature *= 0.985

    positions -= positions.mean(axis=0)
    return positions


__all__ = ["build_viewer", "build_payload"]
