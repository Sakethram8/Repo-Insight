# graph/__init__.py
"""In-memory traversal over the stored graph.

The store is the system of record; this is the working copy. Edges are loaded
once into adjacency dicts, which makes BFS and shortest-path queries
sub-millisecond even on large repositories — the same reason the vector search
stays exact rather than approximate.

Every traversal result carries the path that reached it. "get_queryset is 2 hops
from build_filter" is far less useful than "build_filter → get_queryset → get".
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable, Optional

from ..model import DATAFLOW_EDGE_KINDS, Edge, Node
from ..store import GraphStore

logger = logging.getLogger(__name__)

# Traversals follow control flow by default; data-flow edges are opt-in so a
# blast radius does not silently include everything sharing a type.
DEFAULT_TRAVERSAL_KINDS = ("CALLS",)
# Looking for what depends on a function also follows a constructor call to __init__
# (INITS), a call to a base method that an override may answer (DISPATCHES) and a
# function used as a value (REFERS: a callback, a registered view).
# A test that names a function in a string (text_links.py) is about that one, often cut out of
# its file: it does not reach what the function calls. Followed one step, never further.
IN_TEXT = "named in a string"
CALLER_KINDS = ("CALLS", "INITS", "DISPATCHES", "REFERS")


_TRUST = {"code": 2, "observed": 1, "inferred": 0}


NAME_BOOST = 3          # tests_reaching: class weight x (1 + 3 x shared words)


def _words(text: str) -> set[str]:
    """Lower-case words of an identifier or path, split at case changes and punctuation."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    out = set()
    for word in re.split(r"[^A-Za-z0-9]+", text.lower()):
        if len(word) > 2:
            out.add(word)
            if word.endswith("s"):
                out.add(word[:-1])
    return out


def _weaker(a: str, b: str) -> str:
    """Of two links on one path, the one to trust less: a guess anywhere makes it a guess."""
    return a if _TRUST.get(a, 0) <= _TRUST.get(b, 0) else b


@dataclass
class Hit:
    """One node reached by a traversal, with how it was reached."""

    id: str
    distance: int
    path: list[str] = field(default_factory=list)
    via: str = "CALLS"
    node: Optional[Node] = None
    link: str = "code"          # the weakest link on the path: code, observed or inferred

    def path_str(self, short: bool = True) -> str:
        parts = [p.rsplit(".", 1)[-1] if short else p for p in self.path]
        return " → ".join(parts)

    def to_dict(self, include_summary: bool = True) -> dict:
        data = {"fqn": self.id, "distance": self.distance, "path": self.path_str()}
        if self.link != "code":
            data["link"] = self.link      # observed: seen running; inferred: a guess
        if self.node is not None:
            data["kind"] = self.node.kind
            data["file"] = f"{self.node.file_path}:{self.node.start_line}"
            if include_summary and self.node.summary:
                data["summary"] = self.node.summary
            elif include_summary and self.node.docstring:
                data["summary"] = self.node.docstring.split("\n")[0][:160]
        return data


class CodeGraph:
    """Adjacency view of one repository's graph."""

    def __init__(self, store: GraphStore):
        self.store = store
        self.out: dict[str, list[Edge]] = defaultdict(list)
        self.inc: dict[str, list[Edge]] = defaultdict(list)
        self._node_cache: dict[str, Optional[Node]] = {}
        self._module_graph: Optional[dict] = None
        self._common: Optional[set[str]] = None
        self.edge_count = 0
        self._load()

    def _load(self) -> None:
        calls: dict[tuple[str, str], Edge] = {}
        for edge in self.store.all_edges():
            self.out[edge.src].append(edge)
            self.inc[edge.dst].append(edge)
            self.edge_count += 1
            if edge.kind == "CALLS" and not edge.external:
                calls[(edge.src, edge.dst)] = edge
        # Calls seen running: they confirm a link in the code, or add one the code's
        # text never shows (dispatch, getattr, operators, registries).
        for src, dst, count in self.store.observed_calls():
            edge = calls.get((src, dst))
            if edge is not None:
                edge.observed = True
                continue
            edge = Edge(src=src, dst=dst, kind="CALLS", count=count, observed=True, static=False)
            self.out[src].append(edge)
            self.inc[dst].append(edge)
            self.edge_count += 1

    # -- node access --------------------------------------------------------

    def node(self, node_id: str) -> Optional[Node]:
        if node_id not in self._node_cache:
            self._node_cache[node_id] = self.store.get_node(node_id)
        return self._node_cache[node_id]

    def hydrate(self, hits: list[Hit]) -> list[Hit]:
        """Attach Node objects to hits in one query."""
        missing = [h.id for h in hits if h.id not in self._node_cache]
        if missing:
            self._node_cache.update(self.store.get_nodes(missing))
            for node_id in missing:
                self._node_cache.setdefault(node_id, None)
        for hit in hits:
            hit.node = self._node_cache.get(hit.id)
        return hits

    def resolve(self, name: str) -> Optional[str]:
        """Accept an exact FQN or a bare name and return the best node id."""
        if self.node(name) is not None:
            return name
        candidates = self.store.find_nodes_by_name(name, limit=1)
        return candidates[0].id if candidates else None

    # -- direct neighbours --------------------------------------------------

    def callers(self, node_id: str) -> list[Edge]:
        return [e for e in self.inc.get(node_id, []) if e.kind == "CALLS"]

    def callees(self, node_id: str, include_external: bool = False) -> list[Edge]:
        return [e for e in self.out.get(node_id, [])
                if e.kind == "CALLS" and (include_external or not e.external)]

    def edges_of(self, node_id: str, kinds: Optional[Iterable[str]] = None) -> list[Edge]:
        kinds = set(kinds) if kinds else None
        found = list(self.out.get(node_id, [])) + list(self.inc.get(node_id, []))
        return [e for e in found if kinds is None or e.kind in kinds]

    # -- traversals ---------------------------------------------------------

    def blast_radius(self, node_id: str, max_depth: int = 3,
                     kinds: Iterable[str] = CALLER_KINDS) -> list[Hit]:
        """Everything that transitively reaches *node_id* — what breaks if it changes."""
        return self._bfs(node_id, self.inc, max_depth, kinds, upstream=True)

    def tests_reaching(self, node_id: str, max_depth: int = 6, limit: int = 15) -> list[Hit]:
        """The tests most about *node_id*, one per test class, best first.

        A walk upward from the function: at each step its weight is split evenly among
        the caller's callers, and tests collect what reaches them. A test that gets
        here through a narrow path ranks above one that gets here through a hub every
        test passes. On 204 Django tasks (map + observed calls), a test of the fix's
        test class is among the first 5 shown 138 times (nearest-first: 109)."""
        tests = {}
        mass: dict[str, float] = defaultdict(float)
        frontier = {node_id: 1.0}
        paths = {node_id: [node_id]}
        links = {node_id: "code"}
        for _ in range(max_depth):
            nxt: dict[str, float] = defaultdict(float)
            for current, weight in frontier.items():
                edges = [e for e in self.inc.get(current, [])
                         if e.kind in CALLER_KINDS and not e.external and e.src != current
                         and (current == node_id or e.detail != IN_TEXT)]
                for edge in edges:
                    share = weight / len(edges)
                    if edge.src not in paths:
                        paths[edge.src] = [edge.src] + paths[current]
                        links[edge.src] = _weaker(links[current], edge.origin)
                    caller = self.node(edge.src)
                    if caller is not None and caller.is_test:
                        mass[edge.src] += share
                        tests[edge.src] = caller
                    else:
                        nxt[edge.src] += share
            frontier = nxt
        # A test class is ranked by what all its tests collect: a class with many tests
        # that each reach the function a little (OrderingTests for find_ordering_name) is
        # about it. Behind a hub the walk leaves many classes near-equal, so a class whose
        # module or name shares a word with the function's name, class or file comes first.
        # On 204 Django tasks, fix-class test first: 85 -> 104; top 15: 142 -> 153.
        own = self._name_words(node_id)
        by_class: dict[str, list[str]] = defaultdict(list)
        for test_id in mass:
            by_class[test_id.rsplit(".", 1)[0]].append(test_id)
        score = {owner: sum(mass[t] for t in members) * (1 + NAME_BOOST * len(own & self._test_words(members[0])))
                 for owner, members in by_class.items()}
        hits = []
        for owner in sorted(score, key=lambda o: (-score[o], o))[:limit]:
            test_id = max(by_class[owner], key=lambda t: (mass[t], t))
            hits.append(Hit(id=test_id, distance=len(paths[test_id]) - 1, path=paths[test_id],
                            node=tests[test_id], link=links[test_id]))
        return hits

    def _name_words(self, node_id: str) -> set[str]:
        node = self.node(node_id)
        if node is None:
            return set()
        path = node.file_path.split("/", 1)[-1]          # not the top package: every file has it
        return (_words(node.qualname or node_id) | _words(path)) - self._common_test_words()

    def _test_words(self, test_id: str) -> set[str]:
        owner = test_id.rsplit(".", 1)[0]                 # module and class, not the test's own name
        return _words(owner) - self._common_test_words()

    def _common_test_words(self) -> set[str]:
        """Words in more than 5% of test classes ("test", "tests", "case", the package's name)."""
        if self._common is None:
            owners = {row[0].rsplit(".", 1)[0] for row in self.store.conn.execute(
                "SELECT id FROM nodes WHERE is_test = 1 AND kind = 'function'")}
            counts: dict[str, int] = defaultdict(int)
            for owner in owners:
                for word in _words(owner):
                    counts[word] += 1
            self._common = {w for w, c in counts.items() if c > 0.05 * max(len(owners), 1)}
        return self._common

    def impact_radius(self, node_id: str, max_depth: int = 3,
                      kinds: Iterable[str] = DEFAULT_TRAVERSAL_KINDS) -> list[Hit]:
        """Everything *node_id* transitively reaches — what it depends on."""
        return self._bfs(node_id, self.out, max_depth, kinds, upstream=False)

    def _bfs(self, start: str, adjacency: dict[str, list[Edge]], max_depth: int,
             kinds: Iterable[str], upstream: bool) -> list[Hit]:
        kinds = set(kinds)
        seen = {start}
        queue: deque[tuple[str, int, list[str], str]] = deque([(start, 0, [start], "code")])
        hits: list[Hit] = []

        while queue:
            current, depth, path, link = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in adjacency.get(current, []):
                if edge.kind not in kinds or edge.external or (depth and edge.detail == IN_TEXT):
                    continue
                nxt = edge.src if upstream else edge.dst
                if nxt in seen:
                    continue
                seen.add(nxt)
                next_path = [nxt] + path if upstream else path + [nxt]
                next_link = _weaker(link, edge.origin)
                hits.append(Hit(id=nxt, distance=depth + 1, path=next_path, via=edge.kind,
                                link=next_link))
                queue.append((nxt, depth + 1, next_path, next_link))

        hits.sort(key=lambda h: (h.distance, h.id))
        return self.hydrate(hits)

    def neighbors(self, node_id: str, direction: str = "both",
                  kinds: Optional[Iterable[str]] = None, max_depth: int = 1) -> list[Hit]:
        """Unified traversal in either or both directions."""
        kinds = tuple(kinds) if kinds else DEFAULT_TRAVERSAL_KINDS
        hits: dict[str, Hit] = {}
        if direction in ("in", "both"):
            for hit in self._bfs(node_id, self.inc, max_depth, kinds, upstream=True):
                hits[hit.id] = hit
        if direction in ("out", "both"):
            for hit in self._bfs(node_id, self.out, max_depth, kinds, upstream=False):
                hits.setdefault(hit.id, hit)
        return sorted(hits.values(), key=lambda h: (h.distance, h.id))

    def shortest_path(self, src: str, dst: str, max_depth: int = 8,
                      kinds: Optional[Iterable[str]] = None) -> Optional[list[Edge]]:
        """Shortest edge path from *src* to *dst*, ignoring edge direction for
        data-flow kinds so "how does this value get there?" stays answerable."""
        kinds = set(kinds) if kinds else {"CALLS", *DATAFLOW_EDGE_KINDS}
        if src == dst:
            return []
        seen = {src}
        queue: deque[tuple[str, list[Edge]]] = deque([(src, [])])
        while queue:
            current, trail = queue.popleft()
            if len(trail) >= max_depth:
                continue
            for edge in self.out.get(current, []):
                if edge.kind not in kinds or edge.external:
                    continue
                if edge.dst == dst:
                    return trail + [edge]
                if edge.dst in seen:
                    continue
                seen.add(edge.dst)
                queue.append((edge.dst, trail + [edge]))
        return None

    # -- aggregate views ----------------------------------------------------

    def data_flow(self, node_id: str) -> dict[str, list[dict]]:
        """The value story for one node: what flows in, out, and who consumes it."""
        result: dict[str, list[dict]] = {
            "reads": [], "mutates": [], "accepts": [], "returns": [], "raises": [],
            "consumed_by": [],
        }
        for edge in self.out.get(node_id, []):
            bucket = {
                "READS": "reads", "MUTATES": "mutates", "ACCEPTS": "accepts",
                "RETURNS": "returns", "RAISES": "raises",
            }.get(edge.kind)
            if bucket is None:
                continue
            entry = {"target": edge.dst, "value": edge.detail}
            if edge.summary:
                entry["summary"] = edge.summary
            result[bucket].append(entry)

        for edge in self.inc.get(node_id, []):
            if edge.kind != "CALLS":
                continue
            node = self.node(edge.src)
            result["consumed_by"].append({
                "caller": edge.src,
                "summary": node.summary if node and node.summary else None,
            })
        return result

    def module_graph(self, min_weight: int = 1) -> dict:
        """Module-level dependency view, aggregated from every cross-module edge."""
        if self._module_graph is not None and min_weight == 1:
            return self._module_graph
        weights: dict[tuple[str, str], int] = defaultdict(int)
        node_module = {row["id"]: row["module"] for row in self.store.conn.execute(
            "SELECT id, module FROM nodes WHERE module IS NOT NULL AND module <> ''")}

        for edges in self.out.values():               # already in memory
            for edge in edges:
                if edge.external or edge.kind not in ("CALLS", "IMPORTS", "READS", "MUTATES", "INHERITS"):
                    continue
                src_mod = node_module.get(edge.src, edge.src if edge.kind == "IMPORTS" else None)
                dst_mod = node_module.get(edge.dst, edge.dst if edge.kind == "IMPORTS" else None)
                if not src_mod or not dst_mod or src_mod == dst_mod:
                    continue
                weights[(src_mod, dst_mod)] += edge.count

        result = {
            "modules": sorted(
                [{"source": s, "target": t, "weight": w}
                 for (s, t), w in weights.items() if w >= min_weight],
                key=lambda item: -item["weight"],
            )
        }
        if min_weight == 1:
            self._module_graph = result               # the graph is rebuilt after each index run
        return result

    def central_nodes(self, limit: int = 50, kind: str = "function") -> list[Node]:
        """Highest fan-in nodes — the ones worth summarizing and showing first."""
        rows = self.store.conn.execute(
            "SELECT * FROM nodes WHERE kind = ? ORDER BY fan_in DESC, fan_out DESC LIMIT ?",
            (kind, limit),
        ).fetchall()
        from ..store import _row_to_node
        return [_row_to_node(r) for r in rows]

    def stats(self) -> dict:
        return {"edges_loaded": self.edge_count, "nodes_cached": len(self._node_cache)}


__all__ = ["CodeGraph", "Hit", "DEFAULT_TRAVERSAL_KINDS"]
