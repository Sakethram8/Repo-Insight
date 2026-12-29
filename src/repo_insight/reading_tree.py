# reading_tree.py
"""The reading tree: the call graph turned into a tree that starts at the entry
points, so a codebase has a first page.

A call graph has loops and shared helpers, so it is not a tree. The dominator tree
makes it one:

    B sits under A when every path from an entry point to B passes through A.

A virtual root links to every entry point (boundaries.py). Then feature code nests
under its feature, and code reached from several entry points with no function in
common rises to the root: the *shared* shelf. Code no entry point reaches hangs from
an *unreached* bucket, under the functions that start it ("probable" entry points,
with the reason they look unreached).

Children are put in reading order: the order of a depth-first walk that takes each
function's calls in the order they appear in its source (logic flow numbers them).
So an entry point reads as a story: `requests.get → api.request → Session.request
→ prepare_request → send`.

Every node also gets one concrete route: the shortest path from an entry point.
The dominator chain says what every path must go through; the route says how one
actually gets there. Together they are "you are here".

Edges followed: resolved CALLS and REFERS (a function used as a value: a view, a
callback), plus three the parser cannot see:

    class → its __init__ / __new__ / __post_init__      calling a class runs them
    class → its __call__                                calling an instance runs it
    entry-point class → its public methods              the framework calls them,
                                                        inherited ones included
    base method → each override in a subclass           a call may land in any
    class → its other dunder methods                    run implicitly (str(), ==, with)
    class on a framework base → its uncalled public      the framework calls them by name
        methods                                         (validate_x, render): a guess
    class → its properties                              read, not called (obj.total)
    untyped call `x.name()` → the methods called `name`  only when there are ≤ 3, and not a
                                                        name built-in types define: a guess

Rebuilt in full after every index run (Cooper–Harvey–Kennedy, near-linear), so it
can never drift from the graph. Tests are not part of the tree.
"""
from __future__ import annotations

import json
import logging
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

from .store import GraphStore

logger = logging.getLogger(__name__)

TREE_VERSION = "11"

ROOT = "<root>"            # links to every entry point; never shown
SHARED = "<shared>"        # code several entry points reach with nothing in common
UNREACHED = "<unreached>"  # code no entry point reaches
PSEUDO = (ROOT, SHARED, UNREACHED)

# The order entry points are listed in: how a program is usually started first.
ENTRY_ORDER = ("console", "script", "cli", "route", "handler", "api", "probable")
_CONSTRUCTORS = ("__new__", "__init__", "__post_init__", "constructor")
# Bases a class extends for typing or plumbing, not to be called back by a framework.
_PLAIN_BASES = frozenset({
    "object", "ABC", "Generic", "Protocol", "NamedTuple", "TypedDict", "Enum", "IntEnum",
    "StrEnum", "IntFlag", "Flag", "dict", "list", "set", "str", "int", "float", "tuple",
    "Exception", "BaseException", "Error", "Warning",
})
# An untyped call `x.name()` is linked to the methods called `name` when there are
# at most this many; more and the guess says nothing.
_NAME_MATCH_LIMIT = 3
# Implied links that are guesses, not facts: shown with a `?`, never walked through.
GUESSED_LINKS = frozenset({"by name", "framework"})
# Names the built-in types and files define: `items.append(x)`, `data.get(k)` are
# almost always calls on a list, dict, str or file. Matched by name they landed on
# whatever project method shared the name (Django's version check "called" a GIS
# list class's append).
_BUILTIN_METHODS = frozenset(
    name for kind in (list, dict, set, frozenset, str, bytes, bytearray, tuple, int, float)
    for name in dir(kind) if not name.startswith("_")
) | {"read", "write", "close", "flush", "readline", "readlines", "seek", "tell", "writelines",
     # a logger's: `logger.info(...)` matched Sentry's ArtifactBundleArchive.info
     "debug", "info", "warning", "warn", "error", "exception", "critical", "log"}
_STDLIB = frozenset(getattr(sys, "stdlib_module_names", ()))


@dataclass
class TreeReport:
    nodes: int = 0
    entries: int = 0
    reached: int = 0
    shared: int = 0
    unreached: int = 0
    probable_entries: int = 0
    implied_edges: dict[str, int] = field(default_factory=dict)


def _linked_by_name(conn) -> set[tuple[str, str]]:
    """The calls linked to a method because no other class has one of that name: the call
    site is still as written (`store.save_session`), unresolved. A guess to the reader."""
    return {(row["src"], row["dst"]) for row in conn.execute(
        "SELECT e.src, e.dst, s.dst AS written FROM edges e JOIN flow_sites s ON s.src = e.src "
        "WHERE e.kind = 'CALLS' AND e.external = 0 AND e.resolved = 0 AND s.kind = 'CALLS' AND s.resolved = 0")
        if row["written"].rpartition(".")[2] == row["dst"].rpartition(".")[2]}


def build_reading_tree(store: GraphStore, commit: bool = True) -> TreeReport:
    """Replace the stored reading tree."""
    report = TreeReport()
    conn = store.conn

    # -- the code: first-party functions and classes, tests left out ---------
    rows = conn.execute(
        "SELECT id, kind, name, parent, module, file_path, start_line, decorators FROM nodes "
        "WHERE kind IN ('function', 'class') AND is_test = 0").fetchall()
    ids = [row["id"] for row in rows]
    index = {node_id: i for i, node_id in enumerate(ids)}
    info = {row["id"]: row for row in rows}
    n = len(ids)
    report.nodes = n

    # successors with their order: (sort key, target index)
    succ: list[list[tuple[float, int]]] = [[] for _ in range(n)]
    pred: list[list[int]] = [[] for _ in range(n)]
    seen_pairs: set[tuple[int, int]] = set()
    how: dict[tuple[int, int], str] = {}     # links the code implies rather than states

    def link(a: int, b: int, order: float, implied_as: Optional[str] = None) -> bool:
        if a == b or (a, b) in seen_pairs:
            return False
        seen_pairs.add((a, b))
        succ[a].append((order, b))
        pred[b].append(a)
        if implied_as:
            how[(a, b)] = implied_as
        return True

    implied: dict[str, int] = defaultdict(int)
    guesses = _linked_by_name(conn)
    for row in conn.execute(
            "SELECT src, dst, kind, first_seq, line FROM edges "
            "WHERE kind IN ('CALLS', 'REFERS') AND external = 0"):
        a, b = index.get(row["src"]), index.get(row["dst"])
        if a is None or b is None:
            continue
        # Calls in source order first; a callback named but not called after them.
        order = row["first_seq"] if row["first_seq"] is not None else 10_000 + (row["line"] or 0)
        if row["kind"] == "CALLS" and (row["src"], row["dst"]) in guesses:
            if link(a, b, 50_000 + order, "by name"):
                implied["by name"] += 1
            continue
        link(a, b, order if row["kind"] == "CALLS" else 20_000 + (row["line"] or 0))

    methods: dict[str, dict[str, str]] = defaultdict(dict)       # class → {name: method id}
    for node_id, row in info.items():
        if row["kind"] == "function" and row["parent"] in info and info[row["parent"]]["kind"] == "class":
            methods[row["parent"]][row["name"]] = node_id
    for cls, members in methods.items():
        for order, name in enumerate(_CONSTRUCTORS):
            if name in members and link(index[cls], index[members[name]], -10 + order, "constructor"):
                implied["constructor"] += 1
        # An instance that is called runs __call__ (WSGI handlers, middleware).
        if "__call__" in members and link(index[cls], index[members["__call__"]], -5, "instance call"):
            implied["instance call"] += 1
    bases_of: dict[str, list[str]] = defaultdict(list)
    for row in conn.execute("SELECT src, dst FROM edges WHERE kind = 'INHERITS' AND external = 0"):
        sub, base = row["src"], row["dst"]
        bases_of[sub].append(base)
        for name, base_method in methods.get(base, {}).items():
            override = methods.get(sub, {}).get(name)
            if override and (not name.startswith("__") or name in _CONSTRUCTORS):
                if link(index[base_method], index[override], 30_000, "override"):
                    implied["override"] += 1

    # Properties are read, not called (`obj.total`): they run whenever the class is in use.
    for cls, members in methods.items():
        for name, method in members.items():
            decorators = [d.split("(")[0] for d in json.loads(info[method]["decorators"] or "[]")]
            if any(d.rsplit(".", 1)[-1] in ("property", "cached_property") or d.endswith((".setter", ".getter"))
                   for d in decorators) and link(index[cls], index[method], 55_000, "property"):
                implied["property"] += 1

    # Dunder methods run implicitly (`str(x)`, `a == b`, `with x:`), whenever the
    # class is in use.
    for cls, members in methods.items():
        for name, method in members.items():
            if (name.startswith("__") and name.endswith("__") and name not in _CONSTRUCTORS
                    and name != "__call__" and link(index[cls], index[method], 60_000, "dunder")):
                implied["dunder"] += 1

    # A class built on a framework's base (a DRF serializer, a Django field, a
    # React component, an Arroyo strategy) has methods the framework calls by name:
    # `validate_<field>`, `to_representation`, `render`. Nothing in the code calls
    # them, so link each uncalled public one to its class.
    framework_base: dict[str, bool] = {}
    for row in conn.execute("SELECT src, dst FROM edges WHERE kind = 'INHERITS' AND external = 1"):
        base = row["dst"].split("[", 1)[0].rsplit(".", 1)[-1]
        if base not in _PLAIN_BASES and not base.endswith(("Error", "Exception", "Mixin")) \
                and row["src"] in info:
            framework_base[row["src"]] = True

    def on_framework(cls: str, depth: int = 0) -> bool:
        if cls not in framework_base:
            framework_base[cls] = False          # cycle guard while it is worked out
            framework_base[cls] = depth < 12 and any(
                on_framework(base, depth + 1) for base in bases_of.get(cls, ()))
        return framework_base[cls]

    for cls, members in methods.items():
        if not on_framework(cls):
            continue
        for name, method in members.items():
            b = index[method]
            if not pred[b] and not name.startswith("_") and link(index[cls], b, 65_000, "framework"):
                implied["framework"] += 1

    # A call the resolver could not type (`interface.save_session(...)`) most likely
    # lands on a method of that name, when the codebase has only a few. Calls on a
    # third-party module (`json.dumps`) are left alone.
    by_name: dict[str, list[int]] = defaultdict(list)
    for members in methods.values():
        for name, method in members.items():
            if not (name.startswith("__") and name.endswith("__")):
                by_name[name].append(index[method])
    external_roots: dict[str, set[str]] = defaultdict(set)
    for row in conn.execute("SELECT src, dst FROM edges WHERE kind = 'IMPORTS' AND external = 1"):
        external_roots[row["src"]].add(row["dst"].split(".")[0])
    for row in conn.execute("SELECT src, dst, first_seq, line FROM edges "
                            "WHERE kind = 'CALLS' AND external = 1"):
        a = index.get(row["src"])
        target = row["dst"].split("(", 1)[0]
        if a is None or "." not in target:
            continue
        head, name = target.split(".", 1)[0], target.rsplit(".", 1)[-1]
        if head in external_roots.get(info[row["src"]]["module"], ()) or head in _STDLIB:
            continue
        if name in _BUILTIN_METHODS:
            continue
        candidates = by_name.get(name, ())
        if 0 < len(candidates) <= _NAME_MATCH_LIMIT:
            order = 50_000 + (row["first_seq"] if row["first_seq"] is not None else row["line"] or 0)
            for b in candidates:
                if link(a, b, order, "by name"):
                    implied["by name"] += 1

    # -- entry points --------------------------------------------------------
    entries: dict[int, str] = {}
    for row in conn.execute("SELECT node_id, kind FROM boundaries WHERE direction = 'entry' "
                            "AND kind != 'test'"):
        node_id, kind = row["node_id"], row["kind"]
        if node_id not in index:
            # A module entry (`__main__.py`, a main guard with no function to name):
            # enter through what its top-level code calls.
            for call in conn.execute("SELECT dst FROM edges WHERE src = ? AND kind IN "
                                     "('CALLS', 'REFERS') AND external = 0", (node_id,)):
                if call["dst"] in index:
                    entries.setdefault(index[call["dst"]], kind)
            continue
        i = index[node_id]
        if ENTRY_ORDER.index(kind) < ENTRY_ORDER.index(entries.get(i, "probable")):
            entries[i] = kind
        if info[node_id]["kind"] == "class":
            # The framework calls its public methods, inherited ones included
            # (a Django endpoint's dispatch lives on the project's base Endpoint).
            own = methods.get(node_id, {})
            lineage, queue = [node_id], list(bases_of.get(node_id, ()))
            while queue:
                base = queue.pop(0)
                if base not in lineage and base in methods:
                    lineage.append(base)
                    queue.extend(bases_of.get(base, ()))
            for cls in lineage:
                for name, method in methods.get(cls, {}).items():
                    if name.startswith("_") or (cls != node_id and name in own):
                        continue
                    if link(i, index[method], 40_000, "entry class method"):
                        implied["entry class method"] += 1
    report.implied_edges = dict(implied)

    for i in range(n):
        succ[i].sort()

    # Entry points that reach more come first within their kind.
    def reach_from(starts: list[int], blocked: Optional[bytearray] = None) -> bytearray:
        mark = bytearray(n) if blocked is None else blocked
        stack = [s for s in starts if not mark[s]]
        for s in stack:
            mark[s] = 1
        while stack:
            v = stack.pop()
            for _, w in succ[v]:
                if not mark[w]:
                    mark[w] = 1
                    stack.append(w)
        return mark

    reached = reach_from(list(entries))
    report.reached = sum(reached)

    # -- probable entry points: the tops of what no entry point reaches -------
    test_callers: set[str] = {row["dst"] for row in conn.execute(
        "SELECT DISTINCT e.dst FROM edges e JOIN nodes n ON n.id = e.src "
        "WHERE n.is_test = 1 AND e.kind IN ('CALLS', 'REFERS') AND e.external = 0")}
    probable: dict[int, str] = {}
    remaining = [i for i in range(n) if not reached[i]]
    # In-degree counted from unreached code only: a caller that is itself reached
    # would have reached it.
    indegree = [0] * n
    for i in remaining:
        for _, w in succ[i]:
            if not reached[w]:
                indegree[w] += 1
    for i in sorted(remaining, key=lambda i: (indegree[i], -len(succ[i]), ids[i])):
        if reached[i]:
            continue
        node_id = ids[i]
        probable[i] = ("only tests call it" if node_id in test_callers
                       else "nothing in the code calls it" if indegree[i] == 0
                       else "only called from a cycle of unreached code")
        reach_from([i], reached)
    report.probable_entries = len(probable)

    # -- dominators from a virtual root ---------------------------------------
    # Index n is the root, n+1 the unreached bucket (the root's only way into
    # unreached code), so nothing reached from a real entry point is dominated by it.
    root, bucket = n, n + 1
    succ.extend([[], []])
    pred.extend([[], []])
    succ[root] = [(ENTRY_ORDER.index(kind), i) for i, kind in entries.items()]
    succ[root].append((len(ENTRY_ORDER), bucket))
    succ[bucket] = [(0, i) for i in probable]
    for _, i in succ[root]:
        pred[i].append(root)
    for _, i in succ[bucket]:
        pred[i].append(bucket)
    succ[root].sort()

    # Reverse postorder by iterative DFS that takes calls in source order; the
    # preorder of the same walk is the reading order.
    total = n + 2
    post: list[int] = []
    preorder = [0] * total
    visited = bytearray(total)
    counter = 0
    stack: list[tuple[int, int]] = [(root, 0)]
    visited[root] = 1
    while stack:
        v, k = stack[-1]
        if k == 0:
            preorder[v] = counter
            counter += 1
        if k < len(succ[v]):
            stack[-1] = (v, k + 1)
            w = succ[v][k][1]
            if not visited[w]:
                visited[w] = 1
                stack.append((w, 0))
        else:
            stack.pop()
            post.append(v)
    rpo = post[::-1]
    rpo_num = [-1] * total
    for number, v in enumerate(rpo):
        rpo_num[v] = number

    idom = [-1] * total
    idom[root] = root

    def intersect(a: int, b: int) -> int:
        while a != b:
            while rpo_num[a] > rpo_num[b]:
                a = idom[a]
            while rpo_num[b] > rpo_num[a]:
                b = idom[b]
        return a

    changed = True
    passes = 0
    while changed:
        changed = False
        passes += 1
        for v in rpo[1:]:
            new = -1
            for p in pred[v]:
                if idom[p] != -1 and rpo_num[p] != -1:
                    new = p if new == -1 else intersect(p, new)
            if new != -1 and idom[v] != new:
                idom[v] = new
                changed = True

    # -- one concrete route: shortest path from an entry point ---------------
    # Real entry points first, to the end; only then routes for what is left from
    # the probable ones. Run together, a 2-step route from unreached code beat the
    # 9-step route Django's runserver really takes to get_response.
    via = [-1] * total
    hops = [-1] * total
    origin = [-1] * total          # the entry point (or probable one) a route starts at
    for start, source in (([i for _, i in succ[root] if i != bucket], root),
                          ([i for _, i in succ[bucket]], bucket)):
        queue = deque()
        for i in start:
            if hops[i] == -1:
                hops[i], via[i], origin[i] = 0, source, i
                queue.append(i)
        while queue:
            v = queue.popleft()
            for _, w in succ[v]:
                if hops[w] == -1:
                    hops[w], via[w], origin[w] = hops[v] + 1, v, origin[v]
                    queue.append(w)

    # -- write ---------------------------------------------------------------
    def name(i: int) -> str:
        if i == root:
            return ROOT
        if i == bucket:
            return UNREACHED
        return ids[i]

    subtree = [1] * total
    for v in post:                            # children before parents
        if v != root and idom[v] >= 0:
            subtree[idom[v]] += subtree[v]

    rows_out = []
    for i in range(n):
        if idom[i] < 0:
            continue                          # unreachable even from the bucket: cannot happen
        parent = idom[i]
        if i in entries:
            role, reason = entries[i], None
            parent_name = ROOT
        elif i in probable:
            role, reason = "probable", probable[i]
            parent_name = UNREACHED if parent == bucket else name(parent)
        else:
            role, reason = None, None
            parent_name = SHARED if parent == root else name(parent)
        rows_out.append((ids[i], parent_name, preorder[i], hops[i], name(via[i]) if via[i] >= 0 else None,
                         how.get((via[i], i)), ids[origin[i]] if origin[i] >= 0 else None,
                         subtree[i], role, reason))
        if parent_name == SHARED:
            report.shared += 1
    report.entries = len(entries)
    report.unreached = n - report.reached

    conn.execute("DELETE FROM tree_links")
    conn.executemany("INSERT INTO tree_links (src, dst, how, ord) VALUES (?, ?, ?, ?)",
                     [(ids[a], ids[b], kind, next(o for o, w in succ[a] if w == b))
                      for (a, b), kind in how.items()])
    conn.execute("DELETE FROM reading_tree")
    conn.executemany(
        "INSERT INTO reading_tree (node_id, parent, read_order, hops, via, via_link, origin, subtree, "
        "role, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_out)
    store.set_meta("tree_version", TREE_VERSION)
    if commit:
        store.commit()
    logger.info("reading tree: %d entries, %d shared, %d unreached, %d dominator passes",
                report.entries, report.shared, report.unreached, passes)
    return report


# ---------------------------------------------------------------------------
# Reading the tree
# ---------------------------------------------------------------------------

@dataclass
class Place:
    """Where a function sits: its route from an entry point, and what every path
    to it must go through."""
    node_id: str
    route: list[str]              # entry point … node, by the shortest path
    links: list[Optional[str]]    # how each step after the first is linked: None for a
                                  # call in the code, else implied ("by name" is a guess)
    dominators: list[str]         # outermost first; ends with the node's tree parent
    parent: Optional[str]
    role: Optional[str]           # entry kind, "probable", or None
    reason: Optional[str]
    subtree: int
    reached: bool                 # False: no entry point reaches it


def place(store: GraphStore, node_id: str) -> Optional[Place]:
    conn = store.conn
    row = conn.execute("SELECT * FROM reading_tree WHERE node_id = ?", (node_id,)).fetchone()
    if row is None:
        return None
    route = [node_id]
    links = []
    current = row
    while current is not None and current["via"] not in (None, ROOT, UNREACHED) and len(route) < 200:
        links.append(current["via_link"])
        route.append(current["via"])
        current = conn.execute("SELECT via, via_link FROM reading_tree WHERE node_id = ?",
                               (current["via"],)).fetchone()
    reached = current is not None and current["via"] == ROOT
    chain = []
    parent = row["parent"]
    while parent and len(chain) < 200:
        chain.append(parent)
        if parent in PSEUDO:
            break
        up = conn.execute("SELECT parent FROM reading_tree WHERE node_id = ?", (parent,)).fetchone()
        parent = up["parent"] if up else None
    return Place(node_id=node_id, route=route[::-1], links=links[::-1], dominators=chain[::-1],
                 parent=row["parent"],
                 role=row["role"], reason=row["reason"], subtree=row["subtree"], reached=reached)


def children(store: GraphStore, parent: str, limit: int = 50) -> list[dict]:
    """A node's children in the reading tree, in reading order."""
    return [dict(row) for row in store.conn.execute(
        "SELECT node_id, read_order, subtree, role, reason FROM reading_tree WHERE parent = ? "
        "ORDER BY read_order LIMIT ?", (parent, limit))]


@dataclass
class Step:
    depth: int
    node_id: str
    seen: bool = False            # already told above; not expanded again
    conditional: bool = False     # the call is guarded, looped or in a handler
    how: Optional[str] = None     # None: a call in the code; else an implied link
                                  # ("by name" is a guess, "override" a possible landing)
    hidden: int = 0               # calls left out because they are outside `within`


def walk(store: GraphStore, start: str, max_nodes: int = 40, max_depth: int = 4,
         within: Optional[set[str]] = None) -> list[Step]:
    """What happens from *start*, as a story: its calls in the order they appear in
    the source, depth first. A function already told is marked, not repeated.

    With *within*, steps outside that set are left out and counted on the step that
    makes them (`hidden`): the browser map tells stories over the nodes it shows.

    This follows the calls themselves, not the dominator tree: a heavily shared
    function (Django's management commands all run through BaseCommand) has no
    subtree of its own, yet a reader asking what `runserver` does wants its calls."""
    conn = store.conn
    out: list[Step] = []
    told: set[str] = set()
    stack: list[tuple[int, str, bool, Optional[str]]] = [(0, start, False, None)]
    while stack and len(out) < max_nodes:
        depth, node, conditional, how = stack.pop()
        if node in told:
            out.append(Step(depth, node, seen=True, conditional=conditional, how=how))
            continue
        told.add(node)
        step = Step(depth, node, conditional=conditional, how=how)
        out.append(step)
        # A guess (a name match) is shown, not followed: a wrong one would fill the
        # story with code that never runs here.
        if depth >= max_depth or how in GUESSED_LINKS:
            continue
        # Calls in source order; functions passed as values (callbacks) after them —
        # a class named in a type annotation is not a step. Then implied links.
        steps = [(row["ord"], row["dst"], bool(row["conditional"]), None) for row in conn.execute(
            "SELECT e.dst, e.conditional, COALESCE(e.first_seq, 10000 + e.line) AS ord "
            "FROM edges e JOIN nodes n ON n.id = e.dst "
            "WHERE e.src = ? AND e.external = 0 AND n.is_test = 0 "
            "AND (e.kind = 'CALLS' OR (e.kind = 'REFERS' AND n.kind = 'function')) "
            "AND NOT EXISTS (SELECT 1 FROM tree_links t WHERE t.src = e.src AND t.dst = e.dst "
            "AND t.how = 'by name')", (node,))]
        stated = {dst for _, dst, _, _ in steps}
        # A class's public methods are its story only when the walk starts at the
        # class; constructing one on the way does not run them all.
        skipped = ("dunder", "property") if node == start else ("dunder", "property", "entry class method")
        steps += [(row["ord"], row["dst"], False, row["how"]) for row in conn.execute(
            f"SELECT dst, how, ord FROM tree_links WHERE src = ? "
            f"AND how NOT IN ({', '.join('?' * len(skipped))})", (node, *skipped))
            if row["dst"] not in stated]
        if within is not None:
            kept = [item for item in steps if item[1] in within]
            step.hidden = len(steps) - len(kept)
            steps = kept
        steps.sort(key=lambda item: item[0])
        stack.extend((depth + 1, dst, cond, link) for _, dst, cond, link in reversed(steps))
    return out
