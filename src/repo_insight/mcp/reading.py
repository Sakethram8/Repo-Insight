# mcp/reading.py
"""The reading tree for agents: where to start, where you are, what happens next.

    start_here   the table of contents: entry points by kind, ranked by how much
                 code each leads to; the shared shelf; what nothing reaches
    locate       an issue's text → the likeliest places to start, each with its route
    walk         what happens from a function, as an indented story ending at exits
    you_are_here one line for any function: its route from an entry point
                 (search_code and get_node carry it on every result)

Answers are compact text where an agent reads them as text: a route is one line, a
story is indented lines, so they cost few tokens.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Optional

from ..reading_tree import ENTRY_ORDER, GUESSED_LINKS, ROOT, SHARED, UNREACHED, place, walk as tree_walk

if TYPE_CHECKING:
    from .service import RepoInsightService

ROUTE_STEPS = 7                       # longer routes keep their two ends
EFFECT_EXITS = ("network", "database", "filesystem", "process")


def _node(service: "RepoInsightService", node_id: str):
    """One node, without loading the whole graph: these tools look up a few dozen,
    and building the in-memory graph first cost Sentry's first start_here 6.4 s
    (861k edges). Uses the graph when another tool has already built it."""
    if getattr(service, "_graph", None) is not None:
        return service._graph.node(node_id)
    cache = service.__dict__.setdefault("_reading_nodes", {})
    if node_id not in cache:
        if len(cache) > 4096:
            cache.clear()
        cache[node_id] = service.store.get_node(node_id)
    return cache[node_id]


def _resolve(service: "RepoInsightService", name: str):
    """A name to a node id: an exact id or a single name match from the store; only an
    ambiguous name goes to the full resolver (which loads the whole graph)."""
    if service.store.get_node(name) is not None:
        return name, None
    matches = [node for node in service.store.find_nodes_by_name(name.rsplit(".", 1)[-1], limit=20)
               if node.id == name or node.id.endswith("." + name)]
    if len(matches) == 1:
        return matches[0].id, None
    return service._resolve(name)


def _has_tree(service: "RepoInsightService") -> bool:
    return service.store.conn.execute("SELECT 1 FROM reading_tree LIMIT 1").fetchone() is not None


def _no_tree() -> dict:
    return {"error": "the map has no reading tree yet", "hint": "call reindex"}


def short(service: "RepoInsightService", node_id: str) -> str:
    """`runserver.Command.handle`: the module's last name and the qualified name."""
    node = _node(service, node_id)
    if node is None or not node.module or not node.qualname:
        return node_id
    return f"{node.module.rsplit('.', 1)[-1]}.{node.qualname}"


def _entry_evidence(service: "RepoInsightService", node_id: str) -> Optional[tuple[str, str]]:
    row = service.store.conn.execute(
        "SELECT kind, evidence FROM boundaries WHERE node_id = ? AND direction = 'entry' "
        "AND kind != 'test'", (node_id,)).fetchall()
    if not row:
        return None
    best = min(row, key=lambda r: ENTRY_ORDER.index(r["kind"]) if r["kind"] in ENTRY_ORDER else 99)
    return best["kind"], best["evidence"]


def you_are_here(service: "RepoInsightService", node_id: str) -> Optional[str]:
    """One line: `[cli] runserver.Command.handle → Command.run → … → get_response`.
    A step marked `?` is a guess (an untyped call matched by name)."""
    where = place(service.store, node_id)
    if where is None:
        return None
    steps = [short(service, where.route[0])]
    for node, link in zip(where.route[1:], where.links):
        steps.append(short(service, node).split(".", 1)[-1] + ("?" if link in GUESSED_LINKS else ""))
    if len(steps) > ROUTE_STEPS:
        steps = steps[:2] + ["…"] + steps[-(ROUTE_STEPS - 3):]
    if where.reached:
        evidence = _entry_evidence(service, where.route[0])
        tag = evidence[0] if evidence else "entry"
    else:
        row = service.store.conn.execute("SELECT reason FROM reading_tree WHERE node_id = ?",
                                         (where.route[0],)).fetchone()
        tag = f"unreached: {row['reason']}" if row and row["reason"] else "unreached"
    return f"[{tag}] " + " → ".join(steps)


def exits_of(service: "RepoInsightService", node_id: str, kinds=None, limit: int = 8) -> list[str]:
    rows = service.store.conn.execute(
        "SELECT kind, target FROM boundaries WHERE node_id = ? AND direction = 'exit' "
        "ORDER BY line", (node_id,)).fetchall()
    return [f"{row['kind']}: {row['target']}" for row in rows
            if kinds is None or row["kind"] in kinds][:limit]


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def start_here(service: "RepoInsightService", per_kind: int = 6) -> dict:
    if not _has_tree(service):
        return _no_tree()
    conn = service.store.conn
    reach = {row["origin"]: row["n"] for row in conn.execute(
        "SELECT origin, count(*) AS n FROM reading_tree WHERE origin IS NOT NULL GROUP BY origin")}
    by_kind: dict[str, list[str]] = {}
    for row in conn.execute("SELECT node_id, role FROM reading_tree WHERE parent = ?", (ROOT,)):
        by_kind.setdefault(row["role"], []).append(row["node_id"])

    entry_points: dict[str, Any] = {}
    for kind in ENTRY_ORDER:
        members = sorted(by_kind.get(kind, ()), key=lambda n: (-reach.get(n, 0), n))
        if not members:
            continue
        shown = []
        for node_id in members[:per_kind]:
            node = _node(service, node_id)
            evidence = _entry_evidence(service, node_id)
            item = {"fqn": node_id, "leads_to": reach.get(node_id, 1),
                    "why": evidence[1] if evidence else None,
                    "file": f"{node.file_path}:{node.start_line}" if node else None}
            if node is not None and node.summary:
                item["summary"] = node.summary
            shown.append(item)
        entry_points[kind] = {"count": len(members), "top": shown}

    shared = [{"fqn": row["node_id"], "holds": row["subtree"],
               "summary": (_node(service, row["node_id"]).summary
                           if _node(service, row["node_id"]) else None)}
              for row in conn.execute("SELECT node_id, subtree FROM reading_tree WHERE parent = ? "
                                      "ORDER BY subtree DESC LIMIT 5", (SHARED,))]
    total = conn.execute("SELECT count(*) FROM reading_tree").fetchone()[0]
    unreached = conn.execute("SELECT COALESCE(sum(subtree), 0) FROM reading_tree WHERE parent = ?",
                             (UNREACHED,)).fetchone()[0]
    largest = [{"fqn": row["node_id"], "holds": row["subtree"], "why": row["reason"]}
               for row in conn.execute("SELECT node_id, subtree, reason FROM reading_tree "
                                       "WHERE parent = ? ORDER BY subtree DESC LIMIT 3", (UNREACHED,))]
    exits = {row["kind"]: row["n"] for row in conn.execute(
        "SELECT kind, count(*) AS n FROM boundaries WHERE direction = 'exit' GROUP BY kind")}
    return {
        "entry_points": entry_points,
        "shared": shared,
        "unreached": {"functions": unreached, "of": total, "largest": largest},
        "exits": exits,
        "next": "walk an entry point to read what it does; locate an issue to find where to start",
    }


# Words in an issue that look like code: `builtin_str`, `Session.request`,
# `getHeader`. Plain English ("method", "request") is left to search.
_CODE_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_PATH = re.compile(r"[\w./-]+\.(?:py|js|jsx|ts|tsx|mjs)\b")
RRF_K = 60
_TEMPLATE_COMMENT = re.compile(r"<!--.*?(?:-->|$)", re.S)


def _issue_text(issue: str) -> tuple[str, str]:
    """(the issue without template comments, its title). A pull-request template's
    `<!-- Describe your change… Agents: … -->` is the same in every issue and only
    matches code about templates and agents."""
    text = _TEMPLATE_COMMENT.sub(" ", issue)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    title = lines[0] if len(lines) > 1 else ""
    return text, title


def _code_words(issue: str) -> list[str]:
    words = []
    for word in _CODE_WORD.findall(issue):
        last = word.rsplit(".", 1)[-1]
        looks_like_code = ("_" in last or "." in word
                           or any(c.isupper() for c in last[1:]))
        if looks_like_code and len(last) >= 3 and word not in words:
            words.append(word)
    return words[:12]


def _by_meaning(service: "RepoInsightService", issue: str, k: int) -> list[str]:
    """Functions and classes nearest the issue by embedding alone."""
    kinds = {row["id"] for row in service.store.conn.execute(
        "SELECT id FROM nodes WHERE kind IN ('function', 'class') AND is_test = 0")}
    return [n for n in service.searcher._vector_search(issue, k * 3, include_tests=False) if n in kinds][:k]


def _alternate(first: list[str], second: list[str]) -> list[str]:
    """first[0], second[0], first[1], second[1], ... without repeats."""
    out: dict[str, None] = {}
    for i in range(max(len(first), len(second))):
        for ranking in (first, second):
            if i < len(ranking):
                out.setdefault(ranking[i])
    return list(out)


# Where each of locate's rankings comes from. The first three find code by its
# words; the rest by the code's own structure: its name, a call it makes, its file.
TEXT_SOURCES = ("search", "title", "meaning")
STRUCTURE_SOURCES = ("named", "calls_named", "file")


def rank_issue(service: "RepoInsightService", issue: str, limit: int = 3
               ) -> tuple[list[str], dict[str, set[str]], list[str]]:
    """locate's ranking: (node ids best first, which rankings found each, code words)."""
    conn = service.store.conn
    rankings: list[tuple[str, list[str]]] = []

    issue, title = _issue_text(issue)
    hits = [hit.node.id for hit in service.searcher.search(issue, k=limit * 8, include_tests=False)
            if hit.node.kind in ("function", "class")]
    rankings.append(("search", hits))
    # The title says what the issue is about in a few words; the body adds detail
    # and noise. Searched on its own, it is one more vote.
    if len(title.split()) >= 2:
        rankings.append(("title", [hit.node.id for hit in
                                   service.searcher.search(title, k=limit * 8, include_tests=False)
                                   if hit.node.kind in ("function", "class")]))

    words = _code_words(issue)
    named, callers = [], []
    for word in words:
        last = word.rsplit(".", 1)[-1]
        named += [row["id"] for row in conn.execute(
            "SELECT id FROM nodes WHERE name = ? AND kind IN ('function', 'class') AND is_test = 0 "
            "ORDER BY fan_in DESC LIMIT 5", (last,))]
        callers += [row["src"] for row in conn.execute(
            "SELECT e.src FROM edges e JOIN nodes n ON n.id = e.src "
            "WHERE e.kind = 'CALLS' AND n.is_test = 0 AND n.kind IN ('function', 'class') "
            "AND (e.dst = ? OR e.dst LIKE ?) ORDER BY e.count DESC LIMIT 8",
            (word, f"%.{last}"))]
    rankings += [("named", named), ("calls_named", callers)]

    files = [path.lstrip("./") for path in _PATH.findall(issue)]
    if files:
        candidates = set().union(*(r for _, r in rankings))
        in_files = [node_id for node_id in candidates
                    if (node := _node(service, node_id)) is not None
                    and any(node.file_path.endswith(path) or path.endswith(node.file_path)
                            for path in files)]
        rankings.append(("file", sorted(in_files, key=lambda n: min(
            (r.index(n) for _, r in rankings if n in r), default=99))))

    score: dict[str, float] = {}
    sources: dict[str, set[str]] = {}
    for name, ranking in rankings:
        for position, node_id in enumerate(dict.fromkeys(ranking)):
            score[node_id] = score.get(node_id, 0.0) + 1.0 / (RRF_K + position)
            sources.setdefault(node_id, set()).add(name)
    meaning = _by_meaning(service, issue, limit * 8)
    for node_id in meaning:
        sources.setdefault(node_id, set()).add("meaning")
    return _alternate(sorted(score, key=lambda n: -score[n]), meaning), sources, words


def locate(service: "RepoInsightService", issue: str, limit: int = 3) -> dict:
    """The likeliest places to start on *issue*, each with its route.

    Four rankings, fused (reciprocal rank fusion): search over names, docstrings and
    summaries; functions named like a code word in the issue; functions that *call*
    one (an issue quoting `builtin_str(method)` points at its caller); functions in
    a file the issue names.

    On 80 SWE-bench Verified tasks, each mapped at its base commit, the top three
    held a file the real fix changed 49 times (search_code alone: 38) and a changed
    function 22 times (13). Moving code no entry point reaches to the back made it
    worse (39 and 17): bugs live in that code too.

    The fused list then alternates with the nearest functions by embedding alone.
    Fused, a function only the embedding finds has one vote against several keyword
    lists and sinks; on 219 Django tasks, alternating kept the top result as good and
    brought two hard fixes the keyword lists missed (13033, 12858) into the top ten."""
    if not _has_tree(service):
        return _no_tree()
    limit = max(1, min(limit, 10))
    ordered, _, words = rank_issue(service, issue, limit)

    places = []
    for node_id in ordered[:limit]:
        node = _node(service, node_id)
        item = {"fqn": node_id, "file": f"{node.file_path}:{node.start_line}-{node.end_line}",
                "you_are_here": you_are_here(service, node_id)}
        if node.summary:
            item["summary"] = node.summary
        places.append(item)
    result: dict[str, Any] = {"start_at": places}
    if words:
        result["code_words"] = words
    if ordered[limit:]:
        result["also"] = ordered[limit:limit + 5]
    if not places:
        result["hint"] = "nothing matched; try the words the code would use, or start_here"
    return result


def walk(service: "RepoInsightService", fqn: str, depth: int = 4, limit: int = 40) -> dict:
    """What happens from *fqn*, as an indented story."""
    if not _has_tree(service):
        return _no_tree()
    node_id, error = _resolve(service, fqn)
    if error:
        return error
    depth = max(1, min(depth, 8))
    limit = max(5, min(limit, 120))
    steps = tree_walk(service.store, node_id, max_nodes=limit, max_depth=depth)
    lines = []
    for step in steps:
        tags = []
        if step.conditional:
            tags.append("if")
        if step.how in GUESSED_LINKS:
            tags.append("guess")
        elif step.how in ("override", "instance call"):
            tags.append(step.how)
        if step.seen:
            tags.append("seen above")
        indent = "  " * step.depth
        lines.append(f"{indent}{short(service, step.node_id)}" + (f" [{', '.join(tags)}]" if tags else ""))
        if not step.seen:
            lines += [f"{indent}  ⇥ {exit_}" for exit_ in exits_of(service, step.node_id, EFFECT_EXITS, 3)]
    return {
        "start": node_id,
        "you_are_here": you_are_here(service, node_id),
        "story": "\n".join(lines),
        "truncated": len(steps) >= limit,
        "legend": "calls in source order; [if] may not run; [guess] matched by name; "
                  "⇥ leaves the code (network, database, files, processes)",
    }
