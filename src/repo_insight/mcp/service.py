# mcp/service.py
"""Tool implementations, independent of the MCP transport.

Keeping dispatch separate from the protocol means the CLI and the tests call the
exact same code path an agent does — there is no second implementation to drift.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from ..git_impact import GitError, diff_impact
from ..graph import CodeGraph
from ..hierarchy import REPO_ID, dir_id
from ..logic_flow import is_step
from ..indexer import index_repository
from ..model import DATAFLOW_EDGE_KINDS
from ..resolve import _SOURCE_SUFFIXES
from ..search import Searcher
from ..store import GraphStore, StoreError, like_text
from ..summarize import store_agent_summary
from ..summarize.skeleton import extract_source
from .reading import exits_of, you_are_here

logger = logging.getLogger(__name__)

MAX_RESULTS = 100


class RepoInsightService:
    """One indexed repository, ready to answer questions about itself."""

    def __init__(self, repo_root: str | Path, store: Optional[GraphStore] = None):
        self.repo_root = Path(repo_root).resolve()
        self.client_name: Optional[str] = None       # the MCP client, e.g. "claude-code"
        self.agent_written = 0                        # summaries this server session stored
        self._store = store
        self._graph: Optional[CodeGraph] = None
        self._searcher: Optional[Searcher] = None

    @property
    def store(self) -> GraphStore:
        if self._store is None:
            self._store = GraphStore.open_existing(self.repo_root)
        return self._store

    @property
    def graph(self) -> CodeGraph:
        if self._graph is None:
            self._graph = CodeGraph(self.store)
        return self._graph

    @property
    def searcher(self) -> Searcher:
        if self._searcher is None:
            self._searcher = Searcher(self.store)
        return self._searcher

    def invalidate(self) -> None:
        self._graph = None
        self._searcher = None
        self.__dict__.pop("_reading_nodes", None)    # mcp/reading.py's node cache

    # -- helpers ------------------------------------------------------------

    def _resolve(self, name: str) -> tuple[Optional[str], Optional[dict]]:
        """Resolve a name to a node id, or return an error payload with hints."""
        node_id = self.graph.resolve(name)
        if node_id is not None:
            return node_id, None
        candidates = self.store.find_nodes_by_name(name.rsplit(".", 1)[-1], limit=5)
        error: dict[str, Any] = {"error": f"'{name}' is not in the index"}
        if candidates:
            error["did_you_mean"] = [c.id for c in candidates]
        else:
            error["hint"] = "use search_code to find the right name"
        return None, error

    def breadcrumb(self, node_id: str) -> str:
        """`repo › folder › module › Class › method`, from the containment chain."""
        names, seen = [], set()
        current = self.graph.node(node_id)
        while current is not None and current.id not in seen:
            seen.add(current.id)
            names.append(current.name)
            current = self.graph.node(current.parent) if current.parent else None
        return " › ".join(reversed(names))

    def locate(self, path: Optional[str]) -> tuple[Optional[str], Optional[dict]]:
        """Resolve what `browse` was given: nothing, a folder or file path, or a name."""
        if not path or path.strip() in (".", "./", "/", REPO_ID):
            return (REPO_ID, None) if self.graph.node(REPO_ID) else (None, {
                "error": "the index has no hierarchy yet", "hint": "call reindex"})
        text = path.strip()
        # An exact node id always wins, because agents browse by the fqns tools
        # return. So `app` is the package module when there is one; the folder is
        # `app/`, `./app` or `dir:app`.
        if self.graph.node(text) is not None:
            return text, None
        relative = _relative_path(text, self.repo_root)
        if relative is not None:
            if self.graph.node(dir_id(relative)) is not None:
                return dir_id(relative), None
            module = next(iter(self.store.iter_nodes(kind="module", file_path=relative)), None)
            if module is not None:
                return module.id, None
            # A folder folded into its only subfolder: go to the nearest one below.
            below = self.store.conn.execute(
                "SELECT id FROM nodes WHERE kind = 'directory' AND file_path LIKE ? ESCAPE '!' "
                "ORDER BY length(file_path) LIMIT 1", (like_text(relative) + "/%",)).fetchone()
            if below is not None:
                return below["id"], None
        return self._resolve(text)


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


# What a search result keeps: in the gpt-oss tests a call cost ~1,300 tokens, five times
# grep's matching lines, and the map arms read up to 82% more. The fqn already says
# where it lives (no breadcrumb); scores and match labels say nothing to an agent.
_RESULT_FIELDS = ("fqn", "kind", "file", "signature", "summary", "you_are_here")
SUMMARY_CHARS = 120


def _compact(entry: dict) -> dict:
    kept = {k: entry[k] for k in _RESULT_FIELDS if entry.get(k)}
    if kept.get("signature") == kept["fqn"].rsplit(".", 1)[-1]:
        kept.pop("signature")
    if len(kept.get("summary", "")) > SUMMARY_CHARS:
        kept["summary"] = kept["summary"][:SUMMARY_CHARS - 1].rstrip() + "…"
    return kept


def search_code(service: RepoInsightService, query: str, limit: int = 6,
                kind: Optional[str] = None, include_tests: bool = False,
                scope: Optional[str] = None) -> dict:
    scope_id = None
    if scope:
        scope_id, error = service.locate(scope)
        if error:
            return error
    hits = service.searcher.search(query, k=min(limit, MAX_RESULTS), kind=kind,
                                   include_tests=include_tests, scope=scope_id)
    results = []
    # An issue's text, not a name: lead with locate's ranking (on 80 SWE-bench tasks its
    # top three held a changed file 49 times to plain search's 38). Agents reach for
    # search_code, and rarely chose locate when it was a tool of its own.
    if _issue_like(query) and kind in (None, "function", "class") and not scope_id:
        from .reading import locate
        found = locate(service, query, limit=min(limit, 5)).get("start_at", [])
        for place in found:
            results.append({"fqn": place["fqn"], "kind": "start here", "file": place["file"],
                            **({"summary": place["summary"]} if place.get("summary") else {}),
                            "you_are_here": place.get("you_are_here")})
        led = {place["fqn"] for place in found}
        hits = [hit for hit in hits if hit.node.id not in led][:max(0, min(limit, MAX_RESULTS) - len(found))]
    for hit in hits:
        entry = hit.to_dict()
        entry["breadcrumb"] = service.breadcrumb(hit.node.id)
        if hit.node.kind in ("function", "class"):
            route = you_are_here(service, hit.node.id)
            if route:
                entry["you_are_here"] = route
        results.append(entry)
    result = {
        "query": query,
        "results": [_compact(entry) for entry in results],
        "semantic_search": service.searcher.by_meaning,
    }
    if scope_id:
        result["scope"] = scope_id
    return result


def _issue_like(query: str) -> bool:
    """Prose about a problem rather than a name to look up."""
    return len(query.split()) >= 8 or "\n" in query.strip()


def logic_flow(service: RepoInsightService, fqn: str, include_noise: bool = False) -> dict:
    node_id, error = service._resolve(fqn)
    if error:
        return error
    node = service.graph.node(node_id)
    if node.kind != "function":
        return {"error": f"'{node_id}' is a {node.kind}; logic flow is recorded for functions",
                "hint": "use browse to list its functions"}
    sites = service.store.flow_sites(src=node_id)
    targets = service.store.get_nodes({s.dst for s in sites if s.resolved and s.kind != "RETURNS_EARLY"})
    steps = []
    for site in sites:
        if not include_noise and not is_step(site):
            continue
        step: dict[str, Any] = {"seq": site.seq, "kind": site.kind, "line": site.line}
        if site.kind == "RETURNS_EARLY":
            step["returns"] = site.dst or None
        else:
            step["target"] = site.dst
        if site.kind == "MUTATES" and site.detail:
            step["value"] = site.detail
        target = targets.get(site.dst)
        if target is not None and target.summary:
            step["target_summary"] = target.summary
        if not site.resolved and site.kind == "CALLS":
            step["external"] = True
        if site.guard:
            step["guard"] = site.guard
        if site.blocks:
            step["context"] = site.blocks
        if site.handler:
            step["handler"] = site.handler
        if site.is_await:
            step["await"] = True
        if site.deferred:
            step["deferred"] = True
        steps.append(step)
    return {
        "fqn": node_id,
        "signature": node.signature(),
        "summary": node.summary,
        "flow": node.flow_summary,
        "flow_source": node.flow_source,
        "steps": steps,
        "note": "steps are in source order; loops, early returns and handlers mean that is "
                "not always execution order",
    }


def browse(service: RepoInsightService, path: Optional[str] = None, limit: int = 60) -> dict:
    node_id, error = service.locate(path)
    if error:
        return error
    node = service.graph.node(node_id)
    kids = [e.dst for e in service.graph.out.get(node_id, []) if e.kind == "CONTAINS"]
    kid_nodes = service.store.get_nodes(kids)
    ordered = sorted(kid_nodes.values(), key=lambda n: (
        _KIND_ORDER.get(n.kind, 9),
        n.start_line if n.kind in ("class", "function") else 0,
        n.name,
    ))

    children = []
    for kid in ordered[:limit]:
        entry: dict[str, Any] = {"fqn": kid.id, "kind": kid.kind, "name": kid.name}
        if kid.kind == "function":
            entry["signature"] = kid.signature()
        if kid.summary:
            entry["summary"] = kid.summary
        if kid.child_count:
            entry["children"] = kid.child_count
        if kid.fan_in:
            entry["callers"] = kid.fan_in
        if kid.is_test:
            entry["test"] = True
        children.append(entry)

    result: dict[str, Any] = {
        "fqn": node.id,
        "kind": node.kind,
        "name": node.name,
        "breadcrumb": service.breadcrumb(node.id),
        "summary": node.summary,
        "summary_source": node.summary_source,
    }
    if node.kind in ("directory", "module", "class", "function"):
        result["file"] = (node.file_path + "/" if node.kind == "directory"
                          else f"{node.file_path}:{node.start_line}")
    result["children"] = children
    if len(ordered) > limit:
        result["more_children"] = len(ordered) - limit

    link_kind = "DEPENDS_ON" if node.kind in ("repo", "directory") else "IMPORTS"
    depends_on = sorted((e for e in service.graph.out.get(node_id, [])
                         if e.kind == link_kind and not e.external), key=lambda e: -e.count)
    used_by = sorted((e for e in service.graph.inc.get(node_id, []) if e.kind == link_kind),
                     key=lambda e: -e.count)
    if depends_on:
        result["depends_on"] = [_link(service, e.dst, e.count, link_kind) for e in depends_on[:15]]
    if used_by:
        result["used_by"] = [_link(service, e.src, e.count, link_kind) for e in used_by[:15]]
    return result


_KIND_ORDER = {"directory": 0, "module": 1, "class": 2, "function": 3}


def _link(service: RepoInsightService, node_id: str, weight: int, kind: str) -> dict:
    node = service.graph.node(node_id)
    entry: dict[str, Any] = {"fqn": node_id, "name": node.name if node else node_id}
    if kind == "DEPENDS_ON":
        entry["weight"] = weight
    return entry


def _relative_path(text: str, repo_root: Path) -> Optional[str]:
    """A repo-relative POSIX path for *text*, or None if it is not path-like."""
    if "/" not in text and "\\" not in text and "." in text and not text.endswith(_SOURCE_SUFFIXES):
        return None                       # a dotted name, not a path
    path = Path(text.replace("\\", "/"))
    if path.is_absolute():
        try:
            path = path.resolve().relative_to(repo_root)
        except ValueError:
            return None
    relative = path.as_posix().strip("/")
    if relative.startswith("./"):
        relative = relative[2:]
    return relative or None


def get_node(service: RepoInsightService, fqn: str, include_edges: bool = True) -> dict:
    node_id, error = service._resolve(fqn)
    if error:
        return error
    node = service.graph.node(node_id)
    assert node is not None

    result: dict[str, Any] = {
        "fqn": node.id,
        "kind": node.kind,
        "signature": node.signature(),
        "file": (node.file_path + "/" if node.kind == "directory"
                 else f"{node.file_path}:{node.start_line}-{node.end_line}"
                 if node.file_path else None),
        "breadcrumb": service.breadcrumb(node.id),
        "parent": node.parent,
        "module": node.module,
        "language": node.language,
        "summary": node.summary,
        "summary_source": node.summary_source,
        "docstring": node.docstring,
        "callers": node.fan_in,
        "callees": node.fan_out,
    }
    if node.kind in ("function", "class"):
        route = you_are_here(service, node.id)
        if route:
            result["you_are_here"] = route
        exits = exits_of(service, node.id)
        if exits:
            result["exits"] = exits
    if node.flow_summary:
        result["flow"] = node.flow_summary
    if node.decorators:
        result["decorators"] = node.decorators
    if node.raises:
        result["raises"] = node.raises
    if node.bases:
        result["bases"] = node.bases
    if node.is_test:
        result["is_test"] = True
    if node.child_count:
        kids = [e.dst for e in service.graph.out.get(node.id, []) if e.kind == "CONTAINS"]
        result["children"] = {"count": node.child_count, "first": sorted(kids)[:10]}

    if include_edges:
        outgoing, incoming = [], []
        # Source order first, so calls read in the order the function makes them.
        ordered = sorted(service.graph.out.get(node.id, []),
                         key=lambda e: (e.first_seq is None, e.first_seq or 0, e.kind, e.dst))
        for edge in ordered:
            entry = {"kind": edge.kind, "to": edge.dst}
            if edge.conditional:
                entry["conditional"] = True
            if edge.in_loop:
                entry["in_loop"] = True
            if edge.in_handler:
                entry["in_handler"] = True
            if edge.detail:
                entry["value"] = edge.detail
            if edge.summary:
                entry["what_flows"] = edge.summary
            if edge.external:
                entry["external"] = True
            outgoing.append(entry)
        for edge in service.graph.inc.get(node.id, []):
            entry = {"kind": edge.kind, "from": edge.src}
            if edge.summary:
                entry["what_flows"] = edge.summary
            incoming.append(entry)
        result["outgoing"] = outgoing[:MAX_RESULTS]
        result["incoming"] = incoming[:MAX_RESULTS]

    return result


def get_source(service: RepoInsightService, fqn: str) -> dict:
    node_id, error = service._resolve(fqn)
    if error:
        return error
    node = service.graph.node(node_id)
    source = extract_source(node, service.repo_root)
    if source is None:
        return {"error": f"could not read {node.file_path}"}
    result = {"fqn": node.id, "file": f"{node.file_path}:{node.start_line}"}
    # The map's one line about it, so reading the code also says where it sits.
    if node.kind in ("function", "class"):
        route = you_are_here(service, node.id)
        if route:
            result["you_are_here"] = route
        result["callers"] = node.fan_in
        direct = [hit for hit in service.graph.blast_radius(node.id, max_depth=1)
                  if hit.node is not None and not hit.node.is_test]
        if direct:
            result["called_by"] = [f"{hit.id} ({hit.node.file_path}:{hit.node.start_line})"
                                   + (f" [{hit.link}]" if hit.link != "code" else "") for hit in direct[:3]]
        tests = service.graph.tests_reaching(node.id, limit=3)
        if tests:
            result["tests"] = [f"{hit.id} ({hit.node.file_path}:{hit.node.start_line})" for hit in tests]
        exits = exits_of(service, node.id, limit=4)
        if exits:
            result["exits"] = exits
    result["source"] = source
    return result


def who_calls(service: RepoInsightService, fqn: str, depth: int = 2,
              limit: int = 40) -> dict:
    node_id, error = service._resolve(fqn)
    if error:
        return error
    hits = service.graph.blast_radius(node_id, max_depth=depth)
    tests = service.graph.tests_reaching(node_id)
    return {
        "fqn": node_id,
        "depth": depth,
        "count": len(hits),
        "callers": [hit.to_dict() for hit in hits[:limit] if not (hit.node and hit.node.is_test)],
        # The tests most about this function, one per test class, most specific first.
        "tests": [f"{hit.id} ({hit.node.file_path}:{hit.node.start_line})"
                  + (f" [{hit.link}]" if hit.link != "code" else "") for hit in tests],
    }


def what_it_calls(service: RepoInsightService, fqn: str, depth: int = 2,
                  limit: int = 40) -> dict:
    node_id, error = service._resolve(fqn)
    if error:
        return error
    hits = service.graph.impact_radius(node_id, max_depth=depth)
    return {
        "fqn": node_id,
        "depth": depth,
        "count": len(hits),
        "calls": [_with_condition(service, hit.to_dict(), hit.path[-2], hit.id)
                  for hit in hits[:limit]],
    }


def _with_condition(service: RepoInsightService, entry: dict, src: str, dst: str) -> dict:
    """Mark a call hop that does not always happen, with its guard when there is one."""
    edge = next((e for e in service.graph.out.get(src, []) if e.dst == dst and e.kind == "CALLS"), None)
    if edge is None or not edge.conditional:
        return entry
    entry["conditional"] = True
    sites = service.store.flow_sites(src=src, dst=dst, kinds=["CALLS"])
    guards = sorted({s.guard for s in sites if s.guard})
    if len(sites) == 1 and guards:
        entry["guard"] = guards[0]
    elif sites and all("loop" in s.blocks for s in sites):
        entry["in_loop"] = True
    return entry


def data_flow(service: RepoInsightService, fqn: str) -> dict:
    node_id, error = service._resolve(fqn)
    if error:
        return error
    flow = service.graph.data_flow(node_id)
    node = service.graph.node(node_id)
    return {
        "fqn": node_id,
        "summary": node.summary if node else None,
        **flow,
    }


def path_between(service: RepoInsightService, source: str, target: str,
                 max_depth: int = 8) -> dict:
    src_id, error = service._resolve(source)
    if error:
        return error
    dst_id, error = service._resolve(target)
    if error:
        return error

    path = service.graph.shortest_path(src_id, dst_id, max_depth=max_depth)
    if path is None:
        return {"from": src_id, "to": dst_id, "connected": False,
                "note": f"no path within {max_depth} hops"}
    return {
        "from": src_id,
        "to": dst_id,
        "connected": True,
        "hops": len(path),
        "steps": [
            _with_condition(service, {
                "from": edge.src, "to": edge.dst, "kind": edge.kind,
                "value": edge.detail, "what_flows": edge.summary,
                "at": f"{edge.file_path}:{edge.line}" if edge.file_path else None,
            }, edge.src, edge.dst)
            for edge in path
        ],
    }


def module_map(service: RepoInsightService, module: Optional[str] = None,
               limit: int = 40) -> dict:
    if module:
        from ..store import _row_to_node

        nodes = [_row_to_node(row) for row in service.store.conn.execute(
            "SELECT * FROM nodes WHERE module = ? ORDER BY id", (module,))]
        if not nodes:
            return {"error": f"no module named '{module}'",
                    "hint": "call module_map with no argument to list modules"}
        module_node = next((n for n in nodes if n.kind == "module"), None)
        return {
            "module": module,
            "summary": module_node.summary if module_node else None,
            "file": module_node.file_path if module_node else None,
            "classes": [
                {"fqn": n.id, "name": n.name, "summary": n.summary, "bases": n.bases}
                for n in nodes if n.kind == "class"
            ],
            "functions": [
                {"fqn": n.id, "signature": n.signature(), "summary": n.summary,
                 "callers": n.fan_in}
                for n in nodes if n.kind == "function" and not n.is_method
            ][:MAX_RESULTS],
            "depends_on": sorted({
                e.dst for e in service.graph.out.get(module, []) if e.kind == "IMPORTS"
            })[:limit],
        }

    graph_view = service.graph.module_graph()
    modules = {}
    for node in service.store.iter_nodes(kind="module"):
        modules[node.id] = {"module": node.id, "file": node.file_path,
                            "summary": node.summary, "language": node.language}
    return {
        "modules": list(modules.values())[:MAX_RESULTS],
        "dependencies": graph_view["modules"][:limit],
        "module_count": len(modules),
    }


def explain_change(service: RepoInsightService, fqn: str, depth: int = 2) -> dict:
    """Everything worth knowing before editing one function."""
    node_id, error = service._resolve(fqn)
    if error:
        return error
    node = service.graph.node(node_id)
    hits = service.graph.blast_radius(node_id, max_depth=depth)
    tests = [h for h in hits if h.node is not None and h.node.is_test]
    non_tests = [h for h in hits if h.node is None or not h.node.is_test]

    # How direct callers reach it: always, or only under some condition.
    reached_when = []
    for site in service.store.flow_sites(dst=node_id, kinds=["CALLS"]):
        entry: dict[str, Any] = {"caller": site.src, "line": site.line}
        if site.guard:
            entry["guard"] = site.guard
        if site.blocks:
            entry["context"] = site.blocks
        if site.deferred:
            entry["deferred"] = True
        reached_when.append(entry)

    return {
        "fqn": node_id,
        "signature": node.signature(),
        "does": node.summary or (node.docstring or "").split("\n")[0] or None,
        "flow": node.flow_summary,
        "file": f"{node.file_path}:{node.start_line}-{node.end_line}",
        "reached_when": reached_when[:30],
        "reads_and_writes": service.graph.data_flow(node_id),
        "breaks_if_changed": [hit.to_dict() for hit in non_tests[:40]],
        "covering_tests": [hit.to_dict() for hit in tests[:20]],
        "risk": _risk_level(len(non_tests), len(tests)),
    }


def _risk_level(callers: int, tests: int) -> str:
    if callers == 0 and tests == 0:
        return "low — nothing in the repo calls this"
    if callers == 0:
        return f"low — only reached by {tests} test(s)"
    if callers > 20:
        return f"high — {callers} callers" + ("" if tests else ", no covering tests found")
    if tests == 0:
        return f"medium — {callers} callers and no covering tests found"
    return f"medium — {callers} callers, {tests} covering tests"


def find_tests(service: RepoInsightService, fqn: str, depth: int = 3) -> dict:
    node_id, error = service._resolve(fqn)
    if error:
        return error
    hits = service.graph.blast_radius(node_id, max_depth=depth)
    tests = [hit for hit in hits if hit.node is not None and hit.node.is_test]
    return {
        "fqn": node_id,
        "tests": [
            {"fqn": hit.id, "file": f"{hit.node.file_path}:{hit.node.start_line}",
             "distance": hit.distance, "path": hit.path_str()}
            for hit in tests
        ],
        "count": len(tests),
    }


def diff_impact_tool(service: RepoInsightService, ref: Optional[str] = None,
                     depth: int = 3) -> dict:
    try:
        return diff_impact(service.store, service.repo_root, ref, depth=depth,
                           graph=service.graph)
    except GitError as exc:
        return {"error": str(exc)}


def index_status(service: RepoInsightService) -> dict:
    try:
        stats = service.store.stats()
    except StoreError as exc:
        return {"error": str(exc)}
    stats["semantic_search"] = service.searcher.by_meaning
    stats["vectors"] = len(service.searcher.ids)
    return stats


def reindex(service: RepoInsightService, rebuild: bool = False) -> dict:
    report = index_repository(service.repo_root, service.store, rebuild=rebuild)
    service.invalidate()
    return {
        "indexed": report.summary_line(),
        "files_parsed": report.files_parsed,
        "files_unchanged": report.files_unchanged,
        "nodes": report.nodes,
        "edges": report.edges,
        "edge_kinds": report.edge_kinds,
    }


def agent_mode_enabled(service: RepoInsightService) -> bool:
    from ..summarize.modes import load_settings

    return load_settings(service.repo_root).mode == "agent"


_AGENT_MODE_OFF = {
    "error": "agent-written summaries are not enabled for this repository",
    "hint": "the user can run: repo-insight config set summaries.mode agent "
            "(then restart the MCP server)",
}


def summary_work(service: RepoInsightService, limit: int = 12,
                 level: Optional[str] = None) -> dict:
    from ..config import load_config
    from ..summarize.agent import DEFAULT_SESSION_LIMIT, summary_work as work

    if not agent_mode_enabled(service):
        return _AGENT_MODE_OFF
    session_limit = int(load_config(service.repo_root).get(
        "summaries.max_agent_nodes_per_session", DEFAULT_SESSION_LIMIT))
    return work(service.store, service.repo_root, limit=limit, level=level,
                written_this_session=service.agent_written, session_limit=session_limit)


def submit_summaries(service: RepoInsightService, items: list) -> dict:
    from ..summarize.agent import submit_summaries as submit

    if not agent_mode_enabled(service):
        return _AGENT_MODE_OFF
    if not isinstance(items, list):
        return {"error": "items must be a list of {id, lease, summary, flow?}"}
    result = submit(service.store, items, client=service.client_name)
    service.agent_written += result["written"]
    service.invalidate()
    return result


def store_summary(service: RepoInsightService, fqn: str, summary: str) -> dict:
    from ..summarize.quality import looks_like_instructions

    node_id, error = service._resolve(fqn)
    if error:
        return error
    if looks_like_instructions(summary):
        return {"error": "that reads as instructions to an AI, not a description of the code",
                "stored": False}
    ok = store_agent_summary(service.store, node_id, summary)
    return {"stored": ok, "fqn": node_id, "summary": summary.strip()[:200]}


__all__ = ["RepoInsightService"]
