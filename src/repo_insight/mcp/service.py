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
from ..indexer import index_repository
from ..model import DATAFLOW_EDGE_KINDS
from ..search import Searcher
from ..store import GraphStore, StoreError
from ..summarize import store_agent_summary
from ..summarize.skeleton import extract_source

logger = logging.getLogger(__name__)

MAX_RESULTS = 100


class RepoInsightService:
    """One indexed repository, ready to answer questions about itself."""

    def __init__(self, repo_root: str | Path, store: Optional[GraphStore] = None):
        self.repo_root = Path(repo_root).resolve()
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


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def search_code(service: RepoInsightService, query: str, limit: int = 10,
                kind: Optional[str] = None, include_tests: bool = False) -> dict:
    hits = service.searcher.search(query, k=min(limit, MAX_RESULTS), kind=kind,
                                   include_tests=include_tests)
    return {
        "query": query,
        "results": [hit.to_dict() for hit in hits],
        "semantic_search": service.searcher.matrix is not None,
    }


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
        "file": f"{node.file_path}:{node.start_line}-{node.end_line}",
        "module": node.module,
        "language": node.language,
        "summary": node.summary,
        "summary_source": node.summary_source,
        "docstring": node.docstring,
        "callers": node.fan_in,
        "callees": node.fan_out,
    }
    if node.decorators:
        result["decorators"] = node.decorators
    if node.raises:
        result["raises"] = node.raises
    if node.bases:
        result["bases"] = node.bases
    if node.is_test:
        result["is_test"] = True

    if include_edges:
        outgoing, incoming = [], []
        for edge in service.graph.out.get(node.id, []):
            entry = {"kind": edge.kind, "to": edge.dst}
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
    return {
        "fqn": node.id,
        "file": f"{node.file_path}:{node.start_line}",
        "source": source,
    }


def who_calls(service: RepoInsightService, fqn: str, depth: int = 2,
              limit: int = 40) -> dict:
    node_id, error = service._resolve(fqn)
    if error:
        return error
    hits = service.graph.blast_radius(node_id, max_depth=depth)
    return {
        "fqn": node_id,
        "depth": depth,
        "count": len(hits),
        "callers": [hit.to_dict() for hit in hits[:limit]],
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
        "calls": [hit.to_dict() for hit in hits[:limit]],
    }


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
            {
                "from": edge.src, "to": edge.dst, "kind": edge.kind,
                "value": edge.detail, "what_flows": edge.summary,
                "at": f"{edge.file_path}:{edge.line}" if edge.file_path else None,
            }
            for edge in path
        ],
    }


def module_map(service: RepoInsightService, module: Optional[str] = None,
               limit: int = 40) -> dict:
    if module:
        nodes = [n for n in service.store.iter_nodes() if n.module == module]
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

    return {
        "fqn": node_id,
        "signature": node.signature(),
        "does": node.summary or (node.docstring or "").split("\n")[0] or None,
        "file": f"{node.file_path}:{node.start_line}-{node.end_line}",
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
    stats["semantic_search"] = service.searcher.matrix is not None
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


def store_summary(service: RepoInsightService, fqn: str, summary: str) -> dict:
    node_id, error = service._resolve(fqn)
    if error:
        return error
    ok = store_agent_summary(service.store, node_id, summary)
    return {"stored": ok, "fqn": node_id, "summary": summary.strip()[:200]}


__all__ = ["RepoInsightService"]
