# indexer.py
"""The indexing pipeline: source files → a stored, queryable code graph.

    discover → parse → resolve → build nodes & edges → store

Re-indexing is incremental: a file whose content hash is unchanged is never
re-parsed, and summaries survive as long as the node's body hash holds, so the
expensive parts (LLM summaries, embeddings) are paid once per version of a
function rather than once per index run.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

from .dataflow import build_dataflow_edges, resolve_call_via_param_type, resolve_type_name
from .hierarchy import REPO_ID, build_hierarchy
from .logic_flow import aggregate_onto_edges, make_site, number_sites, outline
from .model import Edge, Node, ParsedFile
from .parse import iter_source_files, language_of, parse_file
from .resolve import (
    SymbolTable,
    _file_path_to_module_fqn,
    build_module_fqn_map,
    build_reexport_map,
    build_symbol_table,
    canonicalize_fqn,
    enrich_star_imports,
    find_package_dirs,
    remap_python_imports,
    resolve_base_class,
    resolve_callee,
    resolve_js_imports,
)
from .store import GraphStore
from .summarize.skeleton import build_fingerprint

logger = logging.getLogger(__name__)

# Files that re-export their package's contents; always parsed so that
# canonical FQNs stay correct even on incremental runs.
_BARREL_NAMES = frozenset({
    "__init__.py", "index.js", "index.ts", "index.jsx", "index.tsx", "index.mjs",
})


@dataclass
class IndexReport:
    repo_root: str
    files_seen: int = 0
    files_parsed: int = 0
    files_unchanged: int = 0
    files_removed: int = 0
    nodes: int = 0
    edges: int = 0
    edge_kinds: dict[str, int] = field(default_factory=dict)
    parse_errors: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)      # oversized or minified, with why
    summaries_kept: int = 0
    elapsed_seconds: float = 0.0

    def summary_line(self) -> str:
        return (
            f"{self.nodes} nodes, {self.edges} edges from {self.files_parsed} files "
            f"({self.files_unchanged} unchanged, {self.files_removed} removed) "
            f"in {self.elapsed_seconds:.1f}s"
        )


def content_hash(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:16]


def index_repository(
    repo_root: str | Path,
    store: Optional[GraphStore] = None,
    *,
    rebuild: bool = False,
    extensions: Optional[set[str]] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> IndexReport:
    """Index (or re-index) *repo_root* into *store*."""
    started = time.perf_counter()
    repo_root = Path(repo_root).resolve()
    owns_store = store is None
    store = store or GraphStore.open(repo_root)
    report = IndexReport(repo_root=str(repo_root))

    def say(message: str) -> None:
        if progress:
            progress(message)

    if rebuild:
        store.wipe()

    # -- 1. discover, and diff against what is already indexed ---------------
    source_files = list(iter_source_files(repo_root, extensions, skipped=report.skipped))
    report.files_seen = len(source_files)

    current: dict[str, tuple[Path, str]] = {}
    for path in source_files:
        rel = str(path.relative_to(repo_root)).replace("\\", "/")
        try:
            current[rel] = (path, content_hash(path.read_bytes()))
        except OSError as exc:
            report.parse_errors.append(f"{rel}: {exc}")

    previous = store.file_hashes()
    changed = {rel for rel, (_, digest) in current.items() if previous.get(rel) != digest}
    removed = set(previous) - set(current)
    report.files_unchanged = len(current) - len(changed)
    report.files_removed = len(removed)

    if not changed and not removed:
        if store.get_node(REPO_ID) is None and previous:
            build_hierarchy(store, repo_root)
        say("index is up to date")
        report.elapsed_seconds = time.perf_counter() - started
        if owns_store:
            store.close()
        return report

    # -- 2. parse ------------------------------------------------------------
    # Barrel files are parsed even when unchanged: the re-export map they define
    # decides the canonical FQN of names defined elsewhere.
    to_parse = set(changed)
    for rel in current:
        if Path(rel).name in _BARREL_NAMES:
            to_parse.add(rel)

    say(f"parsing {len(to_parse)} files")
    parsed: list[ParsedFile] = []
    for rel in sorted(to_parse):
        path, _ = current[rel]
        try:
            pf = parse_file(path, repo_root)
        except (ValueError, OSError) as exc:
            report.parse_errors.append(f"{rel}: {exc}")
            continue
        if pf.parse_error:
            report.parse_errors.append(f"{rel}: {pf.parse_error}")
        _drop_unresolvable_reads(pf)
        parsed.append(pf)

    # -- 3. resolve ----------------------------------------------------------
    # Module FQNs are pure path arithmetic, so the whole repo is mapped even
    # though only a subset was parsed.
    package_dirs = find_package_dirs(current)
    module_fqn_map = {rel: _file_path_to_module_fqn(rel, package_dirs) for rel in current}
    module_fqn_map.update(build_module_fqn_map(parsed, package_dirs))
    known_modules = set(module_fqn_map.values())

    resolve_js_imports(parsed, module_fqn_map)
    remap_python_imports(parsed, module_fqn_map)
    reexport_map = build_reexport_map(parsed, module_fqn_map)

    symbol_tables: dict[str, SymbolTable] = {
        pf.file_path: build_symbol_table(pf, module_fqn_map[pf.file_path], module_fqn_map)
        for pf in parsed
    }
    enrich_star_imports(parsed, symbol_tables, module_fqn_map)

    # -- 4. build nodes ------------------------------------------------------
    say("building nodes")
    nodes: dict[str, Node] = {}
    per_file_scope: dict[str, dict[str, str]] = {}   # file → {qualname: node id}

    for pf in parsed:
        module_fqn = module_fqn_map[pf.file_path]
        source_lines = _read_lines(repo_root / pf.file_path)
        scope: dict[str, str] = {}

        module_node = Node(
            id=module_fqn,
            kind="module",
            name=module_fqn.rsplit(".", 1)[-1] or module_fqn,
            file_path=pf.file_path,
            language=pf.language,
            module=module_fqn,
            qualname=module_fqn,
            start_line=1,
            end_line=len(source_lines),
            docstring=pf.docstring,
            is_test=_is_test_path(pf.file_path),
            body_hash=current.get(pf.file_path, (None, ""))[1],
        )
        nodes[module_fqn] = module_node
        scope["<module>"] = module_fqn

        for cls in pf.classes:
            node_id = canonicalize_fqn(f"{module_fqn}.{cls.qualname}", reexport_map)
            parent = f"{module_fqn}.{cls.qualname.rsplit('.', 1)[0]}" if "." in cls.qualname else module_fqn
            nodes[node_id] = Node(
                id=node_id, kind="class", name=cls.name, qualname=cls.qualname,
                module=module_fqn, parent=canonicalize_fqn(parent, reexport_map),
                file_path=pf.file_path, language=pf.language,
                start_line=cls.start_line, end_line=cls.end_line,
                docstring=cls.docstring, bases=cls.bases,
                is_exported=_is_exported(cls.name, pf),
                is_test=_is_test_path(pf.file_path),
                body_hash=_slice_hash(source_lines, cls.start_line, cls.end_line),
            )
            scope[cls.qualname] = node_id
            scope[f"{cls.qualname}.__classbody__"] = node_id

        for func in pf.functions:
            node_id = canonicalize_fqn(f"{module_fqn}.{func.qualname}", reexport_map)
            if func.qualname != func.name and "." in func.qualname:
                parent_qual = func.qualname.rsplit(".", 1)[0].replace(".<locals>", "")
                parent = canonicalize_fqn(f"{module_fqn}.{parent_qual}", reexport_map)
            else:
                parent = module_fqn
            nodes[node_id] = Node(
                id=node_id, kind="function", name=func.name, qualname=func.qualname,
                module=module_fqn, parent=parent, file_path=pf.file_path,
                language=pf.language, start_line=func.start_line, end_line=func.end_line,
                params=func.params, param_types=func.param_types,
                return_type=func.return_annotation, docstring=func.docstring,
                decorators=func.decorators, raises=func.raises,
                is_method=func.is_method, is_async=func.is_async,
                is_exported=_is_exported(func.name, pf),
                is_test=_is_test_path(pf.file_path) or func.name.startswith("test_"),
                body_hash=_slice_hash(source_lines, func.start_line, func.end_line),
            )
            scope[func.qualname] = node_id

        per_file_scope[pf.file_path] = scope

    # Everything the graph can point at: what we just built, plus what is
    # already stored from files that did not change.
    known_fqns = set(nodes) | {
        row["id"] for row in store.conn.execute("SELECT id FROM nodes")
    }

    # -- 5. build edges ------------------------------------------------------
    say("building edges")
    edges: dict[tuple[str, str, str], Edge] = {}
    sites: list = []                                   # logic flow, see logic_flow.py

    def add_edge(edge: Edge) -> None:
        existing = edges.get(edge.key)
        if existing is None:
            edges[edge.key] = edge
        else:
            existing.count += edge.count
            if edge.detail and edge.detail not in (existing.detail or ""):
                existing.detail = (
                    f"{existing.detail}, {edge.detail}" if existing.detail else edge.detail
                )

    # Containment, in one pass. (This was a scan of every node for every file:
    # quadratic, and the largest single cost of indexing a big repository.)
    for node_id, node in nodes.items():
        if node.parent and node.kind != "module":
            add_edge(Edge(src=node.parent, dst=node_id, kind="CONTAINS",
                          file_path=node.file_path, line=node.start_line))

    for pf in parsed:
        module_fqn = module_fqn_map[pf.file_path]
        table = symbol_tables[pf.file_path]
        scope = per_file_scope[pf.file_path]
        functions_by_qualname = {func.qualname: func for func in pf.functions}

        for imp in pf.imports:
            if imp.module == module_fqn:
                continue
            external = imp.module not in known_modules
            add_edge(Edge(src=module_fqn, dst=imp.module, kind="IMPORTS",
                          file_path=pf.file_path, line=0, external=external,
                          resolved=not external, detail=imp.imported_name))

        for cls in pf.classes:
            src_id = scope.get(cls.qualname)
            if src_id is None:
                continue
            for base in cls.bases:
                target = resolve_base_class(base, table)
                if not target:
                    continue
                target = canonicalize_fqn(target, reexport_map)
                external = target not in known_fqns
                add_edge(Edge(src=src_id, dst=target, kind="INHERITS",
                              file_path=pf.file_path, line=cls.start_line,
                              external=external, resolved=not external))

        for call in pf.calls:
            src_id = scope.get(call.caller_qualname)
            if src_id is None:
                continue
            target = resolve_callee(call.callee_expr, call.caller_qualname, table, known_fqns)
            if target is None:
                # `store.upsert(...)` where store is an annotated parameter.
                caller = functions_by_qualname.get(call.caller_qualname)
                if caller is not None:
                    target = resolve_call_via_param_type(
                        call.callee_expr, caller, module_fqn, table, reexport_map, known_fqns)
            if target is None:
                # Unresolved: keep it as an external reference so "what does this
                # touch outside the repo" stays answerable, but never as a node.
                head = call.callee_expr.split(".")[0]
                if head in ("self", "cls") or len(call.callee_expr) < 2:
                    continue
                add_edge(Edge(src=src_id, dst=call.callee_expr, kind="CALLS",
                              file_path=pf.file_path, line=call.line,
                              resolved=False, external=True))
                sites.append(make_site(src_id, call.callee_expr, "CALLS", pf.file_path,
                                       call.line, call.column, call.flow, resolved=False))
                continue
            target = canonicalize_fqn(target, reexport_map)
            if target == src_id:
                continue
            external = target not in known_fqns
            add_edge(Edge(src=src_id, dst=target, kind="CALLS",
                          file_path=pf.file_path, line=call.line,
                          resolved=not external, external=external))
            sites.append(make_site(src_id, target, "CALLS", pf.file_path, call.line,
                                   call.column, call.flow, resolved=not external))

        mutations: list = []
        for edge in build_dataflow_edges(pf, module_fqn, table, known_fqns,
                                         known_modules, reexport_map, scope, mutations):
            add_edge(edge)
        for src_id, owner, value, write in mutations:
            sites.append(make_site(src_id, owner, "MUTATES", pf.file_path, write.line,
                                   write.column, write.flow, detail=value))

        for exit_site in pf.exits:
            src_id = scope.get(exit_site.owner_qualname)
            if src_id is None:
                continue
            dst, resolved = exit_site.target, False
            if exit_site.kind == "RAISES" and dst:
                found = resolve_type_name(dst, module_fqn, table, reexport_map, known_fqns)
                dst, resolved = (found, True) if found else (dst, False)
            sites.append(make_site(src_id, dst, exit_site.kind, pf.file_path, exit_site.line,
                                   exit_site.column, exit_site.flow, resolved=resolved))

    sites = number_sites(sites)
    aggregate_onto_edges(edges, sites)

    # -- 6. write ------------------------------------------------------------
    say("writing to store")
    # One transaction: a run that dies half-way must leave the previous index,
    # not the deletions without the insertions meant to replace them. (Closing
    # the store commits, so the rollback has to happen here.)
    try:
        # Summaries are the expensive part of the map, so carry them across the
        # delete-and-reinsert that reparsing a file requires. Anything whose body
        # actually changed fails the body-hash check and is queued afresh.
        touched = sorted(changed | removed)
        summary_snapshot = store.snapshot_summaries(touched)
        flow_snapshot = store.snapshot_flow_summaries(touched)
        edge_summary_snapshot = store.snapshot_edge_summaries(touched)
        store.forget_files(touched)

        for pf in parsed:
            rel = pf.file_path
            if rel not in current:
                continue
            path, digest = current[rel]
            store.record_file(
                path=rel, language=pf.language, module_fqn=module_fqn_map[rel],
                content_hash=digest, loc=len(_read_lines(path)), parse_error=pf.parse_error,
            )

        report.nodes = store.upsert_nodes(nodes.values())
        report.edges = store.upsert_edges(edges.values())
        store.put_flow_sites(sites)
        _write_outlines(store, nodes, sites, flow_snapshot)
        report.summaries_kept = store.restore_summaries(summary_snapshot)
        store.restore_edge_summaries(edge_summary_snapshot)
        store.recompute_degrees()

        # Fingerprints need the finished edge picture, so they come last.
        store.set_fingerprints(_fingerprints(store, nodes, edges))

        # Docstrings are a free summary tier; applying them here means a freshly
        # indexed repo is readable before any LLM pass is run.
        from .summarize import apply_docstring_summaries

        apply_docstring_summaries(store, commit=False)

        say("building hierarchy")
        build_hierarchy(store, repo_root, commit=False)

        store.set_meta("indexed_at", str(time.time()))
        store.commit()

    except BaseException:
        store.conn.rollback()
        raise

    for edge in edges.values():
        report.edge_kinds[edge.kind] = report.edge_kinds.get(edge.kind, 0) + 1
    report.files_parsed = len(parsed)
    report.elapsed_seconds = time.perf_counter() - started
    say(report.summary_line())

    if owns_store:
        store.close()
    return report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fingerprints(
    store: GraphStore,
    nodes: dict[str, Node],
    edges: dict[tuple[str, str, str], Edge],
) -> list[tuple[str, str]]:
    calls_by_src: dict[str, list[str]] = {}
    reads_by_src: dict[str, list[str]] = {}
    for edge in edges.values():
        if edge.kind == "CALLS":
            calls_by_src.setdefault(edge.src, []).append(edge.dst)
        elif edge.kind in ("READS", "MUTATES") and edge.detail:
            # detail may already hold several comma-joined value names
            reads_by_src.setdefault(edge.src, []).extend(
                part.strip() for part in edge.detail.split(",") if part.strip()
            )

    fan_in = {
        row["id"]: row["fan_in"]
        for row in store.conn.execute("SELECT id, fan_in FROM nodes")
    }
    return [
        (node_id, build_fingerprint(
            node,
            calls=calls_by_src.get(node_id),
            reads=list(dict.fromkeys(reads_by_src.get(node_id, []))) or None,
            caller_count=fan_in.get(node_id, 0),
        ))
        for node_id, node in nodes.items()
    ]


def _drop_unresolvable_reads(pf: ParsedFile) -> None:
    """Keep only the identifier reads that could become a READS edge.

    The parser records every identifier read inside a function: about twice as
    many records as there are calls, and the bulk of indexing memory. A read
    crosses a module boundary only through a name this file imported (or a
    module-level alias of one), so the rest can go before the next file is
    parsed. A star import brings in names this file doesn't list, so such files
    keep everything.
    """
    if any(imp.imported_name == "*" for imp in pf.imports):
        return
    names = {(imp.alias or imp.imported_name or imp.module).split(".")[0] for imp in pf.imports}
    names.update(alias for alias, _ in pf.top_level_aliases)
    pf.variable_refs = [ref for ref in pf.variable_refs if ref.name.split(".")[0] in names]


def _write_outlines(store: GraphStore, nodes: dict[str, Node], sites: list,
                    written: dict[str, tuple[str, str, str]]) -> None:
    """Heuristic step lists for the functions just parsed.

    A step list written by an LLM or an agent (*written*, snapshotted before the
    file's nodes were replaced) stands while the function's body is unchanged;
    otherwise the heuristic outline takes its place.
    """
    by_src: dict[str, list] = {}
    for site in sites:
        by_src.setdefault(site.src, []).append(site)
    for node_id, node in nodes.items():
        if node.kind != "function":
            continue
        text, source, body_hash = written.get(node_id, (None, None, None))
        if text and body_hash == node.body_hash:
            store.set_flow_summary(node_id, text, source, body_hash)
            continue
        store.set_flow_summary(node_id, outline(by_src.get(node_id, [])), "heuristic",
                               node.body_hash)


def _read_lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def _slice_hash(lines: list[str], start: int, end: int) -> str:
    if not lines:
        return ""
    chunk = "\n".join(lines[max(start - 1, 0):end])
    return hashlib.sha1(chunk.encode("utf-8", errors="replace")).hexdigest()[:16]


def _is_test_path(rel_path: str) -> bool:
    lowered = rel_path.lower()
    parts = Path(lowered).parts
    return (
        any(part in ("test", "tests", "__tests__", "spec") for part in parts)
        or Path(lowered).name.startswith("test_")
        or lowered.endswith(("_test.py", ".test.js", ".test.ts", ".spec.js", ".spec.ts"))
    )


def _is_exported(name: str, pf: ParsedFile) -> bool:
    if pf.exports:
        return name in pf.exports
    return not name.startswith("_")


__all__ = ["IndexReport", "index_repository", "content_hash"]
