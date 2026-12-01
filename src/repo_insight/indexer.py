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
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from .dataflow import build_dataflow_edges, resolve_call_via_param_type, resolve_type_name
from .hierarchy import REPO_ID, adopt_orphans, build_hierarchy
from .logic_flow import aggregate_onto_edges, make_site, number_sites, outline
from .model import Edge, Node, ParsedFile
from .parse import iter_source_files, language_of, parse_file
from .resolve import (
    SymbolTable,
    _extract_class_from_qualname,
    _file_path_to_module_fqn,
    build_module_fqn_map,
    barrel_reexports,
    build_symbol_table,
    canonicalize_fqn,
    enrich_star_imports,
    find_package_dirs,
    reexport_map_from,
    resolve_base_class,
    resolve_callee,
)
from .boundaries import BOUNDARIES_VERSION, build_boundaries
from .reading_tree import TREE_VERSION, build_reading_tree
from .store import GraphStore
from .summarize.skeleton import build_fingerprint

logger = logging.getLogger(__name__)



@dataclass
class IndexReport:
    repo_root: str
    files_seen: int = 0
    files_parsed: int = 0
    files_unchanged: int = 0
    files_removed: int = 0
    nodes: int = 0
    edges: int = 0
    derived_links: int = 0              # INITS and DISPATCHES, from the whole map
    edge_kinds: dict[str, int] = field(default_factory=dict)
    parse_errors: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)      # oversized or minified, with why
    summaries_kept: int = 0
    elapsed_seconds: float = 0.0
    stage_seconds: dict[str, float] = field(default_factory=dict)   # where the time went
    boundaries: dict[str, int] = field(default_factory=dict)        # "entry:route" → count
    structure_changed: bool = True     # False: whole-repo passes skipped (bodies changed only)
    # Definitions the parser found that did not become their own node. Must stay empty:
    # an agent guided by the map cannot see code the map dropped.
    lost_definitions: list[str] = field(default_factory=list)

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

    lap = [started]

    def stage(name: str) -> None:
        """Close the stage that ends here, timed since the previous one."""
        now = time.perf_counter()
        report.stage_seconds[name] = report.stage_seconds.get(name, 0.0) + now - lap[0]
        lap[0] = now

    if rebuild:
        store.wipe(compact=False)        # refilled straight away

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
    if previous and store.get_meta("parse_version") != PARSE_VERSION:
        changed = set(current)           # the parser learned something: read every file again
    removed = set(previous) - set(current)
    report.files_unchanged = len(current) - len(changed)
    report.files_removed = len(removed)
    stage("discover")

    if not changed and not removed:
        if store.get_node(REPO_ID) is None and previous:
            build_hierarchy(store, repo_root)
        stale_boundaries = store.get_meta("boundaries_version") != BOUNDARIES_VERSION
        if previous and stale_boundaries:
            report.boundaries = build_boundaries(store, repo_root)
        if previous and (stale_boundaries or store.get_meta("tree_version") != TREE_VERSION):
            build_reading_tree(store)
        say("index is up to date")
        report.elapsed_seconds = time.perf_counter() - started
        if owns_store:
            store.close()
        return report

    # -- 2. parse ------------------------------------------------------------
    # The re-export map that package files define decides the canonical FQN of
    # names defined elsewhere. A Python package's re-exports are stored, so an
    # unchanged __init__.py is re-read only when a module it star-imports changed
    # (re-reading all of them cost Home Assistant 2,900 files on a one-line edit).
    # JavaScript index files are not re-read either: nothing reads their re-exports
    # yet, and re-reading Sentry's 490 cost 20 s on every one-file edit.
    package_dirs = find_package_dirs(current)
    path_modules = {rel: _file_path_to_module_fqn(rel, package_dirs) for rel in current}
    stored_reexports = store.get_meta("reexports_version") == REEXPORTS_VERSION
    to_parse = set(changed)
    for rel in current:
        name = Path(rel).name
        if name == "__init__.py" and not stored_reexports:
            to_parse.add(rel)
    if stored_reexports:
        moved = {path_modules[rel] for rel in changed if rel in path_modules}
        moved |= {row["module_fqn"] for row in store.conn.execute(
            f"SELECT module_fqn FROM files WHERE path IN ({','.join('?' * len(removed))})",
            sorted(removed))} if removed else set()
        for row in store.conn.execute("SELECT DISTINCT path, star FROM reexports WHERE star IS NOT NULL"):
            if row["star"] in moved and row["path"] in current:
                to_parse.add(row["path"])

    say(f"parsing {len(to_parse)} files")
    parsed: list[ParsedFile] = []
    for rel, pf, error in _parse_all([(rel, current[rel][0]) for rel in sorted(to_parse)], repo_root):
        if pf is None:
            report.parse_errors.append(f"{rel}: {error}")
            continue
        if pf.parse_error:
            report.parse_errors.append(f"{rel}: {pf.parse_error}")
        parsed.append(pf)

    # A definition that went away (deleted, renamed, moved to another file) leaves
    # edges to it in files that did not change. Read those callers again so their
    # calls resolve afresh: after 231 Django commits, 40 edges pointed at nothing.
    if previous and not rebuild:
        from .languages import registry as _languages
        callers = (_callers_of_vanished(store, parsed, changed | removed, path_modules)
                   | _callers_of_changed_facts(store, parsed, changed | removed)
                   | _languages.also_reread(store, parsed, changed | removed, current, path_modules)
                   ) - to_parse - removed
        callers &= set(current)
        if callers:
            say(f"re-reading {len(callers)} files that called something that moved")
            for rel, pf, error in _parse_all([(rel, current[rel][0]) for rel in sorted(callers)], repo_root):
                if pf is None:
                    report.parse_errors.append(f"{rel}: {error}")
                    continue
                parsed.append(pf)
            changed |= callers
            to_parse |= callers
            report.files_unchanged -= len(callers)
    stage("parse")

    # -- 3. resolve ----------------------------------------------------------
    # Module FQNs are pure path arithmetic, so the whole repo is mapped even
    # though only a subset was parsed.
    module_fqn_map = dict(path_modules)
    module_fqn_map.update(build_module_fqn_map(parsed, package_dirs))
    known_modules = set(module_fqn_map.values())

    from .languages import registry
    registry.resolve_imports(parsed, module_fqn_map, repo_root)
    def public_names_of(module: str) -> list[str]:
        """A star-imported module that was not re-read: its public names, stored. Test
        modules count too, as they do when parsed (tests/serializers/models/ re-exports
        its model classes: filtering them dropped 67 of Django's re-exports)."""
        return [row["name"] for row in store.conn.execute(
            "SELECT name FROM nodes WHERE module = ? AND parent = ? AND kind IN ('class', 'function') "
            "AND is_exported = 1", (module, module))
            if not row["name"].startswith("_")]

    fresh_reexports = barrel_reexports(parsed, module_fqn_map, public_names_of)
    entries = [entry for found, _ in fresh_reexports.values() for entry in found]
    if stored_reexports:
        entries += [(row["alias"], row["canonical"], row["star"]) for row in store.conn.execute(
            "SELECT path, alias, canonical, star FROM reexports WHERE alias != ''")
            if row["path"] in current and row["path"] not in fresh_reexports]
    reexport_map = reexport_map_from(entries, known_modules)

    symbol_tables: dict[str, SymbolTable] = {
        pf.file_path: build_symbol_table(pf, module_fqn_map[pf.file_path], module_fqn_map)
        for pf in parsed
    }
    enrich_star_imports(parsed, symbol_tables, module_fqn_map)
    stage("resolve")

    # -- 4. build nodes ------------------------------------------------------
    say("building nodes")
    nodes: dict[str, Node] = {}
    per_file_scope: dict[str, _Scope] = {}   # file → {qualname: node id}, line-aware

    for pf in parsed:
        module_fqn = module_fqn_map[pf.file_path]
        source_lines = _read_lines(repo_root / pf.file_path)
        scope = _Scope()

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

        definitions = _definition_ids(module_fqn, pf.classes, pf.functions, known_modules)
        for kind, item, node_id, parent in definitions:
            if node_id in nodes:
                report.lost_definitions.append(f"{pf.file_path}:{item.start_line} {item.qualname}")
            if kind == "class":
                cls = item
                nodes[node_id] = Node(
                    id=node_id, kind="class", name=cls.name, qualname=cls.qualname,
                    module=module_fqn, parent=parent,
                    file_path=pf.file_path, language=pf.language,
                    start_line=cls.start_line, end_line=cls.end_line,
                    docstring=cls.docstring, bases=cls.bases, decorators=list(cls.decorators),
                    is_exported=_is_exported(cls.name, pf),
                    is_test=_is_test_path(pf.file_path),
                    body_hash=_slice_hash(source_lines, cls.start_line, cls.end_line),
                )
                scope.place(cls.qualname, cls.start_line, cls.end_line, node_id)
                scope.place(f"{cls.qualname}.__classbody__", cls.start_line, cls.end_line, node_id)
                continue
            func = item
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
            scope.place(func.qualname, func.start_line, func.end_line, node_id)

        per_file_scope[pf.file_path] = scope

    # Everything the graph can point at: what we just built, plus what is
    # already stored from files that did not change.
    # Stored ids of files read again this run are not known: what those files still
    # define is in `nodes`, and a definition they dropped must stop resolving.
    replaced = changed | removed
    known_fqns = set(nodes) | {
        row["id"] for row in store.conn.execute("SELECT id, file_path FROM nodes")
        if row["file_path"] not in replaced
    }
    # A name a module defines is that definition, whatever its package re-exports.
    reexport_map = {alias: canonical for alias, canonical in reexport_map.items()
                    if alias not in known_fqns}

    stage("nodes")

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
        functions_by_id = {scope.at(func.qualname, func.start_line): func for func in pf.functions}

        for imp in pf.imports:
            if imp.module == module_fqn:
                continue
            external = imp.module not in known_modules
            add_edge(Edge(src=module_fqn, dst=imp.module, kind="IMPORTS",
                          file_path=pf.file_path, line=0, external=external,
                          resolved=not external, detail=imp.imported_name))

        for cls in pf.classes:
            src_id = scope.at(cls.qualname, cls.start_line)
            if src_id is None:
                continue
            for base in cls.bases:
                # A base an adapter already resolved to an id (Go: an embedded type, an
                # interface the type satisfies) is taken as it is.
                target = base if base in known_fqns else resolve_base_class(base, table)
                if not target:
                    continue
                target = canonicalize_fqn(target, reexport_map)
                external = target not in known_fqns
                add_edge(Edge(src=src_id, dst=target, kind="INHERITS",
                              file_path=pf.file_path, line=cls.start_line,
                              external=external, resolved=not external))

        for call in pf.calls:
            src_id = scope.at(call.caller_qualname, call.line)
            if src_id is None:
                continue
            target = resolve_callee(call.callee_expr, call.caller_qualname, table, known_fqns)
            if target is None and call.callee_expr in known_fqns:
                target = call.callee_expr           # an adapter resolved it already (Go packages)
            if target is None:
                # `store.upsert(...)` where store is an annotated parameter.
                caller = functions_by_id.get(src_id)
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

        # What a class's attributes hold: `self.query = sql.Query(m)` in QuerySet makes
        # QuerySet HOLDS Query, detail "query". Read by _resolve_inherited_calls.
        for scope_qualname, attr, ctor in pf.attr_types:
            class_part = _extract_class_from_qualname(scope_qualname)
            owner = scope.get(class_part) if class_part else None
            if ctor.startswith("self."):
                # A property returning another attribute: QuerySet.query → _query.
                prop = scope.get(scope_qualname)
                if owner is not None and prop is not None:
                    add_edge(Edge(src=owner, dst=prop, kind="ALIASES", file_path=pf.file_path,
                                  resolved=True, external=False, detail=ctor[5:]))
                continue
            held = resolve_callee(ctor, scope_qualname, table, known_fqns)
            held = canonicalize_fqn(held, reexport_map) if held else None
            if owner is None or held is None or held not in known_fqns or held == owner:
                continue
            add_edge(Edge(src=owner, dst=held, kind="HOLDS", file_path=pf.file_path,
                          resolved=True, external=False, detail=attr))

        for exit_site in pf.exits:
            src_id = scope.at(exit_site.owner_qualname, exit_site.line)
            if src_id is None:
                continue
            dst, resolved = exit_site.target, False
            if exit_site.kind == "RAISES" and dst:
                found = resolve_type_name(dst, module_fqn, table, reexport_map, known_fqns)
                dst, resolved = (found, True) if found else (dst, False)
            sites.append(make_site(src_id, dst, exit_site.kind, pf.file_path, exit_site.line,
                                   exit_site.column, exit_site.flow, resolved=resolved))

    _resolve_inherited_calls(store, nodes, edges, sites, replaced)
    sites = number_sites(sites)
    aggregate_onto_edges(edges, sites)
    stage("edges")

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
        store.defer_search_rows()                # written once, before the commit
        rewritten = sorted(set(touched) | {pf.file_path for pf in parsed})
        # A first index or a rebuild has nothing to compare with: the passes run.
        structure_before = _structure(store, rewritten) if previous else None
        hierarchy_before = _hierarchy_fields(store, rewritten) if previous else []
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
        report.derived_links = derive_dispatch_links(store)
        store.put_flow_sites(sites)
        _write_outlines(store, nodes, sites, flow_snapshot)
        report.summaries_kept = store.restore_summaries(summary_snapshot)
        store.restore_edge_summaries(edge_summary_snapshot)
        store.recompute_degrees()
        stage("write")

        # Fingerprints need the finished edge picture, so they come last.
        store.set_fingerprints(_fingerprints(store, nodes, edges))
        stage("fingerprints")

        # Docstrings are a free summary tier; applying them here means a freshly
        # indexed repo is readable before any LLM pass is run.
        from .summarize import apply_docstring_summaries

        apply_docstring_summaries(store, commit=False)
        stage("docstrings")

        # The folder tree, entry and exit points and reading tree are rebuilt from
        # the whole graph (15 s for Home Assistant). An edit that leaves the
        # structure as it was (the usual one: a function body changes) cannot
        # change them.
        adopt_orphans(store, rewritten)          # as the hierarchy pass would
        same_structure = (
            previous and not removed and structure_before == _structure(store, rewritten)
            and store.get_node(REPO_ID) is not None
            and store.get_meta("boundaries_version") == BOUNDARIES_VERSION
            and store.get_meta("tree_version") == TREE_VERSION)
        report.structure_changed = not same_structure
        if same_structure:
            _restore_hierarchy_fields(store, hierarchy_before)
        else:
            say("building hierarchy")
            build_hierarchy(store, repo_root, commit=False)
            stage("hierarchy")
            report.boundaries = build_boundaries(store, repo_root, commit=False)
            stage("boundaries")
            build_reading_tree(store, commit=False)
            stage("reading tree")

        _store_reexports(store, fresh_reexports, removed, replace_all=not stored_reexports)

        store.flush_search_rows()
        stage("search rows")
        store.set_meta("indexed_at", str(time.time()))
        store.set_meta("parse_version", PARSE_VERSION)
        store.commit()
        stage("commit")

    except BaseException:
        store.conn.rollback()
        store.discard_search_rows()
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


def _resolve_inherited_calls(store: GraphStore, nodes: dict[str, Node],
                             edges: dict[tuple[str, str, str], Edge], sites: list,
                             replaced: frozenset[str] | set[str] = frozenset()) -> int:
    """Point `self.method()` calls at the base class that defines the method.

    The resolver sends `self.get_response()` to the caller's own class. When the
    method is inherited (Django's WSGIHandler gets get_response from BaseHandler)
    that name matches nothing, the call looked external, and everything behind it
    looked unreachable. Bases are searched breadth-first, nearest first, through
    first-party classes only. Returns how many calls were repointed.

    Stored rows count only for files not read again this run (*replaced*: changed or
    deleted), so what a file used to define or hold stops counting the moment it
    changes."""
    classes = {node_id for node_id, node in nodes.items() if node.kind == "class"}
    classes.update(row["id"] for row in store.conn.execute("SELECT id, file_path FROM nodes WHERE kind = 'class'")
                   if row["file_path"] not in replaced)
    bases: dict[str, list[str]] = {}
    for edge in edges.values():
        if edge.kind == "INHERITS" and not edge.external:
            bases.setdefault(edge.src, []).append(edge.dst)
    for row in store.conn.execute("SELECT src, dst, file_path FROM edges WHERE kind = 'INHERITS' AND external = 0"):
        if row["src"] not in nodes and row["file_path"] not in replaced:
            bases.setdefault(row["src"], []).append(row["dst"])
    known = set(nodes)
    stored_ids: Optional[set[str]] = None

    def defined(node_id: str) -> bool:
        nonlocal stored_ids
        if node_id in known:
            return True
        if stored_ids is None:
            stored_ids = {row["id"] for row in store.conn.execute(
                "SELECT id, file_path FROM nodes WHERE kind = 'function'") if row["file_path"] not in replaced}
        return node_id in stored_ids

    def inherited(owner: str, name: str) -> Optional[str]:
        queue, seen = list(bases.get(owner, ())), {owner}
        while queue:
            base = queue.pop(0)
            if base in seen:
                continue
            seen.add(base)
            if defined(f"{base}.{name}"):
                return f"{base}.{name}"
            queue.extend(bases.get(base, ()))
        return None

    remap: dict[str, str] = {}
    for key, edge in list(edges.items()):
        if edge.kind != "CALLS" or not edge.external:
            continue
        owner, _, name = edge.dst.rpartition(".")
        if owner not in classes or not name:
            continue
        target = remap.get(edge.dst) or inherited(owner, name)
        if target is None or target == edge.src:
            continue
        remap[edge.dst] = target
        raw = edge.dst
        del edges[key]
        new_key = (edge.src, target, "CALLS")
        if new_key in edges:
            edges[new_key].count += edge.count
            _note_raw(edges[new_key], raw)
        else:
            edge.dst, edge.external, edge.resolved = target, False, True
            _note_raw(edge, raw)
            edges[new_key] = edge
    # Calls through an attribute: `obj.query.add_ordering()`, `self.query.chain()`.
    # The attribute's type comes from what classes assign to it (HOLDS edges). A
    # call is linked only when exactly one held type defines the method (itself or
    # by inheritance). Without this, 69% of Django's calls led nowhere and the
    # map could not follow QuerySet → Query → SQLCompiler.
    held_by_class: dict[str, dict[str, set[str]]] = {}
    held_by_attr: dict[str, set[str]] = {}

    def hold(owner: str, held: str, detail: Optional[str]) -> None:
        for attr in (detail or "").split(", "):
            if attr:
                held_by_class.setdefault(owner, {}).setdefault(attr, set()).add(held)
                held_by_attr.setdefault(attr, set()).add(held)

    aliases: list[tuple[str, str, str]] = []           # (class, property, attribute)
    stored = store.conn.execute(
        "SELECT src, dst, kind, detail, file_path FROM edges WHERE kind IN ('HOLDS', 'ALIASES')").fetchall()
    for kind, src, dst, detail in [(e.kind, e.src, e.dst, e.detail) for e in edges.values()] + [
            (r["kind"], r["src"], r["dst"], r["detail"]) for r in stored
            if r["src"] not in nodes and r["file_path"] not in replaced]:
        if kind == "HOLDS":
            hold(src, dst, detail)
        elif kind == "ALIASES" and detail:
            aliases.append((src, dst.rsplit(".", 1)[-1], detail))
    for owner, prop, attr in aliases:
        for held in held_by_class.get(owner, {}).get(attr, set()).copy():
            hold(owner, held, prop)

    def held_types(owner: Optional[str], attr: str) -> tuple[set[str], bool]:
        """What *owner*'s attribute holds (its own or a base class's); else what any
        class's attribute of that name holds — a guess from the name alone, so the
        second value says True (inferred)."""
        queue, seen = [owner] if owner else [], set()
        while queue:
            cls = queue.pop(0)
            if cls in seen:
                continue
            seen.add(cls)
            if attr in held_by_class.get(cls, {}):
                return held_by_class[cls][attr], False
            queue.extend(bases.get(cls, ()))
        return held_by_attr.get(attr, set()), True

    def via_attribute(dst: str) -> Optional[str]:
        if not _DOTTED.fullmatch(dst):
            return None
        parts = dst.split(".")
        if len(parts) < 2:
            return None
        method, attr = parts[-1], parts[-2]
        owner = ".".join(parts[:-2])
        types, guessed = held_types(owner if owner in classes else None, attr)
        targets = {target for held in types
                   if (target := (f"{held}.{method}" if defined(f"{held}.{method}")
                                  else inherited(held, method)))}
        if len(targets) != 1:
            return None
        target = targets.pop()
        guessed_raw[dst] = guessed
        return target

    # Links made from an attribute's name alone (`user.save()` → whatever class some
    # attribute called `user` holds) are stored resolved=0: inferred. Right about 84%
    # of the time on Django; tools label them so an agent checks before trusting.
    guessed_raw: dict[str, bool] = {}          # raw expression -> linked by name alone
    if held_by_attr:
        for key, edge in list(edges.items()):
            if edge.kind != "CALLS" or not edge.external:
                continue
            raw = edge.dst
            target = remap.get(raw) or via_attribute(raw)
            if target is None or target == edge.src:
                continue
            remap[raw] = target
            guess = guessed_raw.get(raw, False)
            del edges[key]
            new_key = (edge.src, target, "CALLS")
            if new_key in edges:
                existing = edges[new_key]
                existing.count += edge.count
                existing.resolved = existing.resolved or not guess   # one certain call settles it
                _note_raw(existing, raw)
            else:
                edge.dst, edge.external, edge.resolved = target, False, not guess
                _note_raw(edge, raw)
                edges[new_key] = edge

    for site in sites:
        if site.kind == "CALLS" and site.dst in remap:
            # Keep the class it was called on: `SomeEndpoint.as_view()` lands on the
            # base class's as_view, but the route is SomeEndpoint's.
            site.detail = site.detail or site.dst.rpartition(".")[0]
            site.dst, site.resolved = remap[site.dst], True
    return len(remap)


_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")


# Never dispatched to through a base class: a constructor runs its own class's.
_NOT_DISPATCHED = {"__init__", "__new__", "__init_subclass__", "__class_getitem__"}


def derive_dispatch_links(store: GraphStore) -> int:
    """Links reading the code line by line misses, derived from the whole map.

    INITS     caller -> X.__init__ for every call of class X (its own __init__, else
              the nearest first-party base's). Certain: calling a class runs it.
    DISPATCHES Base.m -> Child.m for every method that overrides one in a first-party
              base (the nearest). A call to Base.m may run Child.m, so Child.m's
              callers include Base.m's: stored resolved=0, shown as inferred.

    Both are recomputed from the stored classes, bases and methods on every index,
    so they cannot go stale when a base class in another file changes. Followed when
    looking for callers and tests, not when following what a function calls.
    Returns how many were stored."""
    conn = store.conn
    conn.execute("DELETE FROM edges WHERE kind IN ('INITS', 'DISPATCHES')")
    classes = {row[0]: row[1] for row in conn.execute("SELECT id, file_path FROM nodes WHERE kind = 'class'")}
    methods: dict[str, set[str]] = {}
    for (node_id,) in conn.execute("SELECT id FROM nodes WHERE kind = 'function'"):
        owner, _, name = node_id.rpartition(".")
        if owner in classes:
            methods.setdefault(owner, set()).add(name)
    bases: dict[str, list[str]] = {}
    for src, dst in conn.execute("SELECT src, dst FROM edges WHERE kind = 'INHERITS' AND external = 0"):
        if dst in classes and src != dst:
            bases.setdefault(src, []).append(dst)

    def nearest(cls: str, name: str, include_self: bool) -> Optional[str]:
        queue, seen = ([cls] if include_self else list(bases.get(cls, ()))), {cls} if not include_self else set()
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            if name in methods.get(current, ()):
                return current
            queue.extend(bases.get(current, ()))
        return None

    rows = []
    for src, dst, file_path, line in conn.execute(
            "SELECT src, dst, file_path, line FROM edges WHERE kind = 'CALLS' AND external = 0"):
        if dst in classes:
            owner = nearest(dst, "__init__", include_self=True)
            if owner and f"{owner}.__init__" != src:
                rows.append((src, f"{owner}.__init__", "INITS", file_path, line, 1, file_path))
    for cls, names in methods.items():
        if cls not in bases:
            continue
        for name in names - _NOT_DISPATCHED:
            base = nearest(cls, name, include_self=False)
            if base:
                rows.append((f"{base}.{name}", f"{cls}.{name}", "DISPATCHES", classes[cls], 0, 0, None))
    conn.executemany(
        "INSERT OR IGNORE INTO edges (src, dst, kind, file_path, line, count, resolved, external, detail) "
        "VALUES (?, ?, ?, ?, ?, 1, ?, 0, NULL)",
        [(src, dst, kind, fp, line, resolved) for src, dst, kind, fp, line, resolved, _ in rows])
    return len(rows)


def _note_raw(edge: Edge, raw: str) -> None:
    """Keep the call as written (`thing.engine.start`) on a call linked through an
    attribute or a base class: the link depends on facts in other files, and an
    incremental update reads it to know which links to re-check."""
    known = (edge.detail or "").split(", ")
    if raw not in known:
        edge.detail = f"{edge.detail}, {raw}" if edge.detail else raw


REEXPORTS_VERSION = "2"       # 2: JavaScript default exports and `export … from`
# Bump when the parsers record something new: stored maps are re-read in full once
# (summaries are kept, as for any unchanged body).
PARSE_VERSION = "6"           # 6: TypeScript interfaces, enums, type aliases, abstract classes, implements; 2: nested JS scopes, `new`, `import()`, default exports; 3: attribute types;
                              # 4: one node per definition (~2 for repeats), function-local imports;
                              # 5: calls linked through an attribute or base class keep the call as written


def _hierarchy_fields(store: GraphStore, paths: list[str]) -> list[tuple]:
    """What the hierarchy pass wrote on the nodes of *paths*: a module's folder parent
    and generated summary, every node's depth and child count. A rewrite loses them;
    when the pass is skipped they are put back."""
    rows = []
    for start in range(0, len(paths), 400):
        chunk = paths[start:start + 400]
        rows += [tuple(row) for row in store.conn.execute(
            "SELECT id, kind, parent, depth, child_count, summary, summary_source "
            f"FROM nodes WHERE file_path IN ({','.join('?' * len(chunk))})", chunk)]
    return rows


def _restore_hierarchy_fields(store: GraphStore, rows: list[tuple]) -> None:
    from .hierarchy import HEURISTIC

    conn = store.conn
    conn.executemany("UPDATE nodes SET depth = ?, child_count = ? WHERE id = ?",
                     [(depth, kids, node_id) for node_id, _, _, depth, kids, _, _ in rows])
    modules = [row for row in rows if row[1] == "module"]
    conn.executemany("UPDATE nodes SET parent = ? WHERE id = ?",
                     [(parent, node_id) for node_id, _, parent, _, _, _, _ in modules])
    generated = [(node_id, summary) for node_id, _, _, _, _, summary, source in modules
                 if summary and source == HEURISTIC]
    if generated:
        store.set_summaries([(node_id, summary, HEURISTIC, store.conn.execute(
            "SELECT body_hash FROM nodes WHERE id = ?", (node_id,)).fetchone()[0])
            for node_id, summary in generated])


def _structure(store: GraphStore, paths: list[str]) -> tuple:
    """What the whole-repo passes read from *paths*: their functions and classes
    (kind, parent, decorators, docstring, summary), the links leaving them (with
    count and call order, not line numbers), and module-level calls with their
    guards (the `__main__` guard is how a script is found). Equal before and after
    an edit means those passes would produce what they already have."""
    if not paths:
        return ((), (), ())
    conn = store.conn
    nodes, ids = [], []
    for start in range(0, len(paths), 400):
        chunk = paths[start:start + 400]
        for row in conn.execute(
                "SELECT id, kind, parent, decorators, docstring, summary, is_exported, is_test "
                f"FROM nodes WHERE file_path IN ({','.join('?' * len(chunk))})", chunk):
            # A module's folder parent and summary belong to the hierarchy pass:
            # a rewrite clears them until it runs, so they are not structure.
            module = row["kind"] == "module"
            nodes.append((row["id"], row["kind"], None if module else row["parent"],
                          row["decorators"], row["docstring"], None if module else row["summary"],
                          row["is_exported"], row["is_test"]))
            ids.append(row["id"])
    edges, sites = [], []
    for start in range(0, len(ids), 400):
        chunk = ids[start:start + 400]
        marks = ",".join("?" * len(chunk))
        edges += [tuple(row) for row in conn.execute(
            "SELECT src, dst, kind, external, count, first_seq FROM edges "
            f"WHERE src IN ({marks})", chunk)]
        sites += [tuple(row) for row in conn.execute(
            "SELECT s.src, s.dst, s.guard FROM flow_sites s JOIN nodes n ON n.id = s.src "
            f"WHERE n.kind = 'module' AND s.src IN ({marks})", chunk)]
    return (sorted(nodes, key=repr), sorted(edges, key=repr), sorted(sites, key=repr))


def _store_reexports(store: GraphStore, fresh: dict, removed: set[str], replace_all: bool) -> None:
    """Keep each package file's re-exports for the next run (see the parse step)."""
    conn = store.conn
    if replace_all:
        conn.execute("DELETE FROM reexports")
    else:
        gone = sorted(set(fresh) | removed)
        for start in range(0, len(gone), 400):
            chunk = gone[start:start + 400]
            conn.execute(f"DELETE FROM reexports WHERE path IN ({','.join('?' * len(chunk))})", chunk)
    rows = []
    for path, (entries, stars) in fresh.items():
        rows += [(path, alias, canonical, star) for alias, canonical, star in entries]
        covered = {star for _, _, star in entries if star}
        rows += [(path, "", "", star) for star in stars - covered]   # keep the dependency
    conn.executemany("INSERT INTO reexports (path, alias, canonical, star) VALUES (?, ?, ?, ?)", rows)
    store.set_meta("reexports_version", REEXPORTS_VERSION)


# Below this many files a process pool costs more to start than it saves.
PARALLEL_MIN_FILES = 64


def parse_workers() -> int:
    """How many processes parse in parallel: REPO_INSIGHT_WORKERS, else one per
    core but one, at most 16. 1 parses in this process."""
    configured = os.environ.get("REPO_INSIGHT_WORKERS", "").strip()
    if configured.isdigit() and int(configured) >= 1:
        return int(configured)
    return max(1, min((os.cpu_count() or 2) - 1, 16))


def _parse_one(job: tuple[str, Path, Path]) -> tuple[str, Optional[ParsedFile], Optional[str]]:
    rel, path, repo_root = job
    try:
        pf = parse_file(path, repo_root)
    except (ValueError, OSError) as exc:
        return rel, None, str(exc)
    _drop_unresolvable_reads(pf)          # before the result crosses the process boundary
    return rel, pf, None


WORKER_COMMAND = [sys.executable, "-m", "repo_insight.parse.worker"]


def _parse_all(files: list[tuple[str, Path]], repo_root: Path):
    """Parse *files*, yielding (rel, ParsedFile or None, error) in the given order.

    Each file parses on its own, so this is the stage that spreads over cores (it
    was over half of a full index: 76 s of Home Assistant's 142). With enough files
    it runs in worker subprocesses (parse/worker.py says why not multiprocessing).
    Anything a worker did not hand back, because it crashed or could not start, is
    parsed here, so a failure costs time, never files."""
    workers = parse_workers()
    results: dict[str, tuple] = {}
    if workers > 1 and len(files) >= PARALLEL_MIN_FILES:
        count = min(workers, max(1, len(files) // 16))
        # Interleaved, so the big files spread across workers.
        chunks = [[(rel, str(path)) for rel, path in files[i::count]] for i in range(count)]
        try:
            results = _run_workers(chunks, repo_root)
        except OSError as exc:
            logger.warning("parallel parsing unavailable (%s); parsing in one process", exc)
    for rel, path in files:
        yield results.pop(rel, None) or _parse_one((rel, path, repo_root))


def _run_workers(chunks: list[list[tuple[str, str]]], repo_root: Path) -> dict[str, tuple]:
    import pickle
    import subprocess
    import threading

    import repo_insight

    env = dict(os.environ)
    package_root = str(Path(repo_insight.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
    env["REPO_INSIGHT_WORKERS"] = "1"          # a worker never starts workers of its own
    results: dict[str, tuple] = {}
    lock = threading.Lock()

    def read(stream) -> None:
        while header := stream.read(8):
            if len(header) < 8:
                return
            data = stream.read(int.from_bytes(header, "little"))
            try:
                result = pickle.loads(data)
            except Exception:                  # a truncated last frame from a crash
                return
            with lock:
                results[result[0]] = result

    processes, readers = [], []
    for chunk in chunks:
        process = subprocess.Popen([*WORKER_COMMAND, str(repo_root)], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
        reader = threading.Thread(target=read, args=(process.stdout,), daemon=True)
        reader.start()
        processes.append(process)
        readers.append(reader)
        try:
            process.stdin.write(pickle.dumps(chunk))
            process.stdin.close()
        except OSError:
            pass                               # it died at start: its files are parsed here
    for process, reader in zip(processes, readers):
        process.wait()
        reader.join()
        process.stdout.close()
        if process.returncode != 0:
            logger.warning("a parse worker exited with %s; its unfinished files are parsed "
                           "in this process", process.returncode)
    return results


def _callers_of_vanished(store: GraphStore, parsed: list[ParsedFile], touched: set[str],
                         path_modules: dict[str, str]) -> set[str]:
    """Files with an edge to a definition that the touched files no longer define."""
    if not touched:
        return set()
    before: set[str] = set()
    for chunk in _chunks(sorted(touched), 400):
        before.update(row["id"] for row in store.conn.execute(
            f"SELECT id FROM nodes WHERE file_path IN ({','.join('?' * len(chunk))})", chunk))
    now: set[str] = set()
    for pf in parsed:
        module = path_modules.get(pf.file_path)
        if module:
            now.add(module)
            now.update(node_id for _, _, node_id, _ in _definition_ids(module, pf.classes, pf.functions, set()))
    gone = sorted(before - now)
    files: set[str] = set()
    for chunk in _chunks(gone, 400):
        files.update(row["file_path"] for row in store.conn.execute(
            f"SELECT DISTINCT file_path FROM edges WHERE dst IN ({','.join('?' * len(chunk))}) "
            "AND file_path IS NOT NULL", chunk))
    return files


def _resolution_facts_before(store: GraphStore, files: list[str]):
    """What *files* told the resolver last time: methods per class, base classes, and
    what each attribute holds, all by name."""
    methods, bases, holds = set(), set(), set()
    classes: dict[str, tuple[str, str]] = {}          # class id -> (file, qualname)
    for chunk in _chunks(files, 400):
        marks = ",".join("?" * len(chunk))
        for row in store.conn.execute(
                f"SELECT id, kind, file_path, qualname FROM nodes WHERE file_path IN ({marks}) "
                "AND kind IN ('class', 'function')", chunk):
            if row["kind"] == "class":
                classes[row["id"]] = (row["file_path"], row["qualname"])
        for row in store.conn.execute(
                f"SELECT id, file_path, qualname FROM nodes WHERE file_path IN ({marks}) AND kind = 'function'",
                chunk):
            owner = row["id"].rpartition(".")[0]
            if owner in classes:
                methods.add((row["file_path"], classes[owner][1], row["id"].rpartition(".")[2]))
    for chunk in _chunks(sorted(classes), 400):
        marks = ",".join("?" * len(chunk))
        for row in store.conn.execute(
                f"SELECT src, dst, kind, detail FROM edges WHERE kind IN ('INHERITS', 'HOLDS') AND src IN ({marks})",
                chunk):
            file_path, qualname = classes[row["src"]]
            last = row["dst"].rpartition(".")[2]
            if row["kind"] == "INHERITS":
                bases.add((file_path, qualname, last))
            else:
                for attr in (row["detail"] or "").split(", "):
                    if attr:
                        holds.add((file_path, qualname, attr, last))
    return methods, bases, holds


def _resolution_facts_now(parsed: list[ParsedFile], files: set[str]):
    methods, bases, holds = set(), set(), set()
    for pf in parsed:
        if pf.file_path not in files:
            continue
        class_names = {c.qualname or c.name for c in pf.classes}
        for cls in pf.classes:
            for base in cls.bases:
                bases.add((pf.file_path, cls.qualname or cls.name, base.rpartition(".")[2].split("[")[0]))
        for fn in pf.functions:
            owner, _, name = (fn.qualname or fn.name).rpartition(".")
            if owner in class_names:
                methods.add((pf.file_path, owner, name))
        for method, attr, held in pf.attr_types:
            owner = method.rpartition(".")[0]
            if owner in class_names:
                holds.add((pf.file_path, owner, attr, held.rpartition(".")[2]))
    return methods, bases, holds


def _callers_of_changed_facts(store: GraphStore, parsed: list[ParsedFile], touched: set[str]) -> set[str]:
    """Files whose calls were resolved with facts the touched files changed.

    A call through an attribute (`thing.engine.stop()`) or an inherited method is linked
    from what classes elsewhere define and hold. When a touched file adds or removes a
    method, changes a class's bases or what an attribute holds, calls in files that did
    not change may now resolve differently: those files are read again. A plain body
    edit changes none of these facts and costs nothing."""
    if not touched:
        return set()
    m0, b0, h0 = _resolution_facts_before(store, sorted(touched))
    m1, b1, h1 = _resolution_facts_now(parsed, touched)
    changed_methods = m0 ^ m1
    method_names = {name for _, _, name in changed_methods}
    attrs = {attr for _, _, attr, _ in h0 ^ h1}
    rebased = {(f, q) for f, q, _ in b0 ^ b1}
    if not (method_names or attrs or rebased):
        return set()
    # Classes whose methods (own or inherited) changed, by name, with their subclasses.
    classes = {q.rpartition(".")[2] for _, q, _ in changed_methods} | {q.rpartition(".")[2] for _, q in rebased}
    if rebased:
        # A class with other bases inherits other methods: those of its old and new bases.
        base_names = {last for f, q, last in b0 | b1 if (f, q) in rebased}
        for chunk in _chunks(sorted(base_names), 400):
            for row in store.conn.execute(
                    f"SELECT id FROM nodes WHERE kind = 'class' AND name IN ({','.join('?' * len(chunk))})", chunk):
                method_names.update(r["name"] for r in store.conn.execute(
                    "SELECT name FROM nodes WHERE kind = 'function' AND id LIKE ? ESCAPE '\\'",
                    (row["id"].replace("_", "\\_").replace("%", "\\%") + ".%",)))
    children: dict[str, set[str]] = {}
    for row in store.conn.execute("SELECT src, dst FROM edges WHERE kind = 'INHERITS' AND external = 0"):
        children.setdefault(row["dst"].rpartition(".")[2], set()).add(row["src"].rpartition(".")[2])
    for _, q, last in b1:
        children.setdefault(last, set()).add(q.rpartition(".")[2])
    queue = list(classes)
    while queue:
        for child in children.get(queue.pop(), ()):
            if child not in classes:
                classes.add(child)
                queue.append(child)
    # Attributes that hold one of those classes.
    holders = {attr for _, _, attr, held in h0 | h1 if held in classes}
    for row in store.conn.execute("SELECT dst, detail FROM edges WHERE kind = 'HOLDS'"):
        if row["dst"].rpartition(".")[2] in classes:
            holders.update(a for a in (row["detail"] or "").split(", ") if a)
    files: set[str] = set()
    for row in store.conn.execute(
            "SELECT dst, external, detail, file_path FROM edges WHERE kind = 'CALLS' AND file_path IS NOT NULL"):
        if row["file_path"] in touched or row["file_path"] in files:
            continue
        raws = [row["dst"]] if row["external"] else (row["detail"] or "").split(", ")
        for raw in raws:
            parts = raw.split(".")
            if len(parts) < 2:
                continue
            if parts[-2] in attrs or (parts[-1] in method_names and (parts[-2] in holders or parts[-2] in classes)):
                files.add(row["file_path"])
                break
    return files


def _chunks(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


class _Scope(dict):
    """{qualname: node id} for one file, the first definition of each name; and, for a
    name defined more than once (a property's getter and setter, `lock` for Windows and
    for POSIX), which definition a given line belongs to."""

    def __init__(self):
        super().__init__()
        self.spans: dict[str, list[tuple[int, int, str]]] = {}

    def place(self, qualname: str, start: int, end: int, node_id: str) -> None:
        self.setdefault(qualname, node_id)
        self.spans.setdefault(qualname, []).append((start, end, node_id))

    def at(self, qualname: str, line: int) -> Optional[str]:
        spans = self.spans.get(qualname)
        if spans and len(spans) > 1:
            inside = [(end - start, node_id) for start, end, node_id in spans if start <= line <= end]
            if inside:
                return min(inside)[1]
        return self.get(qualname)


def _definition_ids(module_fqn: str, classes, functions,
                    reserved: set[str]) -> list[tuple[str, Any, str, str]]:
    """(kind, definition, id, parent id) for every class and function of one file.

    An id is its parent's id plus its own name: `get_map.build_map`,
    `get_map.Builder.fetch`, `get_map.build_map.<locals>.step`. The parent is the
    definition that encloses it in the source, so a function nested in the second of
    two same-named functions belongs to that one. A name defined twice in the same
    place (a property's setter, a platform variant) gets `~2`, `~3` in source order:
    every definition is a node, none overwrites another."""
    items = sorted([("class", c) for c in classes] + [("function", f) for f in functions],
                   key=lambda pair: (pair[1].start_line, -pair[1].end_line))
    placed: list[tuple[str, int, int, str]] = []        # (qualname, start, end, id)
    used: set[str] = set()
    out = []
    for kind, item in items:
        qualname = item.qualname or item.name
        if "." in qualname:
            parent_qual = _enclosing(qualname)
            around = [(end - start, node_id) for q, start, end, node_id in placed
                      if q == parent_qual and start <= item.start_line <= end]
            parent = (min(around)[1] if around else
                      next((node_id for q, _, _, node_id in placed if q == parent_qual),
                           f"{module_fqn}.{parent_qual}"))
            base = f"{parent}.{qualname[len(parent_qual) + 1:]}"
        else:
            parent, base = module_fqn, f"{module_fqn}.{qualname}"
        node_id, n = base, 1
        while node_id in used or node_id in reserved:
            n += 1
            node_id = f"{base}~{n}"
        used.add(node_id)
        placed.append((qualname, item.start_line, item.end_line, node_id))
        out.append((kind, item, node_id, parent))
    return out


def _enclosing(qualname: str) -> str:
    """The qualname of what defines *qualname*: `f.<locals>.g.<locals>.h` → `f.<locals>.g`."""
    outer = qualname.rsplit(".", 1)[0]
    return outer[:-len(".<locals>")] if outer.endswith(".<locals>") else outer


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
    # This file's own functions and classes, handed on as values (`func = cli`,
    # `register(handler)`): Sentry's runner reaches its whole CLI that way.
    names.update(func.name for func in pf.functions if func.qualname == func.name)
    names.update(cls.name for cls in pf.classes if "." not in cls.qualname)
    # A closure handed on as a callback: `on_commit(_do_schedule)`, `onClick={onClick}`.
    names.update(func.name for func in pf.functions if ".<locals>." in func.qualname)
    # `self.method` used as a value (a callback), for a method this file defines.
    methods = {func.name for func in pf.functions if func.is_method}
    pf.variable_refs = [ref for ref in pf.variable_refs
                        if ref.name.split(".")[0] in names
                        or (ref.name.startswith(("self.", "cls.")) and ref.name.count(".") == 1
                            and ref.name.split(".", 1)[1] in methods)]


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
    rows = []
    for node_id, node in nodes.items():
        if node.kind != "function":
            continue
        text, source, body_hash = written.get(node_id, (None, None, None))
        if text and body_hash == node.body_hash:
            rows.append((node_id, text, source, body_hash))
        else:
            rows.append((node_id, outline(by_src.get(node_id, [])), "heuristic", node.body_hash))
    store.set_flow_summaries(rows)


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


_JS_TEST_FILE = re.compile(r"\.(test|spec|stories)\.[cm]?[jt]sx?$")
# Folders of test support rather than product code: Sentry's src/sentry/testutils,
# Jest's __mocks__, fixture data.
_TEST_DIRS = frozenset({"test", "tests", "__tests__", "spec", "testutils", "test_utils",
                        "__mocks__", "__fixtures__", "fixtures"})


def _is_test_path(rel_path: str) -> bool:
    lowered = rel_path.lower()
    parts = Path(lowered).parts
    return (
        any(part in _TEST_DIRS for part in parts[:-1])
        or Path(lowered).name.startswith("test_")
        or Path(lowered).name == "conftest.py"
        or lowered.endswith(("_test.py", "_test.go"))
        # .spec.tsx, .test.jsx, .test.mjs …: React projects keep tests beside the code
        or bool(_JS_TEST_FILE.search(lowered))
    )


def _is_exported(name: str, pf: ParsedFile) -> bool:
    if pf.exports:
        return name in pf.exports
    return not name.startswith("_")


__all__ = ["IndexReport", "index_repository", "content_hash"]
