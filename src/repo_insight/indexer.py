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
import json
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
from .text_links import derive_text_links
from .model import OUTSIDE_CALL, Edge, FlowSite, Node, ParsedFile
from .parse import iter_source_files, language_of, parse_file
from .resolve import (
    SymbolTable,
    _extract_class_from_qualname,
    barrel_reexports,
    build_symbol_table,
    canonicalize_fqn,
    enclosing_local,
    is_own_name,
    enrich_star_imports,
    module_ids,
    reexport_map_from,
    resolve_base_class,
    resolve_callee,
    shadowed_names,
)
from .boundaries import BOUNDARIES_VERSION, build_boundaries
from .reading_tree import TREE_VERSION, build_reading_tree
from .store import GraphStore, like_text
from .summarize.skeleton import build_fingerprint
from .languages.typed import OVERLOADS, TYPED, TYPED_EXTENSIONS
from .value_types import COMMON_METHODS, JAVASCRIPT, JS_COMMON_METHODS, FileValues, GoFileValues, Types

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
    missing_languages: dict[str, int] = field(default_factory=dict)  # files whose grammar is absent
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
    _again: frozenset[str] = frozenset(),
) -> IndexReport:
    """Index (or re-index) *repo_root* into *store*. (*_again*: unchanged files to read as
    well, because what their calls were followed through has changed.)"""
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
    source_files = list(iter_source_files(repo_root, extensions, skipped=report.skipped,
                                          missing_languages=report.missing_languages))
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
    changed |= _again & set(current)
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
    path_modules = module_ids(current)
    # Adding or removing a file can rename another's module: a new __init__.py, or a
    # second app/main.py. Such a file is read again, as if it had changed.
    renamed = {row["path"] for row in store.conn.execute("SELECT path, module_fqn FROM files")
               if path_modules.get(row["path"], row["module_fqn"]) != row["module_fqn"]} - changed
    changed |= renamed
    report.files_unchanged -= len(renamed)
    stored_reexports = store.get_meta("reexports_version") == REEXPORTS_VERSION
    to_parse = set(changed)
    for rel in current:
        name = Path(rel).name
        if name == "__init__.py" and not stored_reexports:
            to_parse.add(rel)
    if stored_reexports:
        moved = {path_modules[rel] for rel in changed if rel in path_modules}
        moved |= {row["module_fqn"] for chunk in _chunks(sorted(removed), 400) for row in store.conn.execute(
            f"SELECT module_fqn FROM files WHERE path IN ({','.join('?' * len(chunk))})", chunk)}
        # … and whoever star-exports that one in turn.
        stars = [(row["path"], row["star"]) for row in store.conn.execute(
            "SELECT DISTINCT path, star FROM reexports WHERE star IS NOT NULL") if row["path"] in current]
        while found := {path for path, star in stars if star in moved and path not in to_parse}:
            to_parse |= found
            moved |= {path_modules[path] for path in found if path in path_modules}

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
        callers = (_callers_of_moved(store, parsed, changed | removed, path_modules)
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
    known_modules = set(module_fqn_map.values())

    from .languages import registry
    registry.resolve_imports(parsed, module_fqn_map, repo_root)
    python_modules = {module: path.endswith((".py", ".pyi")) for path, module in module_fqn_map.items()}

    def public_names_of(module: str) -> list[str]:
        """A star-imported module that was not re-read: its public names, stored. Test
        modules count too, as they do when parsed (tests/serializers/models/ re-exports
        its model classes: filtering them dropped 67 of Django's re-exports)."""
        return [row["name"] for row in store.conn.execute(
            "SELECT name FROM nodes WHERE module = ? AND parent = ? AND kind IN ('class', 'function') "
            "AND is_exported = 1", (module, module))
            if not row["name"].startswith("_") or not python_modules.get(module, True)] + [
            row["alias"][len(module) + 1:] for row in store.conn.execute(
                "SELECT path, alias FROM reexports WHERE alias LIKE ? ESCAPE '!'", (like_text(module) + ".%",))
            if not python_modules.get(module, True) and path_modules.get(row["path"]) == module
            and "." not in row["alias"][len(module) + 1:] and not row["alias"].endswith(".default")]

    fresh_reexports = barrel_reexports(parsed, module_fqn_map, public_names_of)
    entries = [entry for found, _ in fresh_reexports.values() for entry in found]
    if stored_reexports:
        entries += [(row["alias"], row["canonical"], row["star"]) for row in store.conn.execute(
            "SELECT path, alias, canonical, star FROM reexports WHERE alias != ''")
            if row["path"] in current and row["path"] not in fresh_reexports]
    reexport_map = reexport_map_from(entries, known_modules)
    shadowed = shadowed_names(entries, known_modules)

    symbol_tables: dict[str, SymbolTable] = {
        pf.file_path: build_symbol_table(pf, module_fqn_map[pf.file_path], module_fqn_map)
        for pf in parsed
    }
    enrich_star_imports(parsed, symbol_tables, module_fqn_map, reexport_map)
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
        if pf.typed is not None:                   # void Foo::bar() {}: Foo may be in another file
            here = {node_id for _, _, node_id, _ in definitions}
            definitions = [(kind, item, node_id, parent if parent in here else module_fqn) for kind, item, node_id, parent in definitions]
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
                # Only the file decides: Flask.test_request_context in src/flask/app.py
                # is product code, and pytest collects test_* only from test files.
                is_test=_is_test_path(pf.file_path) or (pf.typed is not None and _marked_test(func.decorators)),
                body_hash=_slice_hash(source_lines, func.start_line, func.end_line),
            )
            scope.place(func.qualname, func.start_line, func.end_line, node_id)

        per_file_scope[pf.file_path] = scope

    # Everything the graph can point at: what we just built, plus what is
    # already stored from files that did not change.
    # Stored ids of files read again this run are not known: what those files still
    # define is in `nodes`, and a definition they dropped must stop resolving.
    replaced = changed | removed
    kinds = {node_id: node.kind for node_id, node in nodes.items()}
    kinds.update((row["id"], row["kind"]) for row in store.conn.execute("SELECT id, kind, file_path FROM nodes")
                 if row["file_path"] not in replaced and row["id"] not in nodes)
    known_fqns = set(kinds)
    # `def layout()` in poetry/layouts/__init__.py beside poetry/layouts/layout.py: the module
    # has the plain id, but the name in the package is the function.
    for node_id in sorted(kinds):
        module, mark, number = node_id.rpartition("~")
        if mark and number.isdigit() and kinds[node_id] in ("function", "class") and kinds.get(module) == "module":
            shadowed.setdefault(module, node_id)
    # A name a module defines is that definition, whatever its package re-exports.
    reexport_map = {alias: canonical for alias, canonical in reexport_map.items()
                    if alias not in known_fqns or alias == canonical}      # (a module standing for itself stays)

    stage("nodes")

    # What values are made of, so a call through one can be followed (value_types.py).
    reading = {pf.file_path for pf in parsed}
    types = _value_types(store, kinds, known_modules, reexport_map, shadowed, module_fqn_map,
                         ignoring=replaced | reading)
    values = {pf.file_path: (GoFileValues if pf.language == "go" else FileValues)(
                  pf, module_fqn_map[pf.file_path], symbol_tables[pf.file_path], per_file_scope[pf.file_path], types)
              for pf in parsed if pf.language in FOLLOWED}
    value_facts = {path: one.facts() for path, one in values.items()}
    for node_id, node in nodes.items():
        if node.language != "go" or node.kind != "class":     # a Go type's methods: any file of its folder
            types.facts[node_id] = {}
    passed_on = _imported_through(store, parsed, module_fqn_map, known_modules, known_fqns, types, value_facts)
    for path, owners in value_facts.items():
        if not path.endswith(".go"):
            types.facts.update(owners)
            continue
        for owner, names in owners.items():
            types.facts[owner] = {**types.owner_facts(owner), **names}
    for pf in parsed:
        if pf.typed is not None:
            module = module_fqn_map[pf.file_path]
            value_facts[pf.file_path] = {module: {"@digest": [(pf.typed.digest,)]}}
            for method, owner in pf.typed.owners.items():      # void Foo::bar() in foo.cc, Foo in foo.h
                value_facts[pf.file_path].setdefault(method, {})["@owner"] = [(owner,)]
    class_bases = _bases_of(parsed, per_file_scope, symbol_tables, reexport_map, known_fqns, types)
    for cls, found in class_bases.items():
        types.bases[cls] = list(found)
    value_uses: dict[str, set[str]] = {}
    field_defs: list[tuple] = []
    field_uses: list[tuple] = []
    if previous and not rebuild:
        again = _files_resting_on(store, value_facts, nodes, class_bases, replaced) | passed_on
        if stored_reexports:
            again |= _importers_of_moved_exports(store, fresh_reexports, removed, reexport_map, path_modules, repo_root)
        again -= reading | _again
        if again & set(current):
            say(f"re-reading {len(again)} files whose calls go through what changed")
            report = index_repository(repo_root, store, extensions=extensions, progress=progress,
                                      _again=_again | again)
            if owns_store:
                store.close()
            return report
    property_names = {row["owner"].rpartition(".")[2] for row in store.conn.execute(
        "SELECT owner FROM value_facts WHERE name = '@property'")} | {
        owner.rpartition(".")[2] for owners in value_facts.values() for owner, names in owners.items()
        if "@property" in names}
    # Names a member read can hand on as a value, `queryFn: api.list` (Python's: dataflow.py).
    handed_names = {node_id.rpartition(".")[2] for node_id, kind in kinds.items() if kind in ("function", "class")} \
        if any(pf.language in HANDS_ON for pf in parsed) else set()
    unplaced: set[tuple[str, str, str]] = set()        # (caller, call, language) on a value of unknown type
    stage("value types")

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
            for target in class_bases.get(src_id, ()):
                external = target not in known_fqns
                add_edge(Edge(src=src_id, dst=target, kind="INHERITS",
                              file_path=pf.file_path, line=cls.start_line,
                              external=external, resolved=not external))

        def itself(src_id: str, path: str, call) -> FlowSite:
            """A function's call to itself: no link between two things, but a place to edit."""
            return make_site(src_id, src_id, "RECURSES", path, call.line, call.column, call.flow, resolved=True)

        followed = values.get(pf.file_path)
        adrift: set[tuple[str, str]] = set()           # this file's part of `unplaced`
        for call in pf.calls:
            src_id, elsewhere = scope.at(call.caller_qualname, call.line), False
            if src_id is None:
                continue
            if pf.typed is not None:                   # languages/typed.py has worked it out, or it is not ours
                known = call.to if call.to in known_fqns else None
                if known == src_id:
                    sites.append(itself(src_id, pf.file_path, call))
                    continue
                said = call.callee_expr if known and known.rpartition(".")[2] != call.callee_expr else None
                add_edge(Edge(src=src_id, dst=known or call.callee_expr, kind="CALLS", file_path=pf.file_path, line=call.line,
                              resolved=known is not None and not call.guess, external=known is None, detail=said))
                sites.append(make_site(src_id, known or call.callee_expr, "CALLS", pf.file_path, call.line, call.column,
                                       call.flow, resolved=known is not None))
                continue
            if followed is not None:
                found, elsewhere = _follow(call, followed, types)
                if len(found) > 1:
                    # `store = Memory() if fast else Disk()`: a call to either.
                    for target in sorted(found.keys() - {src_id}):
                        add_edge(Edge(src=src_id, dst=target, kind="CALLS", file_path=pf.file_path,
                                      line=call.line, resolved=False, external=False,
                                      detail=call.callee_expr))
                    sites.append(make_site(src_id, sorted(found)[0], "CALLS", pf.file_path, call.line,
                                           call.column, call.flow, resolved=True))
                    continue
                if found:
                    target, called_on = found.popitem()
                    if target == src_id:
                        sites.append(itself(src_id, pf.file_path, call))
                        continue
                    plain = resolve_callee(call.callee_expr, call.caller_qualname, table, known_fqns)
                    # Linked through a type: keep the call as written (see _note_raw).
                    raw = None if plain and canonicalize_fqn(plain, reexport_map) == target else call.callee_expr
                    add_edge(Edge(src=src_id, dst=target, kind="CALLS", file_path=pf.file_path, line=call.line,
                                  resolved=True, external=False, detail=raw))
                    # `SomeEndpoint.as_view()` runs its base's as_view, but the route is SomeEndpoint's.
                    inherited = called_on if called_on and target.rpartition(".")[0] != called_on else None
                    sites.append(make_site(src_id, target, "CALLS", pf.file_path, call.line,
                                           call.column, call.flow, detail=inherited, resolved=True))
                    continue
                if not elsewhere and call.chain is not None and pf.language != "go":
                    adrift.add((src_id, call.callee_expr))
            if pf.language == "go" and call.callee_expr in known_fqns:
                # languages/go.py already named it. Resolved again, `store.repo.New` had its
                # first part taken for the import `store` and became store.repo.repo.New.
                target = call.callee_expr
            elif (call.local or (pf.language != "go" and is_own_name(
                    head := call.callee_expr.partition(".")[0], call.caller_qualname, pf.bound)
                    and enclosing_local(head, call.caller_qualname, module_fqn, known_fqns) is None)):
                target = None                       # `def takes(edges): edges()` is not the file's edges()
            else:
                target = resolve_callee(call.callee_expr, call.caller_qualname, table, known_fqns)
            if target is None and not call.local and call.callee_expr in known_fqns:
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
                sites.append(make_site(src_id, call.callee_expr, "CALLS", pf.file_path, call.line, call.column,
                                       call.flow, detail=OUTSIDE_CALL if elsewhere else None, resolved=False))
                continue
            target = canonicalize_fqn(target, reexport_map)
            for _ in range(4):                       # a module cannot be called: what it stands for is
                if target not in shadowed or kinds.get(target) != "module":
                    break
                target = canonicalize_fqn(shadowed[target], reexport_map)
            if target not in known_fqns and followed is not None:
                target = types.place(target) or target
            if target == src_id:
                sites.append(itself(src_id, pf.file_path, call))
                continue
            external = target not in known_fqns
            add_edge(Edge(src=src_id, dst=target, kind="CALLS",
                          file_path=pf.file_path, line=call.line,
                          resolved=not external, external=external))
            sites.append(make_site(src_id, target, "CALLS", pf.file_path, call.line,
                                   call.column, call.flow, resolved=not external))

        if followed is not None:
            for (where, chain), line in pf.attr_reads.items():
                read = chain[0] if len(chain) == 1 else (chain[-2] if chain[-1] == "=" else chain[-1])[1:]
                hands_on = pf.language in HANDS_ON and chain[-1] != "=" and read in handed_names
                if (read not in property_names and not hands_on) or (src_id := scope.at(where, line)) is None:
                    continue
                for value in followed.value(chain, where):
                    for target in (types.handed_on(value) if hands_on else set()) - {src_id}:
                        add_edge(Edge(src=src_id, dst=target, kind="REFERS", file_path=pf.file_path, line=line,
                                      resolved=True, external=False))
                    for target in (types.property_read(value) if read in property_names and len(chain) > 1
                                   else set()) - {src_id}:
                        add_edge(Edge(src=src_id, dst=target, kind="CALLS", file_path=pf.file_path, line=line,
                                      resolved=True, external=False, detail="property"))
            common = JS_COMMON_METHODS if pf.language in JAVASCRIPT else COMMON_METHODS
            value_uses[pf.file_path] = types.take_uses() | {
                name for _, raw in adrift if (name := raw.rpartition(".")[2]) not in common
            } | {chain[-2] if chain[-1] == "=" else chain[-1] for _, chain in pf.attr_reads}
            unplaced |= {(src, raw, pf.language) for src, raw in adrift}

        if pf.typed is not None:                       # types taken and returned, functions handed on
            for where, target, kind, line, detail in pf.typed.links:
                qualname, _, start = where.partition("\0")
                src_id = scope.at(qualname, int(start or line))
                if src_id is not None and target in known_fqns and target != src_id:
                    add_edge(Edge(src=src_id, dst=target, kind=kind, file_path=pf.file_path, line=line,
                                  resolved=True, external=False, detail=detail or None))
            field_defs += [(pf.file_path, *one) for one in pf.typed.field_defs]
            for owner, name, where, line, how, sure in pf.typed.field_uses:
                if (src_id := scope.at(where, line) or (module_fqn if where == "<module>" else None)) is not None:
                    field_uses.append((pf.file_path, owner, name, src_id, line, how, int(sure)))
            continue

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
    _link_only_definition(types, edges, unplaced, {module_fqn_map[path]: path for path in module_fqn_map})
    # A function's calls to itself are places to edit, not steps of its flow or links.
    recursive = [site for site in sites if site.kind == "RECURSES"]
    sites = number_sites([site for site in sites if site.kind != "RECURSES"])
    aggregate_onto_edges(edges, sites)
    sites = [*sites, *number_sites(recursive)]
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
        store.put_value_facts(value_facts, value_uses)
        store.put_fields([pf.file_path for pf in parsed if pf.typed is not None], field_defs, field_uses)
        report.edges = store.upsert_edges(edges.values())
        report.derived_links = derive_dispatch_links(store) + derive_text_links(store, repo_root)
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
        store.set_meta("missing_languages", json.dumps(report.missing_languages))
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


def _bases_of(parsed: list[ParsedFile], scopes: dict, tables: dict[str, SymbolTable],
              reexport_map: dict[str, str], known_fqns: set[str], types: Types) -> dict[str, list[str]]:
    """{class id: its base classes, resolved} for the files read this run."""
    found: dict[str, list[str]] = {}
    for pf in parsed:
        for cls in pf.classes:
            src_id = scopes[pf.file_path].at(cls.qualname, cls.start_line)
            for base in cls.bases if src_id is not None else ():
                # A base an adapter already resolved to an id (Go: an embedded type, an
                # interface the type satisfies) is taken as it is.
                target = base if base in known_fqns or pf.typed is not None else resolve_base_class(base, tables[pf.file_path])
                if target:
                    target = canonicalize_fqn(target, reexport_map)
                    if target not in known_fqns:
                        target = types.place(target) or target
                    found.setdefault(src_id, []).append(target)
    return found


def _imported_through(store: GraphStore, parsed: list[ParsedFile], module_fqn_map: dict[str, str],
                      modules: set[str], known_fqns: set[str], types: Types, facts: dict) -> set[str]:
    """`from .queries import find` where queries.py only imports find itself: state, among the
    facts of queries.py, what its `find` is. (An __init__.py's are re-exports already.)
    Returns files to read again: ones that pass a name on but were not read this run."""
    by_module = {module_fqn_map[pf.file_path]: pf for pf in parsed if pf.language == "python"}
    wanted: dict[str, set[str]] = {}
    for pf in by_module.values():
        for imp in pf.imports:
            if imp.imported_name in (None, "*") or imp.module not in modules:
                continue
            name = types.canonical(f"{imp.module}.{imp.imported_name}")
            owner, _, last = name.rpartition(".")
            if name not in known_fqns and owner in modules:
                wanted.setdefault(owner, set()).add(last)
    for module, pf in by_module.items():                # what others wanted of it before
        for row in store.conn.execute("SELECT name FROM value_facts WHERE owner = ?", (module,)):
            wanted.setdefault(module, set()).add(row["name"])
    unread: set[str] = set()
    paths = {module: path for path, module in module_fqn_map.items()}
    queue = [(module, name) for module, names in wanted.items() for name in names]
    seen = set(queue)
    while queue:
        module, name = queue.pop()
        pf = by_module.get(module)
        if pf is None:
            if name not in types.owner_facts(module) and store.conn.execute(
                    "SELECT 1 FROM edges WHERE src = ? AND kind = 'IMPORTS' AND external = 0 "
                    "AND (', ' || detail || ',') LIKE ? ESCAPE '!'", (module, f"%, {like_text(name)},%")).fetchone():
                unread.add(paths[module])
            continue
        for imp in pf.imports:
            if imp.scope or (imp.alias or imp.imported_name) != name or imp.imported_name in (None, "*"):
                continue
            target = types.canonical(f"{imp.module}.{imp.imported_name}")
            if not types.is_ours(target) or target == f"{module}.{name}":
                continue
            known = facts.setdefault(pf.file_path, {}).setdefault(module, {}).setdefault(name, [])
            if (f"={target}",) not in known:
                known.append((f"={target}",))
            owner, _, last = target.rpartition(".")
            if target not in known_fqns and owner in modules and (owner, last) not in seen:
                seen.add((owner, last))
                queue.append((owner, last))
    return unread


def _value_types(store: GraphStore, kinds: dict[str, str], modules: set[str], reexport_map: dict[str, str],
                 shadowed: dict[str, str], module_fqn_map: dict[str, str],
                 ignoring: set[str]) -> Types:
    """The follower of values, knowing the files read this run and, from the store, the rest."""
    bases: dict[str, list[str]] = {}
    for row in store.conn.execute("SELECT src, dst, file_path FROM edges WHERE kind = 'INHERITS' AND external = 0"):
        if row["file_path"] not in ignoring:
            bases.setdefault(row["src"], []).append(row["dst"])
    conftests = {path.rpartition("/")[0]: module for path, module in module_fqn_map.items()
                 if path.rpartition("/")[2] == "conftest.py"}
    return Types({i for i, kind in kinds.items() if kind == "class"},
                 {i for i, kind in kinds.items() if kind == "function"}, modules, bases, reexport_map,
                 shadowed, lambda owner: store.value_facts(owner, ignoring), conftests, module_fqn_map)


def _follow(call, followed: FileValues, types: Types) -> tuple[dict[str, Optional[str]], bool]:
    """({what *call* runs: the class it is called on}, whether it is known to be outside the
    repository), as far as the types of values say. A plain name counts only when the function around it gave it a value."""
    if call.chain is not None:
        return types.called(followed.value(call.chain, call.caller_qualname))
    name = call.callee_expr
    if not name.isidentifier() or not followed.binds(name, call.caller_qualname):
        return {}, False
    return types.called(followed.value((name,), call.caller_qualname))


def _importers_of_moved_exports(store: GraphStore, fresh: dict, removed: set[str], reexports: dict[str, str],
                                path_modules: dict[str, str], repo_root: Path) -> set[str]:
    """Unchanged files that import a name whose meaning changed: pkg/__init__.py now takes
    `run` from .b instead of .a, so `from pkg import run` elsewhere is another function."""
    before: set[tuple[str, str]] = set()
    for chunk in _chunks(sorted(set(fresh) | removed), 400):
        before |= {(row["alias"], row["canonical"]) for row in store.conn.execute(
            f"SELECT alias, canonical FROM reexports WHERE path IN ({','.join('?' * len(chunk))})", chunk)}
    now = {(alias, canonical) for entries, _ in fresh.values() for alias, canonical, _ in entries}
    moved = {alias for alias, canonical in before ^ now if alias and alias != canonical}
    if not moved:
        return set()
    aliases: dict[str, list[str]] = {}
    for alias, canonical in reexports.items():
        aliases.setdefault(canonical, []).append(alias)
    queue = list(moved)
    while queue:                                           # and what re-exports that name in turn
        found = [alias for alias in aliases.get(queue.pop(), ()) if alias not in moved]
        moved.update(found)
        queue += found
    modules = set(path_modules.values())
    names: dict[str, set[str]] = {}                        # module → what to look for in its importers
    for alias in moved:
        if alias in modules:                               # what calling the module itself runs
            names.setdefault(alias, set()).add("")
        owner, _, name = alias.rpartition(".")
        names.setdefault(owner, set()).add("" if name == "default" else name)
    wanted: dict[str, set[str]] = {}
    for chunk in _chunks(sorted(names), 400):
        for row in store.conn.execute(
                "SELECT DISTINCT file_path, dst FROM edges WHERE kind = 'IMPORTS' AND external = 0 "
                f"AND dst IN ({','.join('?' * len(chunk))})", chunk):
            if row["file_path"] in path_modules and row["file_path"] not in fresh:
                wanted.setdefault(row["file_path"], set()).update(names[row["dst"]])
    out = set()
    for path, looked_for in wanted.items():
        try:
            text = "" if "" in looked_for else (repo_root / path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if any(name in text for name in looked_for):
            out.add(path)
    return out


def _files_resting_on(store: GraphStore, facts: dict, nodes: dict[str, Node], class_bases: dict[str, list[str]],
                      replaced: set[str]) -> set[str]:
    """Unchanged files with a call that was followed through something the changed files now
    state differently: a field's class, a return type, a method added or gone, a base."""
    stated = {(owner, name, json.dumps(value)) for owners in facts.values() for owner, names in owners.items()
              for name, values in names.items() if "@" not in name[1:] for value in values}
    stated_before, known_before, bases_before = set(), set(), set()
    for chunk in _chunks(sorted(replaced), 400):
        marks = ",".join("?" * len(chunk))
        stated_before |= {(row["owner"], row["name"], row["value"]) for row in store.conn.execute(
            f"SELECT owner, name, value FROM value_facts WHERE path IN ({marks})", chunk)}
        known_before |= {row["id"] for row in store.conn.execute(
            f"SELECT id FROM nodes WHERE file_path IN ({marks}) AND kind IN ('class', 'function')", chunk)}
        bases_before |= {(row["src"], row["dst"]) for row in store.conn.execute(
            f"SELECT src, dst FROM edges WHERE kind = 'INHERITS' AND file_path IN ({marks})", chunk)}
    changed_names = {("." if name == "@property" else "") + (
        owner.rpartition(".")[2] if name in ("return", "yield", "@property") else name)
        for owner, name, _ in stated ^ stated_before}
    now = {node_id for node_id, node in nodes.items() if node.kind in ("class", "function")
           and node.file_path in replaced}
    changed_names |= {node_id.rpartition(".")[2] for node_id in now ^ known_before}
    bases_now = {(cls, base) for cls, found in class_bases.items() for base in found
                 if cls in nodes and nodes[cls].file_path in replaced}
    changed_names |= {"^" + cls for cls, _ in bases_now ^ bases_before}
    if not changed_names:
        return set()
    return {row["path"] for row in store.conn.execute("SELECT path, names FROM value_uses")
            if row["path"] not in replaced and not changed_names.isdisjoint(row["names"].split(" "))}


def _link_only_definition(types: Types, edges: dict[tuple[str, str, str], Edge],
                          unplaced: set[tuple[str, str, str]], modules: dict[str, str]) -> None:
    """`entry.controller.request_cancel()` where nothing says what `entry` is, but one class
    in the repository has a request_cancel: linked to it, stored resolved=0 (inferred). Not
    for names that strings, files or containers have too, nor across languages. (The call
    sites keep the call as written: the reading tree follows names itself, and says so.)"""
    def home(node_id: str) -> str:
        while node_id and node_id not in modules:
            node_id = node_id.rpartition(".")[0]
        return modules.get(node_id, "")

    def is_python(node_id: str) -> bool:
        return home(node_id).endswith((".py", ".pyi"))

    wanted: dict[bool, set[str]] = {True: set(), False: set()}
    for _, raw, language in unplaced:
        python, name = language == "python", raw.rpartition(".")[2]
        if name not in (COMMON_METHODS if python else JS_COMMON_METHODS) and not name.startswith("__"):
            wanted[python].add(name)
    definers: dict[tuple[bool, str], list[str]] = {}
    for function in types.functions:
        owner, _, name = function.rpartition(".")
        if (name in wanted[True] or name in wanted[False]) and owner in types.classes \
                and not home(owner).endswith((".go", *TYPED_EXTENSIONS)):      # those are followed on their own
            definers.setdefault((is_python(owner), name), []).append(owner)

    def only(python: bool, name: str) -> Optional[str]:
        owners = definers.get((python, name), ()) if name in wanted[python] else ()
        if len(owners) == 1:
            return f"{owners[0]}.{name}"
        # One class and those that override it: the call is to the first.
        for owner in owners if len(owners) <= 40 else ():
            if all(owner in types.order(other) for other in owners):
                return f"{owner}.{name}"
        return None

    for src, raw, language in unplaced:
        edge = edges.get((src, raw, "CALLS"))
        target = only(language == "python", raw.rpartition(".")[2]) if edge is not None and edge.external else None
        if target is None or target == src:
            continue
        del edges[src, raw, "CALLS"]
        known = edges.get((src, target, "CALLS"))
        if known is not None:
            known.count += edge.count
            _note_raw(known, raw)
        else:
            edge.dst, edge.external, edge.resolved = target, False, False
            _note_raw(edge, raw)
            edges[src, target, "CALLS"] = edge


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
        if cls not in bases or classes[cls].endswith(TYPED_EXTENSIONS):
            continue
        for name in names - _NOT_DISPATCHED:
            base = nearest(cls, name, include_self=False)
            if base:
                rows.append((f"{base}.{name}", f"{cls}.{name}", "DISPATCHES", classes[cls], 0, 0, None))
    rows += _typed_dispatch(conn, classes, bases)
    # Defined twice in one place, `if fast: def step(): … else: def step(): …`: calls are
    # linked to the first, and may run any. (Not a property's setter, nor an overload stub.)
    for node_id, decorators, file_path, language in conn.execute(
            "SELECT id, decorators, file_path, language FROM nodes WHERE kind = 'function' AND id LIKE '%~%'"):
        first, _, number = node_id.rpartition("~")
        if language in OVERLOADS:                    # not defined twice: another function of the same name
            continue
        if number.isdigit() and not any(d.endswith((".setter", ".deleter", ".getter", "overload", ".register"))
                                        for d in json.loads(decorators or "[]")):
            rows.append((first, node_id, "DISPATCHES", file_path, 0, 0, None))
    conn.executemany(
        "INSERT OR IGNORE INTO edges (src, dst, kind, file_path, line, count, resolved, external, detail) "
        "VALUES (?, ?, ?, ?, ?, 1, ?, 0, NULL)",
        [(src, dst, kind, fp, line, resolved) for src, dst, kind, fp, line, resolved, _ in rows])
    return len(rows)


def _typed_dispatch(conn, classes: dict[str, str], bases: dict[str, list[str]]) -> list[tuple]:
    """Overrides in C++, Java, C#, Rust, PHP, Ruby, Kotlin and Swift. A method may be written
    away from its type (`void Foo::bar()`, `impl Foo`): value_facts says whose it is. One name
    can stand for several functions there: an override takes as many arguments."""
    owners = {row[0]: json.loads(row[1])[0] for row in conn.execute("SELECT owner, value FROM value_facts WHERE name = '@owner'")}
    methods: dict[str, dict[str, list[tuple[str, int]]]] = {}
    for node_id, name, params, decorators, language in conn.execute(
            "SELECT id, name, params, decorators, language FROM nodes WHERE kind = 'function'"):
        owner = owners.get(node_id) or node_id.rpartition(".")[0]
        if language in TYPED and owner in classes and not {"static", "constructor"} & set(json.loads(decorators or "[]")) \
                and name not in (owner.rpartition(".")[2], "__construct", "initialize", "init"):
            methods.setdefault(owner, {}).setdefault(name, []).append((node_id, len(json.loads(params or "[]"))))
    rows = []
    for cls, names in methods.items():
        if cls not in bases:
            continue
        order, queue, seen = [], list(bases[cls]), {cls}
        while queue:
            base = queue.pop(0)
            if base not in seen:
                seen.add(base)
                order.append(base)
                queue.extend(bases.get(base, ()))
        for name, mine in names.items():
            for node_id, count in mine:
                for base in order:
                    theirs = methods.get(base, {}).get(name, [])
                    match = next((one for one, many in theirs if many == count), theirs[0][0] if len(theirs) == len(mine) == 1 else None)
                    if match:
                        rows.append((match, node_id, "DISPATCHES", classes[cls], 0, 0, None))
                        break
    return rows


def _note_raw(edge: Edge, raw: str) -> None:
    """Keep the call as written (`thing.engine.start`) on a call linked through an
    attribute or a base class: the link depends on facts in other files, and an
    incremental update reads it to know which links to re-check."""
    known = (edge.detail or "").split(", ")
    if raw not in known:
        edge.detail = f"{edge.detail}, {raw}" if edge.detail else raw


REEXPORTS_VERSION = "3"       # 2: JavaScript default exports and `export … from`
# Bump when the parsers record something new: stored maps are re-read in full once
# (summaries are kept, as for any unchanged body).
FOLLOWED = JAVASCRIPT | {"python", "go"}   # languages whose values are followed (value_types.py)
HANDS_ON = FOLLOWED                        # … and whose functions used as values are found by following too
PARSE_VERSION = "19"           # 17: C, C++, Java, C#, Rust, PHP, Ruby, Kotlin, Swift; 15: calls of a function to itself; 8: what names, fields and returns are made of; 7: imports through namespace packages and project roots; 6: TypeScript interfaces, enums, type aliases, abstract classes, implements; 2: nested JS scopes, `new`, `import()`, default exports; 3: attribute types;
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


def _callers_of_moved(store: GraphStore, parsed: list[ParsedFile], touched: set[str],
                         path_modules: dict[str, str]) -> set[str]:
    """Files with an edge to a definition the touched files no longer define, or to one
    they define now that was outside the map when the edge was made: code that imported a
    module before it was written stayed unlinked until it was edited itself."""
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
    for chunk in _chunks(sorted(now - before), 400):
        files.update(row["file_path"] for row in store.conn.execute(
            f"SELECT DISTINCT file_path FROM edges WHERE dst IN ({','.join('?' * len(chunk))}) "
            "AND external = 1 AND file_path IS NOT NULL", chunk))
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
    # `@overload` stubs come before the function that runs: it gets the plain name.
    stubs = {id(f) for f in functions if any(d.rpartition(".")[2] == "overload" for d in f.decorators)}
    if stubs:
        written = {f.qualname for f in functions if id(f) not in stubs}
        items = ([pair for pair in items if id(pair[1]) not in stubs or pair[1].qualname not in written]
                 + [pair for pair in items if id(pair[1]) in stubs and pair[1].qualname in written])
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
        or Path(lowered).name in ("conftest.py", "tests.py")    # tests.py: Django apps
        or lowered.endswith(("_test.py", "_test.go"))
        or (Path(lowered).suffix in TYPED_EXTENSIONS and _is_typed_test(rel_path))
        # .spec.tsx, .test.jsx, .test.mjs …: React projects keep tests beside the code
        or bool(_JS_TEST_FILE.search(lowered))
    )


_TYPED_TEST_FILE = re.compile(r"(?:_|-)(?:unit)?(?:test|tests|unittest|spec)$|^(?:test|spec)[_-]|^Test[A-Z]|(?:[a-z0-9])(?:Test|Tests|IT|TestCase|Spec)$")
_TYPED_TEST_DIR = re.compile(r"(?:^|[a-z._-])Tests?$|[._-]tests?$|^(?:unit|integration|e2e|functional)[_-]?tests?$|^androidTest$|^benches$", re.M)
_TEST_MARK = re.compile(r"^(?:\w+(?:\.|::))*(?:test|fact|theory|testmethod|testcase|parameterizedtest|repeatedtest|rstest|proptest|"
                        r"test_f|test_p|typed_test|boost_auto_test_case|boost_fixture_test_case)$", re.I)


def _is_typed_test(rel_path: str) -> bool:
    """FooTest.java, foo_test.cc, foo_spec.rb, src/Shop.Tests/, commonTest/."""
    parts = Path(rel_path).parts
    return bool(_TYPED_TEST_FILE.search(Path(rel_path).stem)) or any(_TYPED_TEST_DIR.search(part) for part in parts[:-1])


def _marked_test(decorators: list[str]) -> bool:
    """`#[test]`, `@Test`, `[Fact]`, gtest's `TEST(…)`: tests kept beside the code."""
    return any(_TEST_MARK.match(mark) for mark in decorators)


def _is_exported(name: str, pf: ParsedFile) -> bool:
    if pf.exports:
        return name in pf.exports or name == pf.default_export or name in pf.export_aliases.values()
    return not name.startswith("_")


__all__ = ["IndexReport", "index_repository", "content_hash"]
