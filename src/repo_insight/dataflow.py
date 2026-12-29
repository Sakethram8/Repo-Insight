# dataflow.py
"""Data-flow edges: what moves between functions and modules, not just who calls whom.

A call graph says `login` calls `query`. That is control flow. What a reader
actually needs is the value story: `login` reads DATABASE_URL from `config`,
accepts a `Credentials`, returns a `Session`, raises `AuthError`, and mutates
`cache.tokens`. Those are the edges built here.

  READS    function → module   a value defined elsewhere is read     (detail: value name)
  MUTATES  function → module   a value defined elsewhere is written  (detail: value name)
  ACCEPTS  function → class    an in-repo type flows in via a parameter
  RETURNS  function → class    an in-repo type flows out
  RAISES   function → class    an in-repo exception type escapes
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

from .model import AttrWrite, Edge, FunctionDef, ParsedFile, VariableRef
from .resolve import SymbolTable, canonicalize_fqn, enclosing_local, is_own_name

# Identifier-ish pieces of a type annotation: Optional[User], list[User],
# Promise<User>, User | None, dict[str, Session].
_TYPE_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")

# Typing constructs and primitives that are never repo classes.
_TYPE_NOISE = frozenset({
    "Optional", "Union", "List", "list", "Dict", "dict", "Set", "set", "Tuple",
    "tuple", "Sequence", "Iterable", "Iterator", "Mapping", "Any", "None",
    "int", "str", "float", "bool", "bytes", "object", "type", "Callable",
    "Awaitable", "Coroutine", "Type", "Literal", "Final", "ClassVar", "Self",
    "Promise", "Array", "Record", "Partial", "Readonly", "void", "number",
    "string", "boolean", "any", "unknown", "never", "null", "undefined",
})


def extract_type_names(annotation: Optional[str]) -> list[str]:
    """Pull candidate type names out of an annotation string."""
    if not annotation:
        return []
    names = []
    for token in _TYPE_TOKEN.findall(annotation):
        if token in _TYPE_NOISE:
            continue
        base = token.split(".")[-1]
        if base and base[0].isupper() or "." in token:
            names.append(token)
    return names


def resolve_type_name(
    name: str,
    module_fqn: str,
    table: SymbolTable,
    reexport_map: dict[str, str],
    known_fqns: set[str],
) -> Optional[str]:
    """Resolve a type name to a node id, or None if it is not in the repo."""
    head, _, tail = name.partition(".")
    resolved = table.resolve(head)
    candidate = (f"{resolved}.{tail}" if tail else resolved) if resolved else f"{module_fqn}.{name}"
    candidate = canonicalize_fqn(candidate, reexport_map)
    return candidate if candidate in known_fqns else None


def resolve_call_via_param_type(
    callee_expr: str,
    func: FunctionDef,
    module_fqn: str,
    table: SymbolTable,
    reexport_map: dict[str, str],
    known_fqns: set[str],
) -> Optional[str]:
    """Resolve `store.upsert(...)` when `store` is an annotated parameter.

    Without this, every call made through a parameter looks external, which is
    most calls in code that passes objects around — and it makes "who calls this
    method?" answer nothing for exactly the methods people care about.
    """
    head, _, tail = callee_expr.partition(".")
    if not tail or head in ("self", "cls"):
        return None
    annotation = func.param_types.get(head)
    if not annotation:
        return None
    for type_name in extract_type_names(annotation):
        owner = resolve_type_name(type_name, module_fqn, table, reexport_map, known_fqns)
        if owner and f"{owner}.{tail}" in known_fqns:
            return f"{owner}.{tail}"
    return None


def build_dataflow_edges(
    pf: ParsedFile,
    module_fqn: str,
    table: SymbolTable,
    known_fqns: set[str],
    known_modules: set[str],
    reexport_map: dict[str, str],
    function_ids: dict[str, str],
    mutations: Optional[list[tuple[str, str, str, AttrWrite]]] = None,
) -> list[Edge]:
    """Build data-flow edges for one parsed file.

    Args:
        pf:            the parsed file
        module_fqn:    this file's module FQN
        table:         its symbol table (local name → absolute FQN)
        known_fqns:    every node id known so far (repo-wide)
        known_modules: module FQNs known so far
        function_ids:  {function qualname: node id} for this file
        mutations:     if given, receives (src, module, value name, write) for
                       every write that became a MUTATES edge, before merging —
                       the per-site record logic flow needs
    """
    edges: list[Edge] = []

    edges.extend(_value_edges(pf.variable_refs, "READS", pf, table,
                              known_modules, known_fqns, function_ids,
                              reexport_map=reexport_map))
    edges.extend(_value_edges(pf.attr_writes, "MUTATES", pf, table,
                              known_modules, known_fqns, function_ids, mutations))
    edges.extend(_type_edges(pf, module_fqn, table, known_fqns, reexport_map, function_ids))
    return edges


def _owner_id(function_ids, qualname: str, line: int) -> Optional[str]:
    """The node a line belongs to: with a name defined twice, the definition holding it."""
    at = getattr(function_ids, "at", None)
    return at(qualname, line) if at else function_ids.get(qualname)


def _value_edges(
    refs: Iterable[VariableRef | AttrWrite],
    kind: str,
    pf: ParsedFile,
    table: SymbolTable,
    known_modules: set[str],
    known_fqns: set[str],
    function_ids: dict[str, str],
    resolved_refs: Optional[list] = None,
    reexport_map: Optional[dict[str, str]] = None,
) -> list[Edge]:
    """READS / MUTATES edges from raw name references.

    Only references that resolve to something *outside this module* survive; a
    function reading its own module's constant is not a flow across the map.
    """
    seen: dict[tuple[str, str, str], Edge] = {}

    for ref in refs:
        qualname = getattr(ref, "user_qualname", None) or getattr(ref, "writer_qualname", "")
        src_id = _owner_id(function_ids, qualname, ref.line)
        if src_id is None:
            continue

        raw = getattr(ref, "name", None) or getattr(ref, "target", "")
        head, _, tail = raw.partition(".")
        # `get_response = self._get_response`: a method of this class used as a value.
        if kind == "READS" and head in ("self", "cls") and tail and "." in qualname:
            method = f"{table.module_fqn}.{qualname.rsplit('.', 1)[0]}.{tail}"
            if method in known_fqns and method != src_id:
                key = (src_id, method, "REFERS")
                if key in seen:
                    seen[key].count += 1
                else:
                    seen[key] = Edge(src=src_id, dst=method, kind="REFERS",
                                     file_path=pf.file_path, line=ref.line, resolved=True)
            continue
        # `on_commit(_do_schedule)`: a function defined in an enclosing one.
        nested = enclosing_local(head, qualname, table.module_fqn, known_fqns) if kind == "READS" else None
        if nested is None and is_own_name(head, qualname, pf.bound):
            continue                               # a parameter or variable that shares a function's name
        resolved_head = nested or table.resolve(head, qualname)
        if resolved_head is None:
            continue

        # A function or class used as a value, not called: a view in urlpatterns,
        # a callback handed to a registry. How dynamic code wires itself up.
        referred = f"{resolved_head}.{tail}" if tail else resolved_head
        if reexport_map and referred not in known_fqns:
            referred = canonicalize_fqn(referred, reexport_map)   # `<Page/>`: mod.default → mod.Page
        if kind == "READS" and referred in known_fqns and referred not in known_modules:
            if referred != src_id:
                key = (src_id, referred, "REFERS")
                if key in seen:
                    seen[key].count += 1
                else:
                    seen[key] = Edge(src=src_id, dst=referred, kind="REFERS",
                                     file_path=pf.file_path, line=ref.line, resolved=True)
            continue
        # `config.DEBUG` where config is an imported module → module + value name.
        if tail and resolved_head in known_modules:
            target, value_name = resolved_head, tail
        # `from config import DEBUG` then bare `DEBUG` → owning module + value name.
        elif not tail and resolved_head not in known_fqns:
            owner, _, value_name = resolved_head.rpartition(".")
            if owner not in known_modules:
                continue
            target = owner
        # A direct reference to a known class/function is a call-graph concern.
        else:
            continue

        if target == table.module_fqn or not value_name:
            continue
        if resolved_refs is not None:
            resolved_refs.append((src_id, target, value_name, ref))

        key = (src_id, target, value_name)
        if key in seen:
            seen[key].count += 1
            continue
        seen[key] = Edge(
            src=src_id, dst=target, kind=kind, file_path=pf.file_path,
            line=ref.line, detail=value_name, resolved=True,
        )

    return _merge_by_key(seen.values())


def _type_edges(
    pf: ParsedFile,
    module_fqn: str,
    table: SymbolTable,
    known_fqns: set[str],
    reexport_map: dict[str, str],
    function_ids: dict[str, str],
) -> list[Edge]:
    """ACCEPTS / RETURNS / RAISES edges from annotations and raise statements."""
    edges: list[Edge] = []

    def resolve_type(name: str) -> Optional[str]:
        return resolve_type_name(name, module_fqn, table, reexport_map, known_fqns)

    for func in pf.functions:
        src_id = _owner_id(function_ids, func.qualname, func.start_line)
        if src_id is None:
            continue

        for param, annotation in func.param_types.items():
            for type_name in extract_type_names(annotation):
                target = resolve_type(type_name)
                if target and target != src_id:
                    edges.append(Edge(src=src_id, dst=target, kind="ACCEPTS",
                                      file_path=pf.file_path, line=func.start_line,
                                      detail=param))

        for type_name in extract_type_names(func.return_annotation):
            target = resolve_type(type_name)
            if target and target != src_id:
                edges.append(Edge(src=src_id, dst=target, kind="RETURNS",
                                  file_path=pf.file_path, line=func.start_line))

        for exc in func.raises:
            target = resolve_type(exc)
            if target and target != src_id:
                edges.append(Edge(src=src_id, dst=target, kind="RAISES",
                                  file_path=pf.file_path, line=func.start_line,
                                  detail=exc))

    return _merge_by_key({(e.src, e.dst, e.kind): e for e in edges}.values())


def _merge_by_key(edges: Iterable[Edge]) -> list[Edge]:
    """Collapse duplicate (src, dst, kind) edges, summing their counts."""
    merged: dict[tuple[str, str, str], Edge] = {}
    for edge in edges:
        existing = merged.get(edge.key)
        if existing is None:
            merged[edge.key] = edge
        else:
            existing.count += edge.count
            if edge.detail and edge.detail not in (existing.detail or ""):
                existing.detail = f"{existing.detail}, {edge.detail}" if existing.detail else edge.detail
    return list(merged.values())
