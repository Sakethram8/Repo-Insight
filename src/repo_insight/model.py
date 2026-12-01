# model.py
"""Shared data model for Repo-Insight.

Two layers live here:

  Parse layer  — raw syntactic entities emitted by tree-sitter walkers
                 (FunctionDef, ClassDef, ImportRef, CallEdge, VariableRef,
                 AttrWrite, ParsedFile). Names are unresolved: exactly what the
                 source text said, nothing more.

  Graph layer  — resolved entities written to the store (Node, Edge). Every id
                 is a canonical FQN, and every edge endpoint is either a known
                 node id or an external marker.

Nothing in this module touches I/O, the store, or tree-sitter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Parse layer
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class FunctionDef:
    name: str
    file_path: str
    start_line: int
    end_line: int
    docstring: Optional[str]
    is_method: bool
    class_name: Optional[str]              # immediate enclosing class
    qualname: str = ""                     # "Outer.Inner.method" (Python __qualname__ style)
    params: list[str] = field(default_factory=list)
    param_types: dict[str, str] = field(default_factory=dict)   # param name → annotation text
    decorators: list[str] = field(default_factory=list)
    return_annotation: Optional[str] = None
    raises: list[str] = field(default_factory=list)             # exception names from raise stmts
    is_async: bool = False


@dataclass(slots=True)
class ClassDef:
    name: str
    file_path: str
    start_line: int
    end_line: int
    docstring: Optional[str]
    qualname: str = ""                     # "Outer.Inner" for nested classes
    bases: list[str] = field(default_factory=list)
    # TypeScript declarations that are not plain classes say what they are here:
    # "interface", "enum", "type" (an alias) or "abstract".
    decorators: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ImportRef:
    file_path: str
    module: str                            # absolute module path after relative resolution
    alias: Optional[str]                   # as-alias for the imported name or module
    imported_name: Optional[str] = None    # name FROM module; None for plain `import X`
    reexport: bool = False                 # JS `export {a} from 'm'` / `export * from 'm'`
    scope: Optional[str] = None            # qualname of the function it sits in; None at module level


@dataclass(slots=True)
class FlowContext:
    """Where a call, write, raise or return sits inside its function's logic.

    Recorded at parse time from the enclosing syntax, never evaluated: *guard*
    is source text, and blocks are listed outermost first.
    """

    guard: Optional[str] = None            # "not cached and user is None"; None = unconditional
    blocks: list[str] = field(default_factory=list)   # loop | try | handler | finally | with
    handler: Optional[str] = None          # the caught type, inside an except/catch
    is_await: bool = False
    deferred: bool = False                 # inside a lambda or callback: may not run here

    @property
    def conditional(self) -> bool:
        """May not run every time the function does."""
        return bool(self.guard or self.deferred
                    or "loop" in self.blocks or "handler" in self.blocks)


@dataclass(slots=True)
class CallEdge:
    caller_qualname: str                   # "ClassName.method", "func", or "<module>"
    callee_expr: str                       # "self.connect", "os.path.join", "helper"
    file_path: str
    line: int
    column: int = 0                        # column of the method name, not the object
    flow: FlowContext = field(default_factory=FlowContext)


@dataclass(slots=True)
class VariableRef:
    """A non-call reference to an identifier inside a function body.

    Detects cross-module value reads (`from config import DB_URL` then using
    DB_URL). Filtered against the symbol table during resolution; only
    cross-module reads survive to become READS edges.
    """

    user_qualname: str
    name: str                              # "DATABASE_URL" or "config.DATABASE_URL"
    file_path: str
    line: int


@dataclass(slots=True)
class AttrWrite:
    """An assignment to an attribute of an imported name: `config.DEBUG = True`.

    The write target is what makes this a data-flow signal rather than a read:
    it tells us a function mutates state owned by another module.
    """

    writer_qualname: str
    target: str                            # "config.DEBUG"
    file_path: str
    line: int
    column: int = 0
    flow: FlowContext = field(default_factory=FlowContext)


@dataclass(slots=True)
class ExitSite:
    """A `raise`/`throw`, or a `return` that only happens under some condition."""

    owner_qualname: str
    kind: str                              # RAISES | RETURNS_EARLY
    target: str                            # exception name, or the returned expression
    file_path: str
    line: int
    column: int = 0
    flow: FlowContext = field(default_factory=FlowContext)


@dataclass(slots=True)
class ParsedFile:
    file_path: str
    language: str = "python"
    functions: list[FunctionDef] = field(default_factory=list)
    classes: list[ClassDef] = field(default_factory=list)
    imports: list[ImportRef] = field(default_factory=list)
    calls: list[CallEdge] = field(default_factory=list)
    variable_refs: list[VariableRef] = field(default_factory=list)
    attr_writes: list[AttrWrite] = field(default_factory=list)
    # `self.query = query or sql.Query(model)` in a method: (method qualname, "query",
    # "sql.Query"). What an attribute holds, so `obj.query.add_ordering()` can be
    # linked to Query.add_ordering. Only constructor-looking calls (CapWords) count.
    attr_types: list[tuple[str, str, str]] = field(default_factory=list)
    exits: list[ExitSite] = field(default_factory=list)
    exports: list[str] = field(default_factory=list)          # names in __all__ / JS exports
    default_export: Optional[str] = None                      # JS: the local name `export default` gives
    top_level_aliases: list[tuple[str, str]] = field(default_factory=list)
    docstring: Optional[str] = None                           # the module's own
    parse_error: Optional[str] = None
    # Fields declared with a type: (type qualname, field, type as written). Go's struct
    # fields, so `h.repo.Find()` can be followed to the type the field holds.
    field_types: list[tuple[str, str, str]] = field(default_factory=list)
    package: Optional[str] = None                             # Go: the `package` clause


# ---------------------------------------------------------------------------
# Graph layer
# ---------------------------------------------------------------------------

NODE_KINDS = ("repo", "directory", "module", "class", "function")

EDGE_KINDS = (
    "CALLS",        # function → function/class     control flow
    "REFERS",       # function/module → function/class   used as a value, not called (callbacks, views)
    "INHERITS",     # class    → class
    "IMPORTS",      # module   → module
    "READS",        # function → module/value       data flow in
    "MUTATES",      # function → module/value       data flow out
    "RETURNS",      # function → class              data flow out
    "ACCEPTS",      # function → class              data flow in
    "RAISES",       # function → class
    "CONTAINS",     # repo → directory → module → class → function   containment
    "DEPENDS_ON",   # directory → directory          imports/calls crossing the boundary, weighted
)

# Edges whose meaning is "a value moves across this boundary".
DATAFLOW_EDGE_KINDS = ("READS", "MUTATES", "RETURNS", "ACCEPTS", "RAISES")


@dataclass(slots=True)
class Node:
    id: str                                # canonical FQN, "dir:<path>", or "<repo>"
    kind: str                              # repo | directory | module | class | function
    name: str
    file_path: str                         # a directory's own path, for directory nodes
    language: str = "python"
    qualname: str = ""
    module: str = ""
    parent: Optional[str] = None           # enclosing class, module, directory or repo
    start_line: int = 0
    end_line: int = 0
    params: list[str] = field(default_factory=list)
    param_types: dict[str, str] = field(default_factory=dict)
    return_type: Optional[str] = None
    docstring: Optional[str] = None
    decorators: list[str] = field(default_factory=list)
    raises: list[str] = field(default_factory=list)
    bases: list[str] = field(default_factory=list)
    is_method: bool = False
    is_async: bool = False
    is_exported: bool = True
    is_test: bool = False
    body_hash: str = ""                    # hash of the source slice; invalidates summaries
    fingerprint: str = ""
    summary: Optional[str] = None
    summary_source: Optional[str] = None   # llm | agent | docstring | heuristic
    summary_model: Optional[str] = None
    summary_body_hash: Optional[str] = None
    summary_stale: bool = False            # kept, though some of what it describes changed
    summary_basis: Optional[str] = None    # JSON {child id: summary hash} when a roll-up was written
    flow_summary: Optional[str] = None     # "checks cache → on miss: query → returns Session"
    flow_source: Optional[str] = None      # heuristic | llm | agent
    flow_body_hash: Optional[str] = None
    fan_in: int = 0
    fan_out: int = 0
    depth: int = 0                         # hops below the repo node
    child_count: int = 0                   # CONTAINS children

    def signature(self) -> str:
        if self.kind == "class" and self.language == "typescript" and self.decorators \
                and self.decorators[0] in TS_DECLARATIONS:
            return f"{self.decorators[0]} {self.name}"
        if self.kind != "function":
            return self.name
        ret = f" -> {self.return_type}" if self.return_type else ""
        return f"{self.name}({', '.join(self.params)}){ret}"


TS_DECLARATIONS = ("interface", "enum", "type", "abstract")


@dataclass(slots=True)
class Edge:
    src: str
    dst: str
    kind: str
    file_path: str = ""
    line: int = 0
    count: int = 1
    resolved: bool = True                  # False → dst is a best-effort guess
    external: bool = False                 # dst lives outside the indexed repo
    detail: Optional[str] = None           # e.g. the value name behind a READS edge
    summary: Optional[str] = None
    summary_source: Optional[str] = None
    # Logic flow, aggregated over this edge's sites (see FlowSite):
    first_seq: Optional[int] = None        # earliest position among the caller's sites
    conditional: bool = False              # every site is guarded, looped, handled or deferred
    in_loop: bool = False
    in_handler: bool = False
    observed: bool = False                 # seen running (repo-insight observe)
    static: bool = True                    # False: known only from running, not from the code

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.src, self.dst, self.kind)

    @property
    def origin(self) -> str:
        """How the map knows this link: "code" (the source says so), "inferred"
        (a best-effort guess, e.g. from an attribute's name), or "observed" (seen
        running, nowhere in the code's text)."""
        if not self.static:
            return "observed"
        if self.kind == "REFERS" and not self.observed:
            return "inferred"                  # used as a value: maybe called, maybe not
        if not self.resolved and not self.external:
            return "inferred"
        return "code"


@dataclass(slots=True)
class FlowSite:
    """One call, write, raise or early return inside a function, in source order.

    Edges merge every call from A to B; sites keep each one, with its guard.
    """

    src: str                               # the enclosing function
    dst: str                               # callee, mutated module, exception, or returned expression
    kind: str                              # CALLS | MUTATES | RAISES | RETURNS_EARLY
    file_path: str
    line: int
    column: int = 0
    seq: int = 0                           # source order among src's sites, from 0
    guard: Optional[str] = None
    blocks: list[str] = field(default_factory=list)
    handler: Optional[str] = None
    is_await: bool = False
    deferred: bool = False
    resolved: bool = True                  # False: dst is the raw source text
    detail: Optional[str] = None           # the value name behind a MUTATES site

    @property
    def conditional(self) -> bool:
        return bool(self.guard or self.deferred
                    or "loop" in self.blocks or "handler" in self.blocks)
