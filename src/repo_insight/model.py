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


@dataclass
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


@dataclass
class ClassDef:
    name: str
    file_path: str
    start_line: int
    end_line: int
    docstring: Optional[str]
    qualname: str = ""                     # "Outer.Inner" for nested classes
    bases: list[str] = field(default_factory=list)


@dataclass
class ImportRef:
    file_path: str
    module: str                            # absolute module path after relative resolution
    alias: Optional[str]                   # as-alias for the imported name or module
    imported_name: Optional[str] = None    # name FROM module; None for plain `import X`


@dataclass
class CallEdge:
    caller_qualname: str                   # "ClassName.method", "func", or "<module>"
    callee_expr: str                       # "self.connect", "os.path.join", "helper"
    file_path: str
    line: int
    column: int = 0                        # column of the method name, not the object


@dataclass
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


@dataclass
class AttrWrite:
    """An assignment to an attribute of an imported name: `config.DEBUG = True`.

    The write target is what makes this a data-flow signal rather than a read:
    it tells us a function mutates state owned by another module.
    """

    writer_qualname: str
    target: str                            # "config.DEBUG"
    file_path: str
    line: int


@dataclass
class ParsedFile:
    file_path: str
    language: str = "python"
    functions: list[FunctionDef] = field(default_factory=list)
    classes: list[ClassDef] = field(default_factory=list)
    imports: list[ImportRef] = field(default_factory=list)
    calls: list[CallEdge] = field(default_factory=list)
    variable_refs: list[VariableRef] = field(default_factory=list)
    attr_writes: list[AttrWrite] = field(default_factory=list)
    exports: list[str] = field(default_factory=list)          # names in __all__ / JS exports
    top_level_aliases: list[tuple[str, str]] = field(default_factory=list)
    parse_error: Optional[str] = None


# ---------------------------------------------------------------------------
# Graph layer
# ---------------------------------------------------------------------------

NODE_KINDS = ("module", "class", "function")

EDGE_KINDS = (
    "CALLS",        # function → function/class     control flow
    "INHERITS",     # class    → class
    "IMPORTS",      # module   → module
    "READS",        # function → module/value       data flow in
    "MUTATES",      # function → module/value       data flow out
    "RETURNS",      # function → class              data flow out
    "ACCEPTS",      # function → class              data flow in
    "RAISES",       # function → class
    "CONTAINS",     # module   → class/function     containment
)

# Edges whose meaning is "a value moves across this boundary".
DATAFLOW_EDGE_KINDS = ("READS", "MUTATES", "RETURNS", "ACCEPTS", "RAISES")


@dataclass
class Node:
    id: str                                # canonical FQN — primary key
    kind: str                              # module | class | function
    name: str
    file_path: str
    language: str = "python"
    qualname: str = ""
    module: str = ""
    parent: Optional[str] = None           # enclosing class or module FQN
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
    fan_in: int = 0
    fan_out: int = 0

    def signature(self) -> str:
        if self.kind != "function":
            return self.name
        ret = f" -> {self.return_type}" if self.return_type else ""
        return f"{self.name}({', '.join(self.params)}){ret}"


@dataclass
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

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.src, self.dst, self.kind)
