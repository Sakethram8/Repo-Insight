# parse/typed/base.py
"""The walk every reader shares: scopes, declarations, calls, and what each value is."""
from __future__ import annotations

import hashlib
import re
from typing import Optional

from ...model import CallEdge, ClassDef, FunctionDef, ImportRef, ParsedFile, TypedFacts

UNKNOWN = ("?",)
LITERAL = ("!",)
MAX_STEPS = 14                 # a longer chain of calls is not followed
MAX_DEPTH = 150                # deeper syntax is put aside and read afterwards (generated tables, long sums)
MANY = 99
_DOC_EDGE = re.compile(r"^\s*(?:/\*\*?!?|\*/|\*(?!/)|//[/!]?|#+|)\s?|\*/\s*$")
_XML = re.compile(r"</?(?:summary|remarks|para|c|param[^>]*|returns)>")


def text(node) -> str:
    return node.text.decode("utf-8", "replace") if node is not None else ""


def line(node) -> int:
    return node.start_point[0] + 1


def flat(node) -> str:
    """The text of a type or a name, on one line."""
    return " ".join(text(node).split())


def child(node, *types):
    return next((c for c in node.named_children if c.type in types), None) if node is not None else None


def children(node, *types) -> list:
    return [c for c in node.named_children if c.type in types] if node is not None else []


class Reader:
    """Subclasses fill `walkers` (node type → method name) and `values` (node type → method name)."""
    walkers: dict[str, str] = {}
    values: dict[str, str] = {}
    blocks: frozenset[str] = frozenset()               # node types that open a scope for variables
    comments = ("comment", "line_comment", "block_comment", "documentation_comment", "multiline_comment")
    literals: frozenset[str] = frozenset({
        "string_literal", "number_literal", "string", "integer", "float", "null", "true", "false", "integer_literal",
        "float_literal", "boolean_literal", "char_literal", "null_literal", "decimal_integer_literal", "character_literal",
        "raw_string_literal", "encapsed_string", "line_string_literal", "real_literal", "boolean", "concatenated_string",
        "interpolated_string_expression", "multiline_string_literal", "multi_line_string_literal", "nil", "decimal_floating_point_literal"})

    def __init__(self, source: bytes, rel_path: str, parser, language: str, bodies: bool = True):
        self.source, self.rel, self.parser, self.bodies = source, rel_path, parser, bodies
        self.out = ParsedFile(file_path=rel_path, language=language, typed=TypedFacts())
        self.facts = self.out.typed
        self.types: list[str] = []                     # the types around the walk, outermost first
        self.space: list[str] = []
        self.caller = "<module>"
        self.env: list[dict[str, tuple]] = [{}]
        self.depth = 0
        self.later: list[tuple] = []

    # -- driving -------------------------------------------------------------------------

    def tree(self):
        return self.parser.parse(self.source)

    def read(self) -> ParsedFile:
        tree = self.tree()
        self.top(tree.root_node)
        while self.later:
            node, self.types, self.space, self.caller, self.env = self.later.pop()
            self.walk_children(node)
        self.facts.space = self.facts.space or ""
        self.facts.digest = self.digest()
        return self.out

    def top(self, root) -> None:
        self.walk_children(root)

    def walk(self, node) -> None:
        name = self.walkers.get(node.type)
        if name is not None:
            getattr(self, name)(node)
        else:
            self.walk_children(node)

    def walk_children(self, node) -> None:
        if self.depth >= MAX_DEPTH:
            self.later.append((node, list(self.types), list(self.space), self.caller, [dict(e) for e in self.env]))
            return
        self.depth += 1
        opens = node.type in self.blocks
        if opens:
            self.env.append({})
        for one in node.named_children:
            self.walk(one)
        if opens:
            self.env.pop()
        self.depth -= 1

    def digest(self) -> str:
        """Everything other files' links can rest on; a changed body leaves it as it was."""
        facts, seen = self.facts, []
        for fn in self.out.functions:
            seen.append((fn.qualname, tuple(fn.param_types.items()), fn.return_annotation, tuple(fn.decorators),
                         facts.returns.get((fn.qualname, fn.start_line)), facts.arity.get((fn.qualname, fn.start_line)),
                         facts.spaces.get((fn.qualname, fn.start_line))))
        for cls in self.out.classes:
            seen.append((cls.qualname, tuple(cls.bases), tuple(cls.decorators), facts.spaces.get((cls.qualname, cls.start_line))))
        seen.append((facts.space, tuple(facts.fields), tuple(facts.bases_added), tuple(facts.typedefs.items()),
                     tuple(facts.includes), tuple((c, n) for _, c, n, _ in facts.stored), tuple(facts.globals_.items()),
                     tuple(facts.renames.items()), tuple(facts.fills)))
        return hashlib.sha1(repr(seen).encode()).hexdigest()[:16]

    # -- names and scopes ----------------------------------------------------------------

    def bind(self, name: str, chain: tuple) -> None:
        if name and name != "_":
            self.env[-1][name] = chain if len(chain) <= MAX_STEPS else UNKNOWN

    def lookup(self, name: str) -> Optional[tuple]:
        for scope in reversed(self.env):
            if name in scope:
                return scope[name]
        return None

    def typed(self, node) -> tuple:
        return (":" + flat(node),) if node is not None else UNKNOWN

    def value(self, node, depth: int = 0) -> tuple:
        """The chain of an expression."""
        if node is None or depth > MAX_STEPS:
            return UNKNOWN
        if node.type in self.literals:
            return LITERAL
        name = self.values.get(node.type)
        chain = getattr(self, name)(node, depth + 1) if name else UNKNOWN
        return chain if len(chain) <= MAX_STEPS else UNKNOWN

    def v_name(self, node, depth) -> tuple:
        name = text(node)
        known = self.lookup(name)
        return known if known is not None else (name,)

    def v_inner(self, node, depth) -> tuple:
        """Parentheses, `*p`, `&x`: the value inside."""
        return self.value(node.named_children[-1] if node.named_children else None, depth)

    def v_held(self, node, depth) -> tuple:
        """`x?`, `await x`: what it holds."""
        return self.value(node.named_children[-1] if node.named_children else None, depth) + ("~",)

    def v_this(self, node, depth) -> tuple:
        return ("this",)

    def v_super(self, node, depth) -> tuple:
        return ("super",)

    @staticmethod
    def called(chain: tuple) -> tuple:
        """The value a call of *chain* gives."""
        if chain in (UNKNOWN, LITERAL) or chain[-1].endswith("()") or chain[-1].startswith(":") or chain[-1] in ("[]", "~"):
            return UNKNOWN
        return chain[:-1] + (chain[-1] + "()",)

    # -- declarations --------------------------------------------------------------------

    def doc(self, node) -> Optional[str]:
        """The comment directly above a declaration."""
        while node.parent is not None and node.parent.type in ("template_declaration", "export_declaration"):
            node = node.parent
        lines: list[str] = []
        prev, end = node.prev_sibling, node.start_point[0]
        while prev is not None:
            if prev.type in ("attribute_item", "attribute_list", "attribute"):
                end, prev = prev.start_point[0], prev.prev_sibling
                continue
            last = prev.end_point[0] - (1 if prev.end_point[1] == 0 and prev.end_point[0] > prev.start_point[0] else 0)
            if prev.type not in self.comments or last < end - 1 or (last == end and prev.start_point[0] == end):
                break
            if prev.prev_sibling is not None and prev.prev_sibling.end_point[0] == prev.start_point[0] \
                    and prev.prev_sibling.type not in self.comments and prev.start_point[1] > 0 \
                    and prev.prev_sibling.end_point[1] > 0:
                break                                  # `int a;  // about a`
            lines[:0] = [_XML.sub("", _DOC_EDGE.sub("", one)).strip() for one in text(prev).splitlines()]
            end, prev = prev.start_point[0], prev.prev_sibling
        said = "\n".join(one for one in lines).strip()
        return said if any(ch.isalpha() for ch in said) else None

    def qualified(self, name: str) -> str:
        return ".".join([*self.types, name])

    def note_space(self, qualname: str, at: int) -> None:
        space = ".".join(self.space)
        if space and space != self.facts.space:
            self.facts.spaces[(qualname, at)] = space

    def open_type(self, node, name: str, kind: str, bases=(), body=None, decorators=(), whole=None) -> None:
        """A class, struct, interface …; then what is in it."""
        whole = whole or node
        if self.caller != "<module>":                  # a type inside a function: its own, by name
            body_only = body is not None
            if not body_only:
                return
        qualname = self.qualified(name)
        self.out.classes.append(ClassDef(
            name=name, file_path=self.rel, start_line=line(whole), end_line=whole.end_point[0] + 1,
            docstring=self.doc(whole), qualname=qualname, bases=[b for b in bases if b], decorators=[kind, *decorators]))
        self.note_space(qualname, line(whole))
        if body is not None:
            self.inside_type(name, body)

    def inside_type(self, name: str, body) -> None:
        self.types.append(name)
        caller, env, self.caller, self.env = self.caller, self.env, "<module>", [{}]
        self.walk_children(body)
        self.caller, self.env = caller, env
        self.types.pop()

    def add_field(self, name: str, chain: tuple, type_node=None) -> None:
        if not self.types or not name:
            return
        owner = ".".join(self.types)
        self.facts.fields.append((owner, name, chain))
        if type_node is not None:
            self.facts.uses.append((owner, flat(type_node), line(type_node)))

    def function(self, node, name: str, params: list[tuple], returns: Optional[str] = None, body=None,
                 decorators=(), owner: Optional[str] = None, arity: Optional[tuple[int, int]] = None,
                 result: Optional[tuple] = None, whole=None, scope: Optional[dict] = None) -> None:
        """A function: *params* are (name, type node or None, has a default). *owner* is the type
        it belongs to when that is not the one around it (`impl T`, `void T::f()`)."""
        whole = whole or node
        if self.caller != "<module>" and not self.types:
            self.nested(name, params, body)
            return
        if self.caller != "<module>":
            self.nested(name, params, body)
            return
        around = owner if owner is not None else ".".join(self.types)
        qualname = f"{around}.{name}" if around else name
        at = line(whole)
        self.out.functions.append(FunctionDef(
            name=name, file_path=self.rel, start_line=at, end_line=whole.end_point[0] + 1, docstring=self.doc(whole),
            is_method=bool(around), class_name=around or None, qualname=qualname, params=[p[0] for p in params],
            param_types={p[0]: flat(p[1]) for p in params if p[0] and p[1] is not None}, decorators=list(decorators),
            return_annotation=returns or None))
        self.note_space(qualname, at)
        needed = sum(1 for p in params if not p[2])
        self.facts.arity[(qualname, at)] = arity or (needed, len(params))
        if result is not None and result != UNKNOWN:
            self.facts.returns[(qualname, at)] = result
        if body is None or not (self.bodies or self.reads_bodies):
            return
        env, self.env = self.env, [dict(scope or {}), {}]
        types = self.types
        if owner is not None:
            self.types = owner.split(".") if owner else []
        self.caller = qualname
        for name_, kind, _ in params:
            self.bind(name_, self.typed(kind))
        self.in_body(node, body)
        self.caller, self.env, self.types = "<module>", env, types

    reads_bodies = False                               # fields are declared inside methods (Ruby, PHP)

    def in_body(self, node, body) -> None:
        self.walk(body)

    def nested(self, name: str, params: list[tuple], body) -> None:
        """A function in a function: its calls count as the outer one's, its name is local."""
        self.bind(name, UNKNOWN)
        self.env.append({p[0]: self.typed(p[1]) for p in params if p[0]})
        if body is not None:
            self.walk(body)
        self.env.pop()

    shift = 0                                          # rows to add, reading a macro's words apart from the file

    # -- calls and uses ------------------------------------------------------------------

    def call(self, node, chain: tuple, arguments: int, shown: str, at=None) -> None:
        """One call. *chain* ends with the function's own step."""
        if not self.bodies and not self.types and self.caller != "<module>":
            return
        at = at or node
        shown = "".join(shown.split()).replace("::", ".").replace("->", ".").replace("?.", ".").replace("\\", ".")[:120]
        if not shown.strip("."):
            return
        where = self.caller
        if where == "<module>" and self.types:
            where = ".".join(self.types)               # a field's initializer: the type's own
        edge = CallEdge(caller_qualname=where, callee_expr=shown.strip("."), file_path=self.rel, line=line(at) + self.shift,
                        column=at.start_point[1], chain=chain)
        self.facts.arguments[(edge.line, edge.column, edge.callee_expr)] = arguments
        self.out.calls.append(edge)

    def refer(self, node, chain: tuple) -> None:
        if chain[0] not in ("?", "!") and not chain[0].startswith(":"):
            where = self.caller if self.caller != "<module>" else ".".join(self.types) or "<module>"
            self.facts.refs.append((where, chain, line(node) + self.shift))

    def use(self, node) -> None:
        """A type named inside a function."""
        if node is not None and self.caller != "<module>":
            self.facts.uses.append((self.caller, flat(node), line(node) + self.shift))

    def imported(self, module: str, name: Optional[str] = None, alias: Optional[str] = None) -> None:
        self.out.imports.append(ImportRef(file_path=self.rel, module=module, alias=alias, imported_name=name))

    def hand_on(self, nodes, types=("identifier",)) -> None:
        """Plain names given as arguments or stored: perhaps functions."""
        for one in nodes:
            if one.type in types and self.lookup(text(one)) is None:
                self.refer(one, (text(one),))
