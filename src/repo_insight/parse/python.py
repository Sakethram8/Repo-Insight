# parse/python.py
"""Python source → parse-layer entities, via tree-sitter.

Ported from the v1 parser (which this project's test suite already covers),
with three additions the data-flow layer needs:

  * param_types  — annotation text per parameter, for ACCEPTS edges
  * is_async     — async def detection
  * attr_writes  — `config.DEBUG = True`, for MUTATES edges

Everything here is pure: no store, no I/O beyond the bytes handed in.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import tree_sitter_python as tspython
from tree_sitter import Language

from ..model import (
    AttrWrite, CallEdge, ClassDef, ExitSite, FlowContext, FunctionDef, ImportRef, ParsedFile,
    VariableRef,
)
from . import bound
from .flow import ContextBuilder, clean, negate, same_node
from .py_values import CLASS_LIKE, OTHER, assigned, chains_of, narrowed

logger = logging.getLogger(__name__)

PY_LANGUAGE = Language(tspython.language())

def _extract_docstring(node) -> Optional[str]:
    body = node.child_by_field_name("body")
    if body is None:
        return None
    return _leading_string(body.children)


def _leading_string(children) -> Optional[str]:
    """The docstring among a body's statements: a string that comes first."""
    for child in children:
        if child.type in ("newline", "indent", "dedent", "comment"):
            continue
        if child.type == "expression_statement":
            string_node = child.children[0] if child.children else None
            if string_node and string_node.type == "string":
                raw = string_node.text.decode("utf-8")
                raw = raw.lstrip("rRuUbBfF")           # r"""…""" is still a docstring
                for delim in ('"""', "'''"):
                    if raw.startswith(delim) and raw.endswith(delim):
                        raw = raw[3:-3]
                        break
                else:
                    if raw.startswith('"') and raw.endswith('"'):
                        raw = raw[1:-1]
                    elif raw.startswith("'") and raw.endswith("'"):
                        raw = raw[1:-1]
                return raw.strip()
            break
        else:
            break
    return None


def _resolve_callee_expr(call_node) -> Optional[tuple[str, int]]:
    """Return (full_callee_expression, column_of_method_name) or None.

    For attribute calls (obj.method), column points to 'method', not 'obj',
    because jedi.goto() at the method name resolves the definition correctly.

    Examples:
        foo()           → ("foo",       col_of_f)
        self.connect()  → ("self.connect", col_of_connect)
        os.path.join()  → ("os.path.join", col_of_join)
        obj.run()       → ("obj.run",   col_of_run)
    """
    func = call_node.child_by_field_name("function")
    if func is None:
        return None

    if func.type == "identifier":
        return func.text.decode("utf-8"), func.start_point[1]

    elif func.type == "attribute":
        obj = func.child_by_field_name("object")
        attr = func.child_by_field_name("attribute")
        if obj and attr:
            obj_text = obj.text.decode("utf-8")
            attr_text = attr.text.decode("utf-8")
            # Column points to the attribute (method name), not the object
            return f"{obj_text}.{attr_text}", attr.start_point[1]

    elif func.type == "subscript" and (made := func.child_by_field_name("value")) is not None \
            and made.type in ("identifier", "attribute") and CLASS_LIKE.search(made.text.decode("utf-8")):
        return "".join(func.text.decode("utf-8").split())[:120], func.start_point[1]      # Adapter[int](…)

    return None


def _extract_import_refs(node, rel_path: str) -> list[ImportRef]:
    """Extract ImportRef objects from import_statement or import_from_statement.

    Emits one ImportRef per bound name so the resolver can build exact mappings:
      from os.path import join, exists  → [ImportRef(os.path, None, join),
                                           ImportRef(os.path, None, exists)]
      import numpy as np                → [ImportRef(numpy, np, None)]
      from . import utils               → [ImportRef(pkg.utils, None, None)] (after resolution)
    """
    refs = []

    if node.type == "import_statement":
        for child in node.children:
            if child.type == "dotted_name":
                module = child.text.decode("utf-8")
                module = _resolve_relative_import(module, rel_path)
                refs.append(ImportRef(file_path=rel_path, module=module, alias=None, imported_name=None))
            elif child.type == "aliased_import":
                name_node = child.child_by_field_name("name")
                alias_node = child.child_by_field_name("alias")
                if name_node:
                    module = name_node.text.decode("utf-8")
                    module = _resolve_relative_import(module, rel_path)
                    alias = alias_node.text.decode("utf-8") if alias_node else None
                    refs.append(ImportRef(file_path=rel_path, module=module, alias=alias, imported_name=None))

    elif node.type == "import_from_statement":
        module_node = node.child_by_field_name("module_name")
        if module_node:
            raw_module = module_node.text.decode("utf-8")
        else:
            raw_module = None
            for child in node.children:
                if child.type in ("dotted_name", "relative_import"):
                    raw_module = child.text.decode("utf-8")
                    break
        if raw_module is None:
            return refs

        module = _resolve_relative_import(raw_module, rel_path)

        # Collect all imported names (handles multiple names and aliases)
        for child in node.children:
            if child.type == "wildcard_import":
                # from X import *
                refs.append(ImportRef(file_path=rel_path, module=module, alias=None, imported_name="*"))
                return refs

            elif child.type == "dotted_name" and child != module_node:
                # from X import Name  (plain name)
                imported_name = child.text.decode("utf-8")
                refs.append(ImportRef(file_path=rel_path, module=module, alias=None, imported_name=imported_name))

            elif child.type == "aliased_import":
                # from X import Name as Alias
                name_node = child.child_by_field_name("name")
                alias_node = child.child_by_field_name("alias")
                if name_node:
                    imported_name = name_node.text.decode("utf-8")
                    alias = alias_node.text.decode("utf-8") if alias_node else None
                    refs.append(ImportRef(file_path=rel_path, module=module, alias=alias, imported_name=imported_name))

    return refs


def _resolve_relative_import(module: str, source_file_path: str) -> str:
    if not module.startswith("."):
        return module
    level = len(module) - len(module.lstrip("."))
    rel_part = module.lstrip(".")
    parts = source_file_path.replace("\\", "/").replace(".py", "").split("/")
    base_parts = parts[:-level] if level <= len(parts) else []
    base = ".".join(p for p in base_parts if p and p != ".")
    if rel_part:
        return f"{base}.{rel_part}" if base else rel_part
    return base if base else "."


# ---------------------------------------------------------------------------
# Logic flow: where a site sits inside its function
# ---------------------------------------------------------------------------

MAX_CLIMB = 300          # no real function nests its logic deeper than this
_LOOPS = ("for_statement", "while_statement")
_COMPREHENSIONS = ("list_comprehension", "set_comprehension",
                   "dictionary_comprehension", "generator_expression")


def _flow_context(site, ancestors) -> FlowContext:
    """Collect the guards and blocks between *site* and its function.

    *ancestors* is the chain the walker carried down, innermost first, as nested
    pairs `(node, rest)`. Asking tree-sitter for `node.parent` instead costs a
    walk from the root each time, which is cubic on deeply nested code.
    """
    ctx = ContextBuilder()
    ctx.is_await = ancestors is not None and ancestors[0].type == "await"
    child, chain, climbed = site, ancestors, 0
    while chain is not None and climbed < MAX_CLIMB:
        node, chain = chain
        climbed += 1
        kind = node.type
        if kind in ("function_definition", "class_definition", "module"):
            break
        if kind == "lambda":
            ctx.deferred = True
        elif kind == "if_statement":
            condition = node.child_by_field_name("condition")
            if same_node(child, node.child_by_field_name("consequence")):
                ctx.guard(_text(condition))
            elif child.type in ("elif_clause", "else_clause"):
                # Reached through an elif/else: every earlier condition was false.
                earlier = [_text(condition)] + [
                    _text(clause.child_by_field_name("condition"))
                    for clause in node.children
                    if clause.type == "elif_clause" and clause.start_byte < child.start_byte
                ]
                ctx.guard(*[negate(c) for c in earlier])
        elif kind == "elif_clause":
            if same_node(child, node.child_by_field_name("consequence")):
                ctx.guard(_text(node.child_by_field_name("condition")))
        elif kind == "conditional_expression":
            parts = node.named_children          # value, condition, alternative
            if len(parts) == 3:
                if same_node(child, parts[0]):
                    ctx.guard(_text(parts[1]))
                elif same_node(child, parts[2]):
                    ctx.guard(negate(_text(parts[1])))
        elif kind == "boolean_operator":
            if same_node(child, node.child_by_field_name("right")):
                left = _text(node.child_by_field_name("left"))
                operator = _text(node.child_by_field_name("operator"))
                ctx.guard(left if operator == "and" else negate(left))
        elif kind in _LOOPS or kind in _COMPREHENSIONS:
            if same_node(child, node.child_by_field_name("body")):
                ctx.block("loop")
        elif kind == "try_statement":
            if same_node(child, node.child_by_field_name("body")):
                ctx.block("try")
        elif kind == "except_clause":
            caught = next((c for c in node.named_children if c.type != "block"), None)
            if caught is not None and caught.type == "as_pattern" and caught.named_children:
                caught = caught.named_children[0]
            ctx.caught(_text(caught) if caught is not None else None)
        elif kind == "finally_clause":
            ctx.block("finally")
        elif kind == "with_statement":
            if same_node(child, node.child_by_field_name("body")):
                ctx.block("with")
        elif kind == "case_clause":
            # case_clause → block → match_statement
            match = chain[1][0] if chain is not None and chain[1] is not None else None
            subject = _text(match.child_by_field_name("subject")) if match is not None else "value"
            pattern = ", ".join(_text(c) for c in node.children if c.type == "case_pattern")
            condition = (f"{subject} matches no earlier case" if pattern.strip() == "_"
                         else f"{subject} matches {pattern}")
            case_guard = node.child_by_field_name("guard")
            ctx.guard(condition, *([_text(case_guard).removeprefix("if ").strip()] if case_guard else []))
        child = node
    return ctx.build()


def _text(node) -> str:
    return node.text.decode("utf-8", errors="replace") if node is not None else ""


_DOTTED_NAME = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")


def _constructor_of(value) -> Optional[str]:
    """"sql.Query" for `sql.Query(model)`, `query or sql.Query(model)` and
    `sql.Query(m) if x else other`: the class an assigned value is built from, when
    the text shows one. CapWords only, so `get_thing()` (returns who knows what)
    is not taken for a type."""
    if value is None:
        return None
    candidates = [value]
    if value.type in ("boolean_operator", "conditional_expression", "parenthesized_expression"):
        candidates += list(value.named_children)
    for candidate in candidates:
        if candidate.type != "call":
            continue
        function = candidate.child_by_field_name("function")
        if function is None or function.type not in ("identifier", "attribute"):
            continue
        text = function.text.decode("utf-8")
        last = text.rsplit(".", 1)[-1]
        if _DOTTED_NAME.fullmatch(text) and last[:1].isupper() and not last.isupper():
            return text
    return None


def _returned_self_attribute(function_node) -> Optional[str]:
    """"_query" when the function's body returns `self._query` (in any return
    statement directly in the body or under if/try); None if it returns anything else."""
    body = function_node.child_by_field_name("body")
    found: set[str] = set()
    stack = list(body.named_children) if body is not None else []
    while stack:
        node = stack.pop()
        if node.type in ("function_definition", "class_definition", "lambda"):
            continue
        if node.type == "return_statement":
            value = node.named_children[0] if node.named_children else None
            if value is None or value.type != "attribute":
                return None
            obj, attr = value.child_by_field_name("object"), value.child_by_field_name("attribute")
            if obj is None or attr is None or obj.text != b"self":
                return None
            found.add(attr.text.decode("utf-8"))
            continue
        stack.extend(node.named_children)
    return found.pop() if len(found) == 1 else None


# What gives a name its value (parse/py_values.py reads them).
_BINDS = frozenset({"assignment", "named_expression", "for_statement", "for_in_clause", "with_item"})


def _note_read(node, where: str, result: ParsedFile) -> None:
    """An attribute read, `self.pool.size`: if `size` turns out to be a property, reading
    it runs it. Assigned to (the chain ends in "="), its setter runs. Not one that is called."""
    parent, step = node.parent, ()
    if parent is not None:
        if parent.type == "call" and same_node(parent.child_by_field_name("function"), node):
            return
        if parent.type == "assignment" and same_node(parent.child_by_field_name("left"), node):
            step = ("=",)
    line = node.start_point[0] + 1
    for chain in chains_of(node):
        if len(chain) > 1:
            result.attr_reads.setdefault((where, (*chain, *step)), line)


def _owner(class_stack: list[str], func_stack: list[str]) -> str:
    """The qualname of the scope code sits in. *func_stack* holds full qualnames, so
    a closure's body is `C.m.<locals>.cb`, the name its node has."""
    if func_stack:
        return func_stack[-1]
    if class_stack:
        return ".".join(class_stack) + ".__classbody__"
    return "<module>"


# ---------------------------------------------------------------------------
# Python AST walker — scope-stack based
# ---------------------------------------------------------------------------

def _walk_tree(root, result: ParsedFile, source_bytes: bytes, rel_path: str,
               class_stack: list[str], func_stack: list[str]) -> None:
    """Walk the tree in document order, without recursion.

    Generated and minified code nests thousands of levels deep; a recursive walk
    dies on it with RecursionError and takes the whole index run along.
    """
    pending = [(root, class_stack, func_stack, None)]
    while pending:
        node, classes, funcs, ancestors = pending.pop()
        below = (node, ancestors)                 # the chain its children hang from
        pending.extend((child, c, f, below) for child, c, f in
                       reversed(_visit(node, result, source_bytes, rel_path, classes, funcs, ancestors)))


def _visit(
    node,
    result: ParsedFile,
    source_bytes: bytes,
    rel_path: str,
    class_stack: list[str],    # names of enclosing classes (innermost last)
    func_stack: list[str],     # names of enclosing functions (innermost last)
    ancestors=None,            # (parent, (grandparent, ...)), innermost first
) -> list[tuple]:
    """Record what *node* is, and return its children with the scope they are in."""

    if node.type in _BINDS:
        where = _owner(class_stack, func_stack)
        result.value_notes.extend((where, name, chain) for name, chain in assigned(node))
    elif node.type in ("return_statement", "yield") and func_stack:
        given = node.named_children[0] if len(node.named_children) == 1 else None
        kind = "return" if node.type == "return_statement" else "yield"
        result.value_notes.extend((func_stack[-1], kind, chain)
                                  for chain in chains_of(given) or ([OTHER] if kind == "yield" else []))
    elif node.type == "attribute":
        _note_read(node, _owner(class_stack, func_stack), result)

    if node.type == "class_definition":
        name_node = node.child_by_field_name("name")
        if name_node:
            class_name = name_node.text.decode("utf-8")
            # A class inside a function is `outer.<locals>.Local`, as Python names it.
            qualname = (f"{func_stack[-1]}.<locals>.{class_name}" if func_stack
                        else ".".join(class_stack + [class_name]))

            # Base classes
            bases = []
            superclasses_node = node.child_by_field_name("superclasses")
            if superclasses_node:
                for child in superclasses_node.children:
                    if child.type in ("identifier", "attribute"):
                        bases.append(child.text.decode("utf-8"))

            result.classes.append(ClassDef(
                name=class_name,
                file_path=rel_path,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                docstring=_extract_docstring(node),
                qualname=qualname,
                bases=bases,
            ))

            # The class body is walked with the class on the scope stack
            inner = class_stack + [class_name] if not func_stack else [qualname]
            return [(child, inner, []) for child in node.children]
        return []

    elif node.type == "function_definition":
        name_node = node.child_by_field_name("name")
        if name_node:
            func_name = name_node.text.decode("utf-8")

            # qualname: use <locals> whenever inside another function (Python __qualname__ convention)
            if func_stack:
                # Nested inside another function: `outer.<locals>.inner`, at any depth
                qualname = f"{func_stack[-1]}.<locals>.{func_name}"
            else:
                qualname = ".".join(class_stack + [func_name])

            immediate_class = class_stack[-1].rsplit(".", 1)[-1] if class_stack and not func_stack else None

            # Parameters
            params = []
            param_types: dict[str, str] = {}
            params_node = node.child_by_field_name("parameters")
            if params_node:
                for child in params_node.children:
                    if child.type == "identifier":
                        params.append(child.text.decode("utf-8"))
                    elif child.type in ("typed_parameter", "default_parameter",
                                        "typed_default_parameter"):
                        pname = child.child_by_field_name("name")
                        if pname is None and child.children:
                            pname = child.children[0]
                        if pname:
                            param_name = pname.text.decode("utf-8")
                            params.append(param_name)
                            type_node = child.child_by_field_name("type")
                            if type_node is not None:
                                param_types[param_name] = type_node.text.decode("utf-8").strip()

            # Decorators — walk backwards from prev siblings
            decorators = []
            sibling = node.prev_sibling
            while sibling:
                if sibling.type == "decorator":
                    decorators.append(sibling.text.decode("utf-8").lstrip("@").strip())
                    sibling = sibling.prev_sibling
                elif sibling.type in ("newline", "comment"):
                    sibling = sibling.prev_sibling
                else:
                    break

            # Return annotation
            return_annotation = None
            return_type_node = node.child_by_field_name("return_type")
            if return_type_node:
                return_annotation = return_type_node.text.decode("utf-8").lstrip("->").strip()

            is_async = any(child.type == "async" for child in node.children)

            result.functions.append(FunctionDef(
                name=func_name,
                file_path=rel_path,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                docstring=_extract_docstring(node),
                is_method=immediate_class is not None,
                class_name=immediate_class,
                qualname=qualname,
                params=params,
                param_types=param_types,
                decorators=decorators,
                return_annotation=return_annotation,
                is_async=is_async,
            ))

            # `@property def query(self): return self._query` — `x.query` is what
            # `_query` holds. Recorded as a "self._query" value; the indexer follows it.
            if immediate_class is not None and any(
                    d.rsplit(".", 1)[-1] in ("property", "cached_property") for d in decorators):
                returned = _returned_self_attribute(node)
                if returned and returned != func_name:
                    result.attr_types.append((qualname, func_name, f"self.{returned}"))

            result.bound.setdefault(qualname, set()).update(bound.python(node))
            # The body is walked with the function on the scope stack (for <locals> nesting)
            inner = func_stack + [qualname]
            return [(child, class_stack, inner) for child in node.children]
        return []

    elif node.type in ("import_statement", "import_from_statement"):
        for ref in _extract_import_refs(node, rel_path):
            # `def templatize(...): from .template import templatize` binds the name
            # in that function only; taken as module-level it replaced the function.
            ref.scope = func_stack[-1] if func_stack else None
            result.imports.append(ref)

    elif node.type == "call":
        resolved = _resolve_callee_expr(node)
        if resolved:
            callee_expr, col = resolved
            # Determine caller context from stacks
            caller_qualname = _owner(class_stack, func_stack)
            told = narrowed(node)
            if told:
                result.value_notes.append((caller_qualname, *told))
            function = node.child_by_field_name("function")
            what = chains_of(function) if function.type in ("attribute", "subscript") else []

            result.calls.append(CallEdge(
                caller_qualname=caller_qualname,
                callee_expr=callee_expr,
                file_path=rel_path,
                line=node.start_point[0] + 1,
                column=col,
                # Module-level code has guards too: `if __name__ == "__main__":`.
                flow=(_flow_context(node, ancestors) if func_stack or not class_stack
                      else FlowContext()),
                chain=what[0] if len(what) == 1 else None,
            ))

    elif node.type == "attribute" and (func_stack or not class_stack):
        # Fix C: collect compound attribute reads like `config.DATABASE_URL`.
        # Module-level code counts too (`urlpatterns = [path("x/", views.checkout)]`),
        # class bodies don't.
        # Only simple obj.attr where obj is a plain identifier — not calls, not
        # nested attributes like os.path.join (outer node has attribute as object).
        obj  = node.child_by_field_name("object")
        attr = node.child_by_field_name("attribute")
        if obj and attr and obj.type == "identifier":
            parent = node.parent
            # An assignment target is a write; it is recorded as an AttrWrite
            # instead, so counting it here too would double-book the flow.
            is_write_target = (
                parent is not None
                and parent.type == "assignment"
                and (lhs := parent.child_by_field_name("left")) is not None
                and lhs.start_point == node.start_point and lhs.end_point == node.end_point
            )
            is_callee = (
                parent and parent.type == "call"
                and (fn := parent.child_by_field_name("function")) is not None
                and fn.start_point == node.start_point and fn.end_point == node.end_point
            )
            if not is_callee and not is_write_target:
                user_qualname = _owner(class_stack, func_stack) if func_stack else "<module>"
                compound = f"{obj.text.decode('utf-8')}.{attr.text.decode('utf-8')}"
                result.variable_refs.append(VariableRef(
                    user_qualname=user_qualname,
                    name=compound,
                    file_path=rel_path,
                    line=node.start_point[0] + 1,
                ))

    elif node.type == "assignment" and func_stack:
        # Data flow out: `config.DEBUG = True` mutates state owned elsewhere.
        # self/cls writes are internal object state, not a cross-node flow.
        left = node.child_by_field_name("left")
        if left is not None and left.type == "attribute":
            obj  = left.child_by_field_name("object")
            attr = left.child_by_field_name("attribute")
            if obj is not None and attr is not None and obj.type == "identifier":
                obj_text = obj.text.decode("utf-8")
                if obj_text == "self" and class_stack:
                    ctor = _constructor_of(node.child_by_field_name("right"))
                    if ctor:
                        result.attr_types.append(
                            (func_stack[-1], attr.text.decode("utf-8"), ctor))
                if obj_text not in ("self", "cls"):
                    writer_qualname = _owner(class_stack, func_stack)
                    result.attr_writes.append(AttrWrite(
                        writer_qualname=writer_qualname,
                        target=f"{obj_text}.{attr.text.decode('utf-8')}",
                        file_path=rel_path,
                        line=node.start_point[0] + 1,
                        column=node.start_point[1],
                        flow=_flow_context(node, ancestors),
                    ))

    elif node.type == "assignment" and not func_stack and not class_stack:
        left  = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        if left and left.type == "identifier" and right:
            left_name = left.text.decode("utf-8")
            # Fix D: __all__ = ["Foo", "Bar"] — record exported names
            if left_name == "__all__" and right.type in ("list", "tuple"):
                for child in right.named_children:
                    if child.type == "string":
                        val = child.text.decode("utf-8").strip("'\" \n")
                        if val:
                            result.exports.append(val)
            # Fix E: Model = _Model — simple name alias at module level
            elif left_name != "__all__" and right.type == "identifier":
                result.top_level_aliases.append(
                    (left_name, right.text.decode("utf-8"))
                )

    elif node.type == "identifier" and (func_stack or not class_stack):
        # Collect non-call identifier reads for READS and REFERS edge tracking:
        # inside function bodies, and in module-level code (a view listed in
        # urlpatterns, a handler passed to a registry). Not in class bodies.
        # Filtered against the symbol table in ingest.py — only cross-module
        # imported names that are actually read survive to become READS edges.
        name = node.text.decode("utf-8")
        parent = node.parent

        skip = (
            len(name) < 2
            # Part of dotted attribute access obj.attr — parent handles it
            or (parent and parent.type == "attribute")
            # This identifier IS the callee of a call — already a CALLS edge
            or (parent and parent.type == "call"
                and (fn := parent.child_by_field_name("function")) is not None
                and fn.start_point == node.start_point and fn.end_point == node.end_point)
            # Definition contexts — this is a name being defined, not read
            or (parent and parent.type in (
                "function_definition", "class_definition",
                "parameters", "typed_parameter", "default_parameter",
                "typed_default_parameter", "lambda_parameters",
                "import_statement", "import_from_statement",
                "aliased_import", "as_pattern",
                "for_statement",   # loop variable
            ))
            # A name in an import: `from a.b import c` nests each one in a dotted_name.
            or (parent and parent.type == "dotted_name" and parent.parent is not None
                and parent.parent.type in ("import_statement", "import_from_statement",
                                           "aliased_import"))
            # The name an assignment binds, not a read of it.
            or (parent and parent.type == "assignment"
                and (lhs := parent.child_by_field_name("left")) is not None
                and lhs.start_point == node.start_point and lhs.end_point == node.end_point)
        )
        if not skip:
            user_qualname = _owner(class_stack, func_stack) if func_stack else "<module>"
            result.variable_refs.append(VariableRef(
                user_qualname=user_qualname,
                name=name,
                file_path=rel_path,
                line=node.start_point[0] + 1,
            ))

    elif node.type == "return_statement" and func_stack:
        # Only a return that may not happen is a step worth recording; the
        # final unconditional return is just where the function ends.
        flow = _flow_context(node, ancestors)
        if flow.conditional or flow.blocks:
            value = next(iter(node.named_children), None)
            result.exits.append(ExitSite(
                owner_qualname=_owner(class_stack, func_stack), kind="RETURNS_EARLY",
                target=clean(_text(value))[:60] if value is not None else "",
                file_path=rel_path, line=node.start_point[0] + 1,
                column=node.start_point[1], flow=flow,
            ))

    elif node.type == "raise_statement" and func_stack and result.functions:
        # Extract exception type name from `raise ExcType(...)` or `raise ExcType`
        # for Tier 0 fingerprint raises field.
        raised = next((c for c in node.named_children if c.type in ("call", "identifier", "attribute")), None)
        raised_base = (raised.child_by_field_name("function") or raised) if raised is not None else None
        result.exits.append(ExitSite(
            owner_qualname=_owner(class_stack, func_stack), kind="RAISES",
            target=_text(raised_base).split("(")[0] if raised_base is not None else "",
            file_path=rel_path, line=node.start_point[0] + 1,
            column=node.start_point[1], flow=_flow_context(node, ancestors),
        ))
        for child in node.named_children:
            if child.type in ("call", "identifier", "attribute"):
                # Get the base name: ExcType(...) → ExcType, mod.ExcType → ExcType
                base = child.child_by_field_name("function") or child
                exc_text = base.text.decode("utf-8").split("(")[0].split(".")[-1]
                if exc_text and exc_text[0].isupper():
                    # Attach to the innermost function definition
                    for func in reversed(result.functions):
                        # Only attach if this raise is inside the function's line range
                        raise_line = node.start_point[0] + 1
                        if func.start_line <= raise_line <= func.end_line:
                            if exc_text not in func.raises:
                                func.raises.append(exc_text)
                            break
                break

    return [(child, class_stack, func_stack) for child in node.children]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_python(source_bytes: bytes, rel_path: str, parser) -> ParsedFile:
    """Parse Python source into a ParsedFile. *parser* is a configured tree_sitter.Parser."""
    tree = parser.parse(source_bytes)
    result = ParsedFile(file_path=rel_path, language="python")
    result.docstring = _leading_string(tree.root_node.children)
    _walk_tree(tree.root_node, result, source_bytes, rel_path, class_stack=[], func_stack=[])
    return result
