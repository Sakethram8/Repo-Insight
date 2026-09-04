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
from typing import Optional

import tree_sitter_python as tspython
from tree_sitter import Language

from ..model import AttrWrite, CallEdge, ClassDef, FunctionDef, ImportRef, ParsedFile, VariableRef

logger = logging.getLogger(__name__)

PY_LANGUAGE = Language(tspython.language())

def _extract_docstring(node) -> Optional[str]:
    body = node.child_by_field_name("body")
    if body is None:
        return None
    for child in body.children:
        if child.type in ("newline", "indent", "dedent", "comment"):
            continue
        if child.type == "expression_statement":
            string_node = child.children[0] if child.children else None
            if string_node and string_node.type == "string":
                raw = string_node.text.decode("utf-8")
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
# Python AST walker — scope-stack based
# ---------------------------------------------------------------------------

def _walk_tree(
    node,
    result: ParsedFile,
    source_bytes: bytes,
    rel_path: str,
    class_stack: list[str],    # names of enclosing classes (innermost last)
    func_stack: list[str],     # names of enclosing functions (innermost last)
) -> None:
    """Recursively walk the Python AST, tracking full scope via explicit stacks."""

    if node.type == "class_definition":
        name_node = node.child_by_field_name("name")
        if name_node:
            class_name = name_node.text.decode("utf-8")
            qualname = ".".join(class_stack + [class_name])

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

            # Recurse into class body with updated class stack
            for child in node.children:
                _walk_tree(child, result, source_bytes, rel_path,
                           class_stack + [class_name], func_stack)
        return  # already recursed

    elif node.type == "function_definition":
        name_node = node.child_by_field_name("name")
        if name_node:
            func_name = name_node.text.decode("utf-8")

            # qualname: use <locals> whenever inside another function (Python __qualname__ convention)
            if func_stack:
                # Nested inside another function — class context (if any) + enclosing func + <locals>
                if class_stack:
                    qualname = ".".join(class_stack + [func_stack[-1], "<locals>", func_name])
                else:
                    qualname = ".".join(func_stack + ["<locals>", func_name])
            else:
                qualname = ".".join(class_stack + [func_name])

            immediate_class = class_stack[-1] if class_stack else None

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

            # Recurse — push function onto func_stack (for <locals> nesting)
            for child in node.children:
                _walk_tree(child, result, source_bytes, rel_path,
                           class_stack, func_stack + [func_name])
        return  # already recursed

    elif node.type in ("import_statement", "import_from_statement"):
        for ref in _extract_import_refs(node, rel_path):
            result.imports.append(ref)

    elif node.type == "call":
        resolved = _resolve_callee_expr(node)
        if resolved:
            callee_expr, col = resolved
            # Determine caller context from stacks
            if func_stack:
                if class_stack:
                    caller_qualname = ".".join(class_stack + [func_stack[-1]])
                else:
                    # Inside a nested function — use innermost function
                    caller_qualname = func_stack[-1]
            elif class_stack:
                caller_qualname = ".".join(class_stack) + ".__classbody__"
            else:
                caller_qualname = "<module>"

            result.calls.append(CallEdge(
                caller_qualname=caller_qualname,
                callee_expr=callee_expr,
                file_path=rel_path,
                line=node.start_point[0] + 1,
                column=col,
            ))

    elif node.type == "attribute" and func_stack:
        # Fix C: collect compound attribute reads like `config.DATABASE_URL`.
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
                if class_stack:
                    user_qualname = ".".join(class_stack + [func_stack[-1]])
                else:
                    user_qualname = func_stack[-1]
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
                if obj_text not in ("self", "cls"):
                    if class_stack:
                        writer_qualname = ".".join(class_stack + [func_stack[-1]])
                    else:
                        writer_qualname = func_stack[-1]
                    result.attr_writes.append(AttrWrite(
                        writer_qualname=writer_qualname,
                        target=f"{obj_text}.{attr.text.decode('utf-8')}",
                        file_path=rel_path,
                        line=node.start_point[0] + 1,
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

    elif node.type == "identifier" and func_stack:
        # Collect non-call identifier reads for READS edge tracking.
        # Only collected inside function bodies (func_stack non-empty).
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
        )
        if not skip:
            if func_stack:
                if class_stack:
                    user_qualname = ".".join(class_stack + [func_stack[-1]])
                else:
                    user_qualname = func_stack[-1]
            else:
                user_qualname = "<module>"
            result.variable_refs.append(VariableRef(
                user_qualname=user_qualname,
                name=name,
                file_path=rel_path,
                line=node.start_point[0] + 1,
            ))

    elif node.type == "raise_statement" and func_stack and result.functions:
        # Extract exception type name from `raise ExcType(...)` or `raise ExcType`
        # for Tier 0 fingerprint raises field.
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

    # Recurse into children for all other node types
    for child in node.children:
        _walk_tree(child, result, source_bytes, rel_path, class_stack, func_stack)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_python(source_bytes: bytes, rel_path: str, parser) -> ParsedFile:
    """Parse Python source into a ParsedFile. *parser* is a configured tree_sitter.Parser."""
    tree = parser.parse(source_bytes)
    result = ParsedFile(file_path=rel_path, language="python")
    _walk_tree(tree.root_node, result, source_bytes, rel_path, class_stack=[], func_stack=[])
    return result
