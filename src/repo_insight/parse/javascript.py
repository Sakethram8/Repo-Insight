# parse/javascript.py
"""JavaScript / TypeScript source → parse-layer entities, via tree-sitter.

The v1 code loaded the JS and TS grammars but never fed them any files, so this
is a real implementation rather than a port. It aims for parity with the Python
walker on the things the graph cares about: definitions, calls, imports, value
reads, mutations, and throws.

Module specifiers are kept verbatim ("./utils", "react"). Turning "./utils" into
a repo file path needs the file list, so that happens during resolution.
"""

from __future__ import annotations

import logging
from typing import Optional

from ..model import (
    AttrWrite, CallEdge, ClassDef, ExitSite, FlowContext, FunctionDef, ImportRef, ParsedFile,
    VariableRef,
)
from .flow import ContextBuilder, clean, negate, same_node, unwrap_parens

logger = logging.getLogger(__name__)

_FUNCTION_NODES = (
    "function_declaration",
    "generator_function_declaration",
    "function_expression",
    "function",
    "arrow_function",
    "method_definition",
)

_CLASS_NODES = ("class_declaration", "class", "abstract_class_declaration")
# TypeScript declarations kept as classes, with what they are in ClassDef.decorators.
_TS_TYPE_NODES = {"interface_declaration": "interface", "enum_declaration": "enum",
                  "type_alias_declaration": "type"}
_SIGNATURE_NODES = ("method_signature", "abstract_method_signature")


def _type_name(node) -> Optional[str]:
    """`Repo`, `ns.Other` or `Base` from `Base<T>`: the name a heritage clause refers to."""
    if node.type in ("identifier", "type_identifier", "member_expression", "nested_type_identifier"):
        return _text(node)
    if node.type == "generic_type":
        name = node.child_by_field_name("name") or (node.named_children[0] if node.named_children else None)
        return _type_name(name) if name is not None else None
    return None

# Identifiers that are never interesting as value reads.
_JS_NOISE = frozenset({
    "this", "self", "console", "window", "document", "process", "module",
    "exports", "require", "undefined", "null", "true", "false", "async",
    "await", "return", "const", "let", "var", "function", "class", "new",
})


def _text(node) -> str:
    return node.text.decode("utf-8", errors="replace")


def _jsdoc(node) -> Optional[str]:
    """Return the JSDoc or line comment immediately above *node*, cleaned up."""
    prev = node.prev_sibling
    # An exported declaration hangs the comment off the export_statement, and the
    # declaration's own prev_sibling is the `export` keyword rather than nothing.
    if (prev is None or prev.type != "comment") and node.parent is not None \
            and node.parent.type == "export_statement":
        prev = node.parent.prev_sibling
    if prev is None or prev.type != "comment":
        return None

    raw = _text(prev).strip()
    if raw.startswith("/**") and raw.endswith("*/"):
        body = raw[3:-2]
    elif raw.startswith("/*") and raw.endswith("*/"):
        body = raw[2:-2]
    elif raw.startswith("//"):
        body = raw[2:]
    else:
        return None

    lines = []
    for line in body.splitlines():
        line = line.strip().lstrip("*").strip()
        if line.startswith("@"):        # @param / @returns — structure, not prose
            break
        if line:
            lines.append(line)
    return " ".join(lines).strip() or None


def _extract_params(node) -> tuple[list[str], dict[str, str]]:
    """Return (param_names, {param_name: type_annotation}) for a function node."""
    params: list[str] = []
    types: dict[str, str] = {}

    params_node = node.child_by_field_name("parameters")
    if params_node is None:
        # Single-argument arrow function: `x => x * 2`
        single = node.child_by_field_name("parameter")
        if single is not None:
            params.append(_text(single))
        return params, types

    for child in params_node.named_children:
        if child.type == "comment":
            continue
        name_node = child.child_by_field_name("pattern") or child
        if child.type == "identifier":
            name_node = child

        name = _text(name_node).split(":")[0].strip()
        if not name:
            continue
        params.append(name)

        type_node = child.child_by_field_name("type")
        if type_node is not None:
            types[name] = _text(type_node).lstrip(":").strip()

    return params, types


def _return_type(node) -> Optional[str]:
    rt = node.child_by_field_name("return_type")
    return _text(rt).lstrip(":").strip() if rt is not None else None


def _callee_expr(call_node) -> Optional[tuple[str, int]]:
    """Return (callee_expression, column_of_name) for a call_expression."""
    func = call_node.child_by_field_name("function")
    if func is None:
        return None
    if func.type == "identifier":
        return _text(func), func.start_point[1]
    if func.type == "member_expression":
        obj = func.child_by_field_name("object")
        prop = func.child_by_field_name("property")
        if obj is not None and prop is not None:
            return f"{_text(obj)}.{_text(prop)}", prop.start_point[1]
    return None


# ---------------------------------------------------------------------------
# Logic flow: where a site sits inside its function
# ---------------------------------------------------------------------------

MAX_CLIMB = 300          # no real function nests its logic deeper than this
_LOOPS = ("for_statement", "for_in_statement", "while_statement", "do_statement")
# Array methods whose callback runs once per element.
_ITERATING = frozenset({"map", "forEach", "filter", "reduce", "reduceRight", "some", "every",
                        "flatMap", "find", "findIndex"})


def _is_named_function(node, parent) -> bool:
    """The walker's own rule for a function that becomes a node (see _visit)."""
    if node.child_by_field_name("name") is not None:
        return True
    return (parent is not None and parent.type == "variable_declarator"
            and (name := parent.child_by_field_name("name")) is not None
            and name.type == "identifier")


def _flow_context(site, ancestors) -> FlowContext:
    """Collect the guards and blocks between *site* and its function.

    *ancestors* is the chain the walker carried down, innermost first, as nested
    pairs `(node, rest)`; see the Python walker for why `node.parent` is avoided.
    """
    ctx = ContextBuilder()
    ctx.is_await = ancestors is not None and ancestors[0].type == "await_expression"
    if site.type == "call_expression":
        callee = site.child_by_field_name("function")
        if callee is not None and "?." in _text(callee):
            ctx.guard(f"{_text(callee).rsplit('?.', 1)[0]} is not null")

    child, chain, climbed = site, ancestors, 0
    while chain is not None and climbed < MAX_CLIMB:
        node, chain = chain
        climbed += 1
        kind = node.type
        if kind in _CLASS_NODES or kind == "program":
            break
        parent = chain[0] if chain is not None else None
        if kind in _FUNCTION_NODES:
            if _is_named_function(node, parent):
                break
            ctx.deferred = True
            # arrow → arguments → call_expression
            call = chain[1][0] if parent is not None and parent.type == "arguments" \
                and chain[1] is not None else None
            if call is not None and call.type == "call_expression":
                callee = call.child_by_field_name("function")
                prop = callee.child_by_field_name("property") if callee is not None else None
                if prop is not None and _text(prop) in _ITERATING:
                    ctx.block("loop")
        elif kind == "if_statement":
            condition = unwrap_parens(_text(node.child_by_field_name("condition")))
            if same_node(child, node.child_by_field_name("consequence")):
                ctx.guard(condition)
            elif same_node(child, node.child_by_field_name("alternative")):
                ctx.guard(negate(condition))
        elif kind == "ternary_expression":
            condition = unwrap_parens(_text(node.child_by_field_name("condition")))
            if same_node(child, node.child_by_field_name("consequence")):
                ctx.guard(condition)
            elif same_node(child, node.child_by_field_name("alternative")):
                ctx.guard(negate(condition))
        elif kind == "binary_expression":
            operator = _text(node.child_by_field_name("operator"))
            if operator in ("&&", "||", "??") and same_node(child, node.child_by_field_name("right")):
                left = unwrap_parens(_text(node.child_by_field_name("left")))
                ctx.guard({"&&": left, "||": negate(left), "??": f"{left} is null"}[operator])
        elif kind in _LOOPS:
            if same_node(child, node.child_by_field_name("body")):
                ctx.block("loop")
        elif kind in ("switch_case", "switch_default"):
            # switch_case → switch_body → switch_statement
            switch = chain[1][0] if chain is not None and chain[1] is not None else None
            value = switch.child_by_field_name("value") if switch is not None else None
            subject = unwrap_parens(_text(value)) if value is not None else "value"
            ctx.guard(f"{subject} == {_text(node.child_by_field_name('value'))}"
                      if kind == "switch_case" else f"{subject} matches no case")
        elif kind == "try_statement":
            if same_node(child, node.child_by_field_name("body")):
                ctx.block("try")
        elif kind == "catch_clause":
            parameter = node.child_by_field_name("parameter")
            ctx.caught(_text(parameter) if parameter is not None else None)
        elif kind == "finally_clause":
            ctx.block("finally")
        child = node
    return ctx.build()


def _scope_qualname(class_stack: list[str], func_stack: list[str]) -> str:
    if func_stack:
        return func_stack[-1]              # the stack holds full qualnames
    if class_stack:
        return ".".join(class_stack) + ".__classbody__"
    return "<module>"


def _import_from_statement(node, rel_path: str) -> list[ImportRef]:
    """Handle `import x from 'm'`, `import {a as b} from 'm'`, `import * as ns from 'm'`."""
    source = node.child_by_field_name("source")
    if source is None:
        return []
    module = _text(source).strip("'\"`")
    refs: list[ImportRef] = []

    for clause in node.named_children:
        if clause.type != "import_clause":
            continue
        for spec in clause.named_children:
            if spec.type == "identifier":                     # default import
                refs.append(ImportRef(rel_path, module, alias=_text(spec), imported_name="default"))
            elif spec.type == "namespace_import":             # * as ns
                ident = next((c for c in spec.named_children if c.type == "identifier"), None)
                if ident is not None:
                    refs.append(ImportRef(rel_path, module, alias=_text(ident), imported_name="*"))
            elif spec.type == "named_imports":                # { a, b as c }
                for item in spec.named_children:
                    if item.type != "import_specifier":
                        continue
                    name_node = item.child_by_field_name("name")
                    alias_node = item.child_by_field_name("alias")
                    if name_node is not None:
                        refs.append(ImportRef(
                            rel_path, module,
                            alias=_text(alias_node) if alias_node is not None else None,
                            imported_name=_text(name_node),
                        ))

    if not refs:                                              # bare `import 'polyfill'`
        refs.append(ImportRef(rel_path, module, alias=None, imported_name=None))
    return refs


def _is_dynamic_import(call) -> bool:
    func = call.child_by_field_name("function")
    return func is not None and func.type == "import"


def _string_argument(call) -> Optional[str]:
    args = call.child_by_field_name("arguments")
    literal = next((c for c in args.named_children if c.type == "string"), None) if args else None
    return _text(literal).strip("'\"`") if literal is not None else None


def _default_export_name(node) -> Optional[str]:
    """The local name `export default` hands out: `export default function Page`,
    `export default Page`, `export default withApi(withTheme(Page))`. None for an
    anonymous value."""
    for child in node.named_children:
        if child.type in _CLASS_NODES or child.type in _FUNCTION_NODES:
            name = child.child_by_field_name("name")
            return _text(name) if name is not None else None
        value = child
        for _ in range(8):                        # through wrappers: hoc(hoc2(Page))
            if value.type == "identifier":
                return _text(value)
            if value.type in ("parenthesized_expression", "as_expression", "satisfies_expression",
                              "non_null_expression"):
                value = value.named_children[0] if value.named_children else value
                continue
            if value.type == "call_expression":
                args = value.child_by_field_name("arguments")
                first = args.named_children[0] if args is not None and args.named_children else None
                if first is None:
                    return None
                value = first
                continue
            return None
    return None


def _reexport_statement(node, rel_path: str) -> list[ImportRef]:
    """`export {a, b as c} from 'm'`, `export * from 'm'`, `export * as ns from 'm'`."""
    module = _text(node.child_by_field_name("source")).strip("'\"`")
    refs: list[ImportRef] = []
    for child in node.named_children:
        if child.type == "export_clause":
            for spec in child.named_children:
                if spec.type != "export_specifier":
                    continue
                name = spec.child_by_field_name("name")
                alias = spec.child_by_field_name("alias")
                if name is not None:
                    refs.append(ImportRef(rel_path, module, alias=_text(alias) if alias is not None else None,
                                          imported_name=_text(name), reexport=True))
        elif child.type == "namespace_export":
            ident = next((c for c in child.named_children if c.type in ("identifier", "string")), None)
            if ident is not None:
                refs.append(ImportRef(rel_path, module, alias=_text(ident).strip("'\""),
                                      imported_name=None, reexport=True))
    if not refs:
        refs.append(ImportRef(rel_path, module, alias=None, imported_name="*", reexport=True))
    return refs


def _require_import(node, rel_path: str) -> list[ImportRef]:
    """Handle `const x = require('m')` and `const {a} = require('m')`."""
    value = node.child_by_field_name("value")
    if value is None or value.type != "call_expression":
        return []
    func = value.child_by_field_name("function")
    if func is None or _text(func) != "require":
        return []
    args = value.child_by_field_name("arguments")
    if args is None:
        return []
    literal = next((c for c in args.named_children if c.type == "string"), None)
    if literal is None:
        return []

    module = _text(literal).strip("'\"`")
    name_node = node.child_by_field_name("name")
    if name_node is None:
        return [ImportRef(rel_path, module, alias=None, imported_name=None)]

    if name_node.type == "identifier":
        return [ImportRef(rel_path, module, alias=_text(name_node), imported_name="*")]

    if name_node.type == "object_pattern":                    # destructured require
        refs = []
        for item in name_node.named_children:
            if item.type == "shorthand_property_identifier_pattern":
                refs.append(ImportRef(rel_path, module, alias=None, imported_name=_text(item)))
            elif item.type == "pair_pattern":
                key = item.child_by_field_name("key")
                val = item.child_by_field_name("value")
                if key is not None:
                    refs.append(ImportRef(
                        rel_path, module,
                        alias=_text(val) if val is not None else None,
                        imported_name=_text(key),
                    ))
        return refs

    return [ImportRef(rel_path, module, alias=None, imported_name=None)]


def _walk(root, result: ParsedFile, rel_path: str, class_stack: list[str],
          func_stack: list[str]) -> None:
    """Walk the tree in document order, without recursion: minified bundles nest
    thousands of levels deep, and a recursive walk dies on them."""
    pending = [(root, class_stack, func_stack, False, None)]
    while pending:
        node, classes, funcs, exported, ancestors = pending.pop()
        below = (node, ancestors)                 # the chain its children hang from
        pending.extend((child, c, f, e, below) for child, c, f, e in
                       reversed(_visit(node, result, rel_path, classes, funcs, exported, ancestors)))


def _visit(
    node,
    result: ParsedFile,
    rel_path: str,
    class_stack: list[str],
    func_stack: list[str],
    exported: bool = False,
    ancestors=None,            # (parent, (grandparent, ...)), innermost first
) -> list[tuple]:
    """Record what *node* is, and return its children with the scope they are in."""

    if node.type == "export_statement":
        if node.child_by_field_name("source") is not None:     # export … from 'm'
            result.imports.extend(_reexport_statement(node, rel_path))
            return []
        if any(child.type == "default" for child in node.children) and not func_stack:
            result.default_export = result.default_export or _default_export_name(node)
        for clause in (c for c in node.named_children if c.type == "export_clause"):
            for spec in (c for c in clause.named_children if c.type == "export_specifier"):
                name, alias = spec.child_by_field_name("name"), spec.child_by_field_name("alias")
                if name is None:
                    continue
                if alias is not None and _text(alias) == "default":     # export {Page as default}
                    result.default_export = result.default_export or _text(name)
                else:
                    result.exports.append(_text(name))
        return [(child, class_stack, func_stack, True) for child in node.named_children]

    if node.type in _CLASS_NODES:
        name_node = node.child_by_field_name("name")
        if name_node is not None:
            class_name = _text(name_node)
            bases = []
            for child in node.named_children:
                if child.type == "class_heritage":
                    for sub in child.named_children:
                        if sub.type in ("identifier", "member_expression"):
                            bases.append(_text(sub))
                        elif sub.type in ("extends_clause", "implements_clause"):
                            # `implements Repo` makes Repo's methods dispatch here, as a base would
                            for ext in sub.named_children:
                                name = _type_name(ext)
                                if name:
                                    bases.append(name)

            result.classes.append(ClassDef(
                name=class_name,
                file_path=rel_path,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                docstring=_jsdoc(node),
                qualname=".".join(class_stack + [class_name]),
                bases=bases,
                decorators=["abstract"] if node.type == "abstract_class_declaration" else [],
            ))
            if exported:
                result.exports.append(class_name)

            body = node.child_by_field_name("body")
            if body is not None:
                inner = class_stack + [class_name]
                return [(child, inner, func_stack, False) for child in body.named_children]
        return []

    if node.type in _TS_TYPE_NODES and not func_stack:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return []
        name = _text(name_node)
        bases = [b for clause in node.named_children if clause.type == "extends_type_clause"
                 for b in (_type_name(t) for t in clause.named_children) if b]
        qualname = ".".join(class_stack + [name])
        result.classes.append(ClassDef(
            name=name, file_path=rel_path, start_line=node.start_point[0] + 1,
            end_line=node.end_point[0] + 1, docstring=_jsdoc(node), qualname=qualname,
            bases=bases, decorators=[_TS_TYPE_NODES[node.type]]))
        if exported:
            result.exports.append(name)
        body = node.child_by_field_name("body")
        if node.type == "interface_declaration" and body is not None:
            inner = class_stack + [name]
            return [(child, inner, func_stack, False) for child in body.named_children
                    if child.type in _SIGNATURE_NODES]
        return []

    if node.type in _SIGNATURE_NODES and class_stack and not func_stack:
        # An interface's or abstract class's method: no body, but calls through the type
        # land here, and an implementation's override is linked to it.
        name_node = node.child_by_field_name("name")
        if name_node is not None:
            params, param_types = _extract_params(node)
            result.functions.append(FunctionDef(
                name=_text(name_node), file_path=rel_path,
                start_line=node.start_point[0] + 1, end_line=node.end_point[0] + 1,
                docstring=_jsdoc(node), is_method=True, class_name=class_stack[-1],
                qualname=".".join(class_stack + [_text(name_node)]),
                params=params, param_types=param_types, return_annotation=_return_type(node)))
        return []

    if node.type in _FUNCTION_NODES:
        name_node = node.child_by_field_name("name")
        func_name = _text(name_node) if name_node is not None else None

        # `const handler = () => {...}` / `const f = function () {...}`
        if func_name is None and node.parent is not None and node.parent.type == "variable_declarator":
            parent_name = node.parent.child_by_field_name("name")
            if parent_name is not None and parent_name.type == "identifier":
                func_name = _text(parent_name)

        if func_name is not None:
            if func_stack:
                qualname = f"{func_stack[-1]}.<locals>.{func_name}"
            else:
                qualname = ".".join(class_stack + [func_name])

            params, param_types = _extract_params(node)
            result.functions.append(FunctionDef(
                name=func_name,
                file_path=rel_path,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                docstring=_jsdoc(node),
                is_method=bool(class_stack) or node.type == "method_definition",
                class_name=class_stack[-1] if class_stack else None,
                qualname=qualname,
                params=params,
                param_types=param_types,
                return_annotation=_return_type(node),
                is_async=any(c.type == "async" for c in node.children),
            ))
            if exported and not class_stack:
                result.exports.append(func_name)

            inner = func_stack + [qualname]
            return [(child, class_stack, inner, False) for child in node.children]

    if node.type == "import_statement":
        result.imports.extend(_import_from_statement(node, rel_path))
        return []

    if node.type == "variable_declarator":
        requires = _require_import(node, rel_path)
        if requires:
            result.imports.extend(requires)
        if exported:
            name_node = node.child_by_field_name("name")
            if name_node is not None and name_node.type == "identifier":
                result.exports.append(_text(name_node))

    if node.type == "new_expression":
        constructor = node.child_by_field_name("constructor")
        if constructor is not None and constructor.type in ("identifier", "member_expression"):
            name = constructor.child_by_field_name("property") if constructor.type == "member_expression" else constructor
            result.calls.append(CallEdge(
                caller_qualname=_scope_qualname(class_stack, func_stack),
                callee_expr=_text(constructor),
                file_path=rel_path,
                line=node.start_point[0] + 1,
                column=(name or constructor).start_point[1],
                flow=_flow_context(node, ancestors) if func_stack else FlowContext(),
            ))

    if node.type == "call_expression" and _is_dynamic_import(node):
        # `lazy(() => import('./page'))`: the page's default export is used here.
        module = _string_argument(node)
        if module:
            alias = f"import#{len(result.imports)}"      # a name no code can write
            result.imports.append(ImportRef(rel_path, module, alias=alias, imported_name="default"))
            if func_stack:
                result.variable_refs.append(VariableRef(
                    user_qualname=_scope_qualname(class_stack, func_stack), name=alias,
                    file_path=rel_path, line=node.start_point[0] + 1))
        return [(child, class_stack, func_stack, exported) for child in node.children]

    if node.type == "call_expression":
        resolved = _callee_expr(node)
        if resolved is not None:
            callee_expr, column = resolved
            result.calls.append(CallEdge(
                caller_qualname=_scope_qualname(class_stack, func_stack),
                callee_expr=callee_expr,
                file_path=rel_path,
                line=node.start_point[0] + 1,
                column=column,
                flow=_flow_context(node, ancestors) if func_stack else FlowContext(),
            ))

    if node.type == "return_statement" and func_stack:
        # Only a return that may not happen is a step worth recording.
        flow = _flow_context(node, ancestors)
        if flow.conditional or flow.blocks:
            value = next(iter(node.named_children), None)
            result.exits.append(ExitSite(
                owner_qualname=_scope_qualname(class_stack, func_stack), kind="RETURNS_EARLY",
                target=clean(_text(value))[:60] if value is not None else "",
                file_path=rel_path, line=node.start_point[0] + 1,
                column=node.start_point[1], flow=flow,
            ))

    if node.type == "throw_statement" and func_stack and result.functions:
        thrown = next(iter(node.named_children), None)
        thrown = (thrown.child_by_field_name("constructor") if thrown is not None
                  and thrown.type == "new_expression" else thrown)
        result.exits.append(ExitSite(
            owner_qualname=_scope_qualname(class_stack, func_stack), kind="RAISES",
            target=_text(thrown).split("(")[0].strip() if thrown is not None else "",
            file_path=rel_path, line=node.start_point[0] + 1,
            column=node.start_point[1], flow=_flow_context(node, ancestors),
        ))
        for child in node.named_children:
            target = child.child_by_field_name("constructor") if child.type == "new_expression" else child
            if target is None:
                continue
            exc = _text(target).split("(")[0].split(".")[-1].strip()
            if exc and exc[0].isupper():
                line = node.start_point[0] + 1
                for func in reversed(result.functions):
                    if func.start_line <= line <= func.end_line:
                        if exc not in func.raises:
                            func.raises.append(exc)
                        break
            break

    if node.type == "assignment_expression" and func_stack:
        left = node.child_by_field_name("left")
        if left is not None and left.type == "member_expression":
            obj = left.child_by_field_name("object")
            prop = left.child_by_field_name("property")
            if obj is not None and prop is not None and obj.type == "identifier":
                obj_text = _text(obj)
                if obj_text not in ("this", "self", "module", "exports"):
                    result.attr_writes.append(AttrWrite(
                        writer_qualname=_scope_qualname(class_stack, func_stack),
                        target=f"{obj_text}.{_text(prop)}",
                        file_path=rel_path,
                        line=node.start_point[0] + 1,
                        column=node.start_point[1],
                        flow=_flow_context(node, ancestors),
                    ))

    if node.type == "member_expression" and func_stack:
        obj = node.child_by_field_name("object")
        prop = node.child_by_field_name("property")
        parent = node.parent
        is_callee = (
            parent is not None
            and parent.type == "call_expression"
            and (fn := parent.child_by_field_name("function")) is not None
            and fn.start_point == node.start_point
        )
        if obj is not None and prop is not None and obj.type == "identifier" and not is_callee:
            obj_text = _text(obj)
            if obj_text not in _JS_NOISE:
                result.variable_refs.append(VariableRef(
                    user_qualname=_scope_qualname(class_stack, func_stack),
                    name=f"{obj_text}.{_text(prop)}",
                    file_path=rel_path,
                    line=node.start_point[0] + 1,
                ))

    if node.type == "identifier" and func_stack:
        name = _text(node)
        parent = node.parent
        skip = (
            len(name) < 2
            or name in _JS_NOISE
            or (parent is not None and parent.type in (
                "member_expression", "function_declaration", "class_declaration",
                "method_definition", "formal_parameters", "required_parameter",
                "optional_parameter", "variable_declarator", "import_specifier",
                "namespace_import", "import_clause", "property_identifier",
            ))
            or (parent is not None and parent.type == "call_expression"
                and (fn := parent.child_by_field_name("function")) is not None
                and fn.start_point == node.start_point)
        )
        if not skip:
            result.variable_refs.append(VariableRef(
                user_qualname=_scope_qualname(class_stack, func_stack),
                name=name,
                file_path=rel_path,
                line=node.start_point[0] + 1,
            ))

    carry = exported and node.type in ("lexical_declaration", "variable_declaration")
    return [(child, class_stack, func_stack, carry) for child in node.children]


def parse_javascript(source_bytes: bytes, rel_path: str, parser, language: str) -> ParsedFile:
    """Parse JS/TS source into a ParsedFile. *parser* is a configured tree_sitter.Parser."""
    tree = parser.parse(source_bytes)
    result = ParsedFile(file_path=rel_path, language=language)
    _walk(tree.root_node, result, rel_path, class_stack=[], func_stack=[])
    return result
