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
from . import bound
from . import js_commonjs as commonjs
from . import js_docs as docs
from .js_values import (FUNCTIONS, WRAPPERS, Scopes, annotation, assigned, bindings, callbacks, chains_of, handed_in, imported_module,
                        module_name, narrowed, parameters)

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


def _is_overload(node, name: str) -> bool:
    """`write(line: string): void;` above `write(arg: any) {…}` in the same class: the
    implementation is the method, and the one that reading it or calling it means."""
    later = node.next_named_sibling
    while later is not None and later.type in ("comment", *_SIGNATURE_NODES):
        later = later.next_named_sibling
    return later is not None and later.type == "method_definition" and _text(later.child_by_field_name("name")) == name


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


def _given_name(node, parent) -> tuple[Optional[str], object]:
    """(name, the node that gives it) of a function written as a value:

        const handler = () => …              handler
        const Dialog = forwardRef((props) => …)   Dialog, through a wrapper of one function
        handleClick = () => …                in a class: a field that is a method
        { load: async () => … }              in an object kept as a class, see _object_api
    """
    if parent is None:
        return None, None
    holder = parent
    if parent.type == "arguments" and same_node(next(iter(parent.named_children), None), node):
        holder = parent.parent
        for _ in range(4):                                   # memo(forwardRef(…))
            callee = holder.child_by_field_name("function") if holder is not None \
                and holder.type == "call_expression" else None
            if callee is None:
                return None, None
            called = _text(callee).rpartition(".")[2]
            above = holder.parent
            if above is not None and above.type == "variable_declarator":
                name = above.child_by_field_name("name")
                # `const Page = withRouter(() => …)` too: a component by its capital.
                if name is None or name.type != "identifier" or not (
                        called in WRAPPERS or (_text(name)[:1].isupper() and called[:4] in ("with", "crea"))):
                    return None, None
                return _text(name), above
            if called not in WRAPPERS or above is None or above.type != "arguments":
                return None, None
            holder = above.parent
        return None, None
    if holder.type == "variable_declarator":
        name = holder.child_by_field_name("name")
        return (_text(name), holder) if name is not None and name.type == "identifier" else (None, None)
    if holder.type in ("public_field_definition", "field_definition"):
        name = holder.child_by_field_name("name") or holder.child_by_field_name("property")
        return (_text(name), holder) if name is not None and name.type != "computed_property_name" else (None, None)
    if holder.type == "assignment_expression":               # exports.load = …, Reply.prototype.send = …
        name, _ = commonjs.member(node)
        return (name, holder) if name else (None, None)
    if holder.type == "export_statement":                    # export default () => …
        return "default", holder
    if holder.type == "pair" and (_object_api(holder.parent) or commonjs.gathered(holder.parent)):
        key = holder.child_by_field_name("key")
        return (_text(key), holder) if key is not None and key.type == "property_identifier" else (None, None)
    return None, None


def _object_api(node) -> Optional[str]:
    """"api" for the object of `const api = { get() {…}, post: async () => … }` at the top of
    a file: functions gathered under a name, called as `api.get()`. Kept as a class."""
    if node is None or node.type != "object" or node.parent is None:
        return None
    holder = node.parent
    while holder is not None and holder.type in ("as_expression", "satisfies_expression", "parenthesized_expression"):
        holder = holder.parent
    if holder is None or holder.type != "variable_declarator":
        return None
    name, outer = holder.child_by_field_name("name"), holder.parent.parent if holder.parent is not None else None
    if outer is not None and outer.type == "export_statement":
        outer = outer.parent
    if name is None or name.type != "identifier" or outer is None or outer.type != "program":
        return None
    for child in node.named_children:
        if child.type == "method_definition" or (child.type == "pair" and (value := child.child_by_field_name("value"))
                                                 is not None and value.type in _FUNCTION_NODES):
            return _text(name)
    return None


def _is_named_function(node, parent) -> bool:
    """The walker's own rule for a function that becomes a node (see _visit)."""
    name = node.child_by_field_name("name")
    if name is not None:
        return name.type not in ("string", "computed_property_name", "number")
    return _given_name(node, parent)[0] is not None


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


def _accessor(node, name: str) -> list[str]:
    """`get size()` is read, not called: marked as Python's @property is."""
    if node.type != "method_definition":
        return []
    for child in node.children:
        if child.type in ("get", "set"):
            return ["property"] if child.type == "get" else [f"{name}.setter"]
        if child.is_named and child.type in ("property_identifier", "private_property_identifier"):
            break
    return []


def _note_function(node, qualname: str, result: ParsedFile, given_by=None) -> None:
    """What a function's parameters hold and what it gives back."""
    declared_as = given_by.child_by_field_name("type") if given_by is not None \
        and given_by.type == "variable_declarator" else None
    result.value_notes.extend((qualname, name, chain) for name, chain in parameters(node, declared_as))
    result.value_notes.extend((qualname, name, chain) for name, chain in callbacks(node))
    if result.language == "javascript":
        result.value_notes.extend((qualname, name, chain) for name, chain in docs.signature(node))
    returns = node.child_by_field_name("return_type")
    if returns is not None:
        result.value_notes.append((qualname, "return", annotation(returns)))
    elif node.type == "arrow_function" and (body := node.child_by_field_name("body")) is not None \
            and body.type != "statement_block":
        result.value_notes.extend((qualname, "return", chain) for chain in chains_of(body))


def _returns_from_named(ancestors) -> bool:
    """Whether a `return` is the named function's own, not an unnamed callback's inside it,
    and no type says already what that function gives back."""
    chain, climbed = ancestors, 0
    while chain is not None and climbed < MAX_CLIMB:
        node, chain = chain
        climbed += 1
        if node.type in _FUNCTION_NODES:
            return node.child_by_field_name("return_type") is None \
                and _is_named_function(node, chain[0] if chain is not None else None)
    return False


def _note_read(node, where: str, result: ParsedFile, own: Scopes) -> None:
    """`this.pool.size` read, not called: a getter runs, or a method is handed on. Assigned
    to (the chain ends in "="), a setter runs."""
    parent, step = node.parent, ()
    if parent is not None:
        if parent.type in ("call_expression", "new_expression") and (
                same_node(parent.child_by_field_name("function"), node)
                or same_node(parent.child_by_field_name("constructor"), node)):
            return
        if parent.type == "assignment_expression" and same_node(parent.child_by_field_name("left"), node):
            step = ("=",)
    line = node.start_point[0] + 1
    for chain in chains_of(node):
        if len(chain) > 1:
            result.attr_reads.setdefault((where, (*own.chain(chain), *step)), line)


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
                    refs.append(ImportRef(rel_path, module, alias=_text(ident), imported_name=None))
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
        return [ImportRef(rel_path, module, alias=_text(name_node), imported_name=None)]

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
    own = Scopes()
    while pending:
        node, classes, funcs, exported, ancestors = pending.pop()
        below = (node, ancestors)                 # the chain its children hang from
        pending.extend((child, c, f, e, below) for child, c, f, e in
                       reversed(_visit(node, result, rel_path, classes, funcs, exported, ancestors, own)))


def _visit(
    node,
    result: ParsedFile,
    rel_path: str,
    class_stack: list[str],
    func_stack: list[str],
    exported: bool = False,
    ancestors=None,            # (parent, (grandparent, ...)), innermost first
    own: Optional[Scopes] = None,
) -> list[tuple]:
    """Record what *node* is, and return its children with the scope they are in."""
    own = own or Scopes()
    own.reach(node.start_byte)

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
                    if alias is not None:
                        result.export_aliases[_text(alias)] = _text(name)
        return [(child, class_stack, func_stack, True) for child in node.named_children]

    if node.type in _CLASS_NODES:
        name_node = node.child_by_field_name("name")
        # `const Client = class { … }`, `module.exports = class { … }`
        called = _text(name_node) if name_node is not None else _given_name(node, node.parent)[0]
        if called is not None:
            # A class made inside a function (a mixin) belongs to it, and its methods to the class.
            class_name = f"{func_stack[-1]}.<locals>.{called}" if func_stack else called
            class_stack, func_stack = ([], []) if func_stack else (class_stack, func_stack)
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
                name=called,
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
        return [(child, class_stack, func_stack, False) for child in node.children]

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
        stated = node.child_by_field_name("value") if node.type == "type_alias_declaration" else None
        for part in (stated.named_children if stated is not None and stated.type == "intersection_type" else [stated]):
            if part is not None and part.type == "object_type":
                body = part
        if stated is not None and stated.type != "object_type":     # type Shape = Circle | Square
            result.value_notes.append((f"{qualname}.__classbody__", "|", annotation(stated)))
        if node.type != "enum_declaration" and body is not None:
            inner = class_stack + [name]
            return [(child, inner, func_stack, False) for child in body.named_children
                    if child.type in _SIGNATURE_NODES or child.type == "property_signature"]
        return []

    if node.type == "property_signature":
        name_node, declared = node.child_by_field_name("name"), node.child_by_field_name("type")
        if class_stack and not func_stack and name_node is not None and declared is not None:
            result.value_notes.append((_scope_qualname(class_stack, func_stack), _text(name_node), annotation(declared)))
        return []

    if node.type in _SIGNATURE_NODES and class_stack and not func_stack:
        # An interface's or abstract class's method: no body, but calls through the type
        # land here, and an implementation's override is linked to it.
        name_node = node.child_by_field_name("name")
        if name_node is not None and not _is_overload(node, _text(name_node)):
            params, param_types = _extract_params(node)
            result.functions.append(FunctionDef(
                name=_text(name_node), file_path=rel_path,
                start_line=node.start_point[0] + 1, end_line=node.end_point[0] + 1,
                docstring=_jsdoc(node), is_method=True, class_name=class_stack[-1],
                qualname=".".join(class_stack + [_text(name_node)]),
                params=params, param_types=param_types, return_annotation=_return_type(node)))
            _note_function(node, result.functions[-1].qualname, result)
        return []

    if node.type in _FUNCTION_NODES:
        name_node = node.child_by_field_name("name")
        # `'page.open'() {}` and `[Symbol.iterator]() {}` have no name a call could write.
        func_name = _text(name_node) if name_node is not None and name_node.type not in (
            "string", "computed_property_name", "number") else None

        given_by = None
        if func_name is None or node.type in FUNCTIONS:
            given, given_by = _given_name(node, node.parent)
            # memo(function Inner() {}): called by the outer name
            func_name = given if given and not (given == "default" and func_name) else func_name
        handed = [(name, own.chain(chain)) for name, chain in handed_in(node)] if func_name is None else []
        if func_name is not None:
            own.defines(func_name)
        own.enter(node, named=func_name is not None)
        put_on = commonjs.owner_of(node) if func_name is not None and not class_stack and not func_stack else ""
        if put_on:
            if put_on in result.member_of:
                class_stack = result.member_of[put_on].split(".")
            elif put_on.rpartition(".")[0] in ("", "module"):         # `this` in app.init is app
                result.value_notes.append((func_name, "self", (put_on.rpartition(".")[2],)))
        if func_name is None:
            result.value_notes.extend((_scope_qualname(class_stack, func_stack), own.name(name), chain)
                                      for name, chain in handed)
        else:
            if func_stack:
                qualname = f"{func_stack[-1]}.<locals>.{func_name}"
            else:
                qualname = ".".join(class_stack + [func_name])

            params, param_types = _extract_params(node)
            if qualname in result.prototypes:                # function Reply () {}, Reply.prototype.send = …
                result.classes.append(ClassDef(
                    name=func_name, file_path=rel_path, start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1, docstring=_jsdoc(node), qualname=qualname,
                    bases=result.prototypes[qualname], decorators=[]))
                class_stack, func_name, qualname = [func_name], "constructor", f"{func_name}.constructor"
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
                decorators=_accessor(node, func_name),
            ))
            result.bound.setdefault(qualname, set()).update(bound.javascript(node))
            _note_function(node, qualname, result, given_by)
            if exported and not class_stack:
                result.exports.append(func_name)

            inner = func_stack + [qualname]
            return [(child, class_stack, inner, False) for child in node.children]

    if node.type == "import_statement":
        result.imports.extend(_import_from_statement(node, rel_path))
        return []

    if node.type in ("variable_declarator", "assignment_expression", "for_in_statement"):
        where = _scope_qualname(class_stack, func_stack)
        told = docs.type_above(node) if result.language == "javascript" and node.type != "for_in_statement" else None
        target = node.child_by_field_name("name" if node.type == "variable_declarator" else "left")
        for name, chain in bindings(target, [told]) if told else assigned(node):
            chain = own.chain(chain)
            result.value_notes.append((where, own.name(name) if node.type == "assignment_expression"
                                       else own.declare(name), chain))

    if node.type in ("public_field_definition", "field_definition") and class_stack:
        name_node = node.child_by_field_name("name") or node.child_by_field_name("property")
        declared, value = node.child_by_field_name("type"), node.child_by_field_name("value")
        if name_node is not None and (value is None or value.type not in _FUNCTION_NODES):
            where = ".".join(class_stack) + ".__classbody__"
            told = docs.type_above(node) if declared is None and result.language == "javascript" else None
            for chain in [annotation(declared)] if declared is not None else [told] if told else chains_of(value):
                result.value_notes.append((where, _text(name_node), chain))

    if node.type == "binary_expression" and (told := narrowed(node)):
        result.value_notes.append((_scope_qualname(class_stack, func_stack), own.name(told[0]), told[1]))

    if node.type == "object" and not func_stack and not class_stack and (api := _object_api(node)):
        holder = node.parent
        while holder.type != "variable_declarator":
            holder = holder.parent
        result.classes.append(ClassDef(
            name=api, file_path=rel_path, start_line=holder.start_point[0] + 1, end_line=node.end_point[0] + 1,
            docstring=_jsdoc(holder.parent), qualname=api, bases=[], decorators=["object"]))
        where = f"{api}.__classbody__"
        for pair in (child for child in node.named_children if child.type == "pair"):
            key, value = pair.child_by_field_name("key"), pair.child_by_field_name("value")
            if key is not None and value is not None and value.type not in _FUNCTION_NODES:
                result.value_notes.extend((where, _text(key), chain) for chain in chains_of(value))
        return [(child, [api], func_stack, False) for child in node.children]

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

    if node.type == "call_expression" and (module := commonjs.required(node)) is not None \
            and node.parent.type != "variable_declarator":
        # require('./reply').send, module.exports = { reply: require('./reply') }
        result.imports.append(ImportRef(rel_path, module, alias=module_name(module), imported_name=None))

    if node.type == "call_expression" and _is_dynamic_import(node):
        # `lazy(() => import('./page'))`: the page's default export is used here.
        module = imported_module(node)
        if module:
            # `const {open} = await import('./page')`: a value too, the module itself.
            result.imports.append(ImportRef(rel_path, module, alias=module_name(module), imported_name=None))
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
            function = node.child_by_field_name("function")
            what = [own.chain(chain) for chain in chains_of(function)] if function.type == "member_expression" \
                else [(name,)] if (name := own.name(callee_expr)) != callee_expr else []
            result.calls.append(CallEdge(
                caller_qualname=_scope_qualname(class_stack, func_stack),
                callee_expr=callee_expr,
                file_path=rel_path,
                line=node.start_point[0] + 1,
                column=column,
                flow=_flow_context(node, ancestors) if func_stack else FlowContext(),
                chain=what[0] if len(what) == 1 else None,
                local=own.hides(callee_expr.partition(".")[0]),
            ))

    if node.type == "return_statement" and func_stack and _returns_from_named(ancestors):
        value = next(iter(node.named_children), None)
        result.value_notes.extend((func_stack[-1], "return", own.chain(chain)) for chain in chains_of(value))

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

    if node.type == "member_expression":
        _note_read(node, _scope_qualname(class_stack, func_stack), result, own)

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

    if node.type in ("identifier", "shorthand_property_identifier"):
        # At the top of a file too: `routes = [{element: <Home />}]`, `on("click", submit)`.
        name = _text(node)
        parent = node.parent
        skip = (
            len(name) < 2
            or name in _JS_NOISE
            or (parent is not None and parent.type == "member_expression"
                and _text(parent.child_by_field_name("property")) != "bind")    # onError: log.bind(this)
            or (parent is not None and parent.type in (
                "function_declaration", "function_signature", "class_declaration",
                "method_definition", "formal_parameters", "required_parameter",
                "optional_parameter", "import_specifier", "export_specifier", "export_statement",
                "namespace_import", "import_clause", "property_identifier",
            ))
            or (parent is not None and parent.type == "variable_declarator"
                and same_node(parent.child_by_field_name("name"), node))
            or (parent is not None and parent.type == "new_expression")
            or (parent is not None and parent.type == "call_expression"
                and (fn := parent.child_by_field_name("function")) is not None
                and fn.start_point == node.start_point)
        )
        if not skip and not own.hides(name):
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
    if language == "javascript":
        commonjs.read(tree.root_node, source_bytes, result)
        docs.read(source_bytes, result, lambda text: [
            ref for node in parser.parse(text.encode()).root_node.named_children if node.type == "import_statement"
            for ref in _import_from_statement(node, rel_path)])
    _walk(tree.root_node, result, rel_path, class_stack=[], func_stack=[])
    return result
