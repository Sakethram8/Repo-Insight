# parse/go.py
"""Go source → ParsedFile (tree-sitter-go).

    package store                         ParsedFile.package = "store"
    import m "example.com/shop/model"     ImportRef(module="example.com/shop/model", alias="m")
    type Repo interface { Find(…) … }     ClassDef("Repo", decorators=["interface"]) + method Repo.Find
    type MemRepo struct { log Logger }    ClassDef("MemRepo", decorators=["struct"]); field_types
    type ID string                        ClassDef("ID", decorators=["type"])
    func New() *MemRepo                   FunctionDef("New")
    func (r *MemRepo) Find(…)             FunctionDef("MemRepo.Find", is_method, class_name="MemRepo")

Calls are kept as written, except that a call through the method's receiver is written
`@MemRepo.Find` (or `@MemRepo.log.Printf`): the receiver's name is only known here.
Package-qualified calls (`m.New()`), calls through typed parameters and fields, and
interface satisfaction are resolved once every file of the module is known
(languages/go.py). A composite literal (`&MemRepo{…}`) counts as constructing its type.
"""
from __future__ import annotations

from typing import Optional

from ..model import CallEdge, ClassDef, FunctionDef, ImportRef, ParsedFile
from . import bound
from .go_values import annotation, assigned, chains_of, handed_on, instantiated, parameters, switched
from .js_values import Scopes


def _text(node) -> str:
    return node.text.decode("utf-8", "replace") if node is not None else ""


def _doc(node) -> Optional[str]:
    """The `//` comment lines directly above a declaration."""
    lines = []
    prev = node.prev_sibling
    end = node.start_point[0]
    while prev is not None and prev.type == "comment" and prev.end_point[0] == end - 1:
        lines.append(_text(prev).lstrip("/").strip())
        end = prev.start_point[0]
        prev = prev.prev_sibling
    return "\n".join(reversed(lines)) or None


def type_name(text: str) -> str:
    """`*store.Repo[T]` → `store.Repo`: the named type behind pointers, slices and generics."""
    text = text.strip()
    while text.startswith(("*", "[]", "...")):
        text = text[1:] if text[0] == "*" else text[2:] if text.startswith("[]") else text[3:]
    if text.startswith("map[") or text.startswith(("func", "chan", "struct", "interface")):
        return ""
    return text.split("[", 1)[0].strip()


def _params(node) -> tuple[list[str], dict[str, str]]:
    names, types = [], {}
    if node is None:
        return names, types
    for decl in node.named_children:
        if decl.type not in ("parameter_declaration", "variadic_parameter_declaration"):
            continue
        type_node = decl.child_by_field_name("type")
        for child in decl.named_children:
            if child.type == "identifier":
                names.append(_text(child))
                if type_node is not None:
                    types[_text(child)] = _text(type_node)
    return names, types


def _import_alias(path: str) -> str:
    """The name a package is used by when imported without an alias: its last path
    element, skipping a major-version suffix (`/v2`) and a `go-` prefix."""
    parts = [p for p in path.split("/") if p]
    last = parts[-1] if parts else path
    if len(parts) > 1 and last.startswith("v") and last[1:].isdigit():
        last = parts[-2]
    return last.removeprefix("go-").replace("-", "_").replace(".", "_")


class _Calls:
    def __init__(self, result: ParsedFile, rel_path: str):
        self.result, self.rel_path = result, rel_path

    def collect(self, body, caller: str, receiver: Optional[tuple[str, str]]) -> None:
        stack, own, notes = [body], Scopes(), self.result.value_notes
        while stack:
            node = stack.pop()
            own.reach(node.start_byte)
            if node.type == "call_expression":
                function = node.child_by_field_name("function")
                expr = self._callee(function, receiver)
                chain = None
                if function is not None and function.type == "selector_expression":
                    # `NewRouter().Handle()` too, though no name stands for its receiver.
                    chain = next(iter(chains_of(function)), None)
                    expr = expr or "".join(_text(function).split())[:120]
                elif expr and own.name(expr) != expr:
                    chain = (expr,)
                if expr:
                    self._add(caller, expr, node, own.chain(chain) if chain is not None else None,
                              own.name(expr) != expr or expr in self.result.bound.get(caller, ()))
            elif node.type == "type_conversion_expression" and (function := instantiated(node)) is not None:
                self._add(caller, _text(function), node, next(iter(chains_of(function)), None))
            elif node.type == "composite_literal":
                kind = node.child_by_field_name("type")
                if kind is not None and kind.type in ("type_identifier", "qualified_type", "generic_type"):
                    name = type_name(_text(kind))
                    if name:
                        self._add(caller, name, node)
            elif node.type == "func_literal":
                # A closure's calls belong to the function around it; its names are its own.
                given = dict(parameters(node.child_by_field_name("parameters")))
                own.enter(node, named=False, names=set(given))
                notes.extend((caller, own.name(name), chain) for name, chain in given.items())
            elif node.type == "type_switch_statement":
                notes.extend((caller, own.declare(name), chain) for name, chain in switched(node))
            elif node.type in ("short_var_declaration", "var_spec", "range_clause", "assignment_statement",
                               "receive_statement"):
                for name, chain in assigned(node):
                    chain = own.chain(chain)
                    notes.append((caller, own.name(name) if node.type == "assignment_statement"
                                  else own.declare(name), chain))
            elif node.type in ("identifier", "selector_expression"):
                chain = handed_on(node)
                if chain is not None:
                    self.result.attr_reads.setdefault((caller, own.chain(chain)), node.start_point[0] + 1)
            stack.extend(reversed(node.named_children))

    def _callee(self, node, receiver) -> Optional[str]:
        if node is None:
            return None
        if node.type == "identifier":
            return _text(node)
        if node.type == "selector_expression":
            text = _text(node).replace("\n", "").replace(" ", "").replace("\t", "")
            if not all(part.replace("_", "a").isalnum() for part in text.split(".")):
                return None                    # f().x(), a[i].x(): the receiver is not a name
            head, _, rest = text.partition(".")
            if receiver is not None and head == receiver[0]:
                return f"@{receiver[1]}.{rest}"
            return text
        if node.type == "generic_type" or node.type == "index_expression":
            return self._callee(node.named_children[0] if node.named_children else None, receiver)
        return None

    def _add(self, caller: str, expr: str, node, chain=None, local=False) -> None:
        plain = node.type == "call_expression" and "." not in expr     # client.New() may name a package
        self.result.calls.append(CallEdge(caller_qualname=caller, callee_expr=expr, local=plain and local,
                                          file_path=self.rel_path, line=node.start_point[0] + 1,
                                          column=node.start_point[1], chain=chain))


def parse_go(source_bytes: bytes, rel_path: str, parser) -> ParsedFile:
    tree = parser.parse(source_bytes)
    root = tree.root_node
    result = ParsedFile(file_path=rel_path, language="go")
    if root.has_error:
        result.parse_error = None              # tree-sitter recovers; keep what parsed
    calls = _Calls(result, rel_path)

    for node in root.named_children:
        if node.type == "package_clause":
            result.package = _text(node.named_children[0]) if node.named_children else None
            result.docstring = _doc(node)
        elif node.type == "import_declaration":
            specs = [c for c in node.named_children if c.type == "import_spec"]
            for group in (c for c in node.named_children if c.type == "import_spec_list"):
                specs += [c for c in group.named_children if c.type == "import_spec"]
            for spec in specs:
                path_node = spec.child_by_field_name("path")
                path = _text(path_node).strip('"`')
                name_node = spec.child_by_field_name("name")
                alias = _text(name_node) if name_node is not None else _import_alias(path)
                if alias in ("_", "."):
                    alias = None if alias == "_" else "."
                result.imports.append(ImportRef(file_path=rel_path, module=path, alias=alias))
        elif node.type == "type_declaration":
            for spec in (c for c in node.named_children if c.type in ("type_spec", "type_alias")):
                _type_spec(spec, node, result, rel_path)
        elif node.type == "function_declaration":
            name = _text(node.child_by_field_name("name"))
            params, types = _params(node.child_by_field_name("parameters"))
            result.functions.append(FunctionDef(
                name=name, file_path=rel_path, start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1, docstring=_doc(node), is_method=False,
                class_name=None, qualname=name, params=params, param_types=types,
                return_annotation=_text(node.child_by_field_name("result")) or None))
            if name[:1].isupper():
                result.exports.append(name)
            _note_function(node, name, result)
            body = node.child_by_field_name("body")
            if body is not None:
                result.bound[name] = bound.go(node)
                calls.collect(body, name, None)
        elif node.type == "method_declaration":
            receiver = node.child_by_field_name("receiver")
            recv_name, recv_type = None, None
            for decl in (receiver.named_children if receiver is not None else []):
                if decl.type == "parameter_declaration":
                    recv_type = type_name(_text(decl.child_by_field_name("type")))
                    names = [c for c in decl.named_children if c.type == "identifier"]
                    recv_name = _text(names[0]) if names else None
            if not recv_type:
                continue
            name = _text(node.child_by_field_name("name"))
            params, types = _params(node.child_by_field_name("parameters"))
            result.functions.append(FunctionDef(
                name=name, file_path=rel_path, start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1, docstring=_doc(node), is_method=True,
                class_name=recv_type, qualname=f"{recv_type}.{name}", params=params,
                param_types=types, return_annotation=_text(node.child_by_field_name("result")) or None))
            result.value_notes.extend((f"{recv_type}.{name}", one, chain) for one, chain in parameters(receiver))
            _note_function(node, f"{recv_type}.{name}", result)
            body = node.child_by_field_name("body")
            if body is not None:
                result.bound[f"{recv_type}.{name}"] = bound.go(node)
                calls.collect(body, f"{recv_type}.{name}",
                              (recv_name, recv_type) if recv_name and recv_name != "_" else None)
        elif node.type in ("var_declaration", "const_declaration"):
            calls.collect(node, "<module>", None)
    return result


def _note_function(node, qualname: str, result: ParsedFile) -> None:
    result.value_notes.extend((qualname, name, chain)
                              for name, chain in parameters(node.child_by_field_name("parameters")))
    results = node.child_by_field_name("result")
    if results is not None:
        result.value_notes.append((qualname, "return", annotation(results)))
        if results.type == "parameter_list":                # func open() (repo *Repo, err error)
            result.value_notes.extend((qualname, name, chain) for name, chain in parameters(results))


def _type_spec(spec, decl, result: ParsedFile, rel_path: str) -> None:
    name = _text(spec.child_by_field_name("name"))
    kind_node = spec.child_by_field_name("type")
    if not name or kind_node is None:
        return
    bases: list[str] = []
    kind = "type"
    methods = []
    if kind_node.type == "struct_type":
        kind = "struct"
        fields = next((c for c in kind_node.named_children if c.type == "field_declaration_list"), None)
        for field_decl in (fields.named_children if fields is not None else []):
            if field_decl.type != "field_declaration":
                continue
            names = [c for c in field_decl.named_children if c.type == "field_identifier"]
            field_type = field_decl.child_by_field_name("type")
            if not names and field_type is not None:          # an embedded type: its methods are promoted
                embedded = type_name(_text(field_type))
                if embedded:
                    bases.append(embedded)                    # languages/go.py reads these as embedded
                    for as_name in ("+", embedded.rpartition(".")[2]):
                        result.value_notes.append((f"{name}.__classbody__", as_name, annotation(field_type)))
            for field_name in names:
                result.value_notes.append((f"{name}.__classbody__", _text(field_name), annotation(field_type)))
                if field_type is not None and type_name(_text(field_type)):
                    result.field_types.append((name, _text(field_name), type_name(_text(field_type))))
    elif kind_node.type == "interface_type":
        kind = "interface"
        for element in kind_node.named_children:
            if element.type == "method_elem":
                methods.append(element)
            elif element.type in ("type_elem", "constraint_elem"):
                embedded = type_name(_text(element))
                if embedded and "|" not in embedded and "~" not in embedded:
                    bases.append(embedded)
    doc_node = decl if len([c for c in decl.named_children if c.type in ("type_spec", "type_alias")]) == 1 else spec
    result.classes.append(ClassDef(
        name=name, file_path=rel_path, start_line=spec.start_point[0] + 1, end_line=spec.end_point[0] + 1,
        docstring=_doc(doc_node), qualname=name, bases=bases, decorators=[kind]))
    if name[:1].isupper():
        result.exports.append(name)
    for element in methods:
        method = _text(element.child_by_field_name("name"))
        params, types = _params(element.child_by_field_name("parameters"))
        result.functions.append(FunctionDef(
            name=method, file_path=rel_path, start_line=element.start_point[0] + 1,
            end_line=element.end_point[0] + 1, docstring=_doc(element), is_method=True,
            class_name=name, qualname=f"{name}.{method}", params=params, param_types=types,
            return_annotation=_text(element.child_by_field_name("result")) or None))
        _note_function(element, f"{name}.{method}", result)
