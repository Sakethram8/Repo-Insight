"""CommonJS files: what `module.exports` and `exports.x = …` hand out, and classes written as a
function with a prototype.

    function Reply () { … }                       a class, and its constructor
    Reply.prototype.send = function () { … }      its method
    module.exports = { Reply, build: make }       exports, as `export { Reply, make as build }`
    var app = module.exports = {}                 `app` is another name for the exports
    app.init = function () { this.listen() }      a function of the file; `this` is the exports
    var utils = {}; utils.trim = function () {}   an object kept as a class, as `{ trim () {} }` is

Half of what npm serves is written this way: of fastify's 9,034 calls the map linked 755."""
from __future__ import annotations

import re
from typing import Iterator, Optional

from ..model import ClassDef, ImportRef, ParsedFile
from .flow import same_node
from .js_values import FUNCTIONS, OTHER, chains_of

CLASSES = ("class", "class_declaration")
EXPORTS = ("exports", "module.exports")
_BLOCKS = ("statement_block", "if_statement", "else_clause", "try_statement", "program")
_GATHERS = re.compile(r"(?:^|\.)_?(?:assign|freeze|extend|merge\w*)$")
_WORD = re.compile(r"[A-Za-z_$][\w$]*$")


def _text(node) -> str:
    return node.text.decode("utf-8", errors="replace") if node is not None else ""


def _place(node) -> str:
    """"Reply.prototype" as written; "" for anything longer than names and dots."""
    return _text(node) if node is not None and node.type in ("identifier", "member_expression") \
        and node.end_byte - node.start_byte < 200 else ""


def _at_top(statement) -> bool:
    node = statement.parent
    while node is not None and node.type in _BLOCKS:
        if node.type == "program":
            return True
        node = node.parent
    return False


def places(node) -> list[str]:
    """Where a value at the top of a file is put: ["exports", "module.exports", "app"] for
    the object of `var app = module.exports = exports = {}`. [] for any other value."""
    out, below, up = [], node, node.parent
    while up is not None:
        if up.type == "assignment_expression" and same_node(up.child_by_field_name("right"), below):
            out.append(_place(up.child_by_field_name("left")))
        elif up.type == "arguments" and up.parent is not None and up.parent.type == "call_expression":
            # Object.assign(Reply.prototype, { … }): put into the first one too.
            call = up.parent
            if not _GATHERS.search(_place(call.child_by_field_name("function"))):
                return []
            first = next(iter(up.named_children), None)
            if first is not None and not same_node(first, below) and first.type == "member_expression":
                out.append(_place(first))
            up = call
        elif up.type == "variable_declarator":
            out.append(_place(up.child_by_field_name("name")))
            return out if up.parent is not None and _at_top(up.parent) else []
        elif up.type == "expression_statement":
            return out if _at_top(up) else []
        elif up.type != "parenthesized_expression":
            return []
        below, up = up, up.parent
    return []


def member(node) -> tuple[Optional[str], str]:
    """(name, what it is put on) for a function or class put on something at the top of a
    file: ("send", "Reply.prototype"). ("default", "module.exports") when it is all a file exports."""
    found = places(node)
    for place in found:
        owner, _, name = place.rpartition(".")
        if owner and place != "module.exports" and _WORD.match(name) and name != "prototype":
            return name, owner
    return ("default", "module.exports") if "module.exports" in found else (None, "")


def gathered(node) -> Optional[str]:
    """What the functions in this object literal are put on: "module.exports", "Reply.prototype"."""
    if node is None or node.type != "object":
        return None
    return next((place for place in places(node) if place in EXPORTS or place.endswith(".prototype")), None)


def owner_of(function) -> str:
    """What a function is put on, by assignment or in an object: see member and gathered."""
    parent = function.parent
    if function.type == "method_definition":
        return gathered(parent) or ""
    if parent is not None and parent.type == "pair":
        return gathered(parent.parent) or ""
    return member(function)[1]


def required(node) -> Optional[str]:
    """"./lib" for `require("./lib")`."""
    if node is None or node.type != "call_expression" or _text(node.child_by_field_name("function")) != "require":
        return None
    arguments = node.child_by_field_name("arguments")
    literal = next((one for one in arguments.named_children if one.type == "string"), None) if arguments else None
    return _text(literal).strip("'\"`") if literal is not None else None


# -- the top of a file ---------------------------------------------------------

def _statements(root) -> Iterator:
    pending = list(reversed(root.named_children))
    while pending:
        node = pending.pop()
        if node.type in _BLOCKS:
            pending.extend(reversed(node.named_children))
        else:
            yield node


def _settled(node):
    """The value at the end of `a = b = (value)`."""
    while node is not None and node.type in ("assignment_expression", "parenthesized_expression"):
        node = node.child_by_field_name("right") if node.type == "assignment_expression" \
            else next(iter(node.named_children), None)
    return node


class _Top:
    """What the statements at the top of a CommonJS file say."""

    def __init__(self, root, result: ParsedFile):
        self.result, self.assigned, self.calls = result, [], []      # assigned: ([place, …], value)
        self.functions, self.classes, self.held = set(), set(), {}   # held: variable → its value
        for statement in _statements(root):
            if statement.type in ("function_declaration", "generator_function_declaration"):
                self.functions.add(_text(statement.child_by_field_name("name")))
            elif statement.type == "class_declaration":
                self.classes.add(_text(statement.child_by_field_name("name")))
            elif statement.type in ("variable_declaration", "lexical_declaration"):
                for one in statement.named_children:
                    value = _settled(one.child_by_field_name("value")) if one.type == "variable_declarator" else None
                    if value is None:
                        continue
                    name = _place(one.child_by_field_name("name"))
                    self.held[name] = value
                    if value.type in FUNCTIONS:
                        self.functions.add(name)
                    if one.child_by_field_name("value").type == "assignment_expression":
                        self.assigned.append((places(value), value))
            elif statement.type == "expression_statement" and statement.named_children:
                value = statement.named_children[0]
                if value.type == "assignment_expression":
                    value = _settled(value)
                    self.assigned.append((places(value) if value is not None else [], value))
                elif value.type == "call_expression":
                    self.calls.append(value)

    def read(self) -> None:
        self._prototypes()
        self._exports()
        self._objects()

    def _exports(self) -> None:
        exported = [(found, value) for found, value in self.assigned
                    if any(place in EXPORTS or place.startswith(("exports.", "module.exports.")) for place in found)]
        if not exported:
            return
        self.result.api_names.add("exports")
        for found, value in exported:
            if "module.exports" in found:
                self._whole(value, [place for place in found if place and "." not in place])
        names = {*EXPORTS, *self.result.api_names, self.result.default_export}
        for found, value in self.assigned:
            for place in found:
                owner, _, name = place.rpartition(".")
                if owner in names and place != "module.exports" and _WORD.match(name) and name != "prototype":
                    self._one(name, value)

    # -- classes -----------------------------------------------------------------

    def _prototypes(self) -> None:
        bases: dict[str, list[str]] = {}

        def add(place: str, base: str = "") -> None:
            name = place.partition(".prototype")[0] if ".prototype" in place else place
            if name in self.functions:
                known = bases.setdefault(name, [])
                if base and base not in known:
                    known.append(base)

        for found, value in self.assigned:
            for place in found:
                if place.endswith(".prototype"):               # Reply.prototype = Object.create(Base.prototype)
                    add(place, self._base(value))
                elif ".prototype." in place and place.count(".") == 2:
                    add(place)
        for call in self.calls:
            callee = _place(call.child_by_field_name("function"))
            given = [one for one in call.child_by_field_name("arguments").named_children if one.type != "comment"]
            first, second = (_place(one) for one in (given + [None, None])[:2])
            if callee.rpartition(".")[2] == "inherits" and first and second:
                add(first, second)
            elif callee == "Object.setPrototypeOf" and first.endswith(".prototype") and second.endswith(".prototype"):
                add(first, second[:-len(".prototype")])
            elif first.endswith(".prototype") and _GATHERS.search(callee):
                add(first)
        self.result.prototypes = bases
        for name in {*bases, *self.classes}:
            self.result.member_of.update({name: name, f"{name}.prototype": name})

    @staticmethod
    def _base(value) -> str:
        if value is None or value.type not in ("call_expression", "new_expression"):
            return ""
        if value.type == "new_expression":
            return _place(value.child_by_field_name("constructor"))
        first = next(iter(value.child_by_field_name("arguments").named_children), None)
        place = _place(first)
        return place[:-len(".prototype")] if place.endswith(".prototype") else ""

    def _objects(self) -> None:
        """`const webidl = { errors: {} }; webidl.errors.exception = function …`"""
        result = self.result
        for found, value in self.assigned:
            for place in found:
                owner, _, name = place.rpartition(".")
                root, _, rest = owner.partition(".")
                if value is None or not root or ".prototype" in place or "." in rest or place == "module.exports" \
                        or owner in result.member_of or not _WORD.match(name):
                    continue
                held = self.held.get(root)
                ours = root in result.api_names                 # exports.utils.trim = …: `utils` of the file
                if value.type not in FUNCTIONS or (ours and not rest) or not (ours or (
                        held is not None and (held.type == "object" or _text(held).startswith("Object.create(")))):
                    continue
                at = held if held is not None else value
                if not ours and root not in result.member_of:
                    result.member_of[root] = root
                    if not _is_object_api(held):               # else the walk makes it, see _object_api
                        self._made(root, at)
                        for one in held.named_children if held.type == "object" else ():
                            if one.type == "pair":
                                result.value_notes.extend(
                                    (f"{root}.__classbody__", _text(one.child_by_field_name("key")), chain)
                                    for chain in chains_of(one.child_by_field_name("value")) if chain != OTHER)
                if rest:
                    result.member_of[owner] = rest if ours else owner
                    self._made(result.member_of[owner], at)
        for found, value in self.assigned:
            for place in found:
                owner, _, name = place.rpartition(".")
                if owner in result.member_of and value is not None and value.type not in FUNCTIONS and _WORD.match(name):
                    result.value_notes.extend((f"{result.member_of[owner]}.__classbody__", name, chain)
                                              for chain in chains_of(value) if chain != OTHER)

    def _made(self, qualname: str, at) -> None:
        self.result.classes.append(ClassDef(
            name=qualname.rpartition(".")[2], file_path=self.result.file_path, start_line=at.start_point[0] + 1,
            end_line=at.end_point[0] + 1, docstring=None, qualname=qualname, bases=[], decorators=["object"]))

    # -- exports -----------------------------------------------------------------

    def _reexport(self, module: str, name: Optional[str], alias: Optional[str] = None) -> None:
        self.result.imports.append(ImportRef(self.result.file_path, module, alias=alias, imported_name=name, reexport=True))

    def _whole(self, value, also: list[str]) -> None:
        """`module.exports = value`; *also*: variables given the same value."""
        result = self.result
        if value is None:
            return
        held = self.held.get(_text(value)) if value.type == "identifier" else None
        if value.type == "identifier" and (module := required(held)):
            value = held
        if (module := required(value)) is not None:
            self._reexport(module, "*")
            self._reexport(module, None, "module.exports")
        elif value.type == "object":
            result.api_names.update(also)
            self._object(value)
        elif value.type == "identifier":
            name = _text(value)
            if held is None or held.type in FUNCTIONS or held.type in CLASSES or _is_object_api(held):
                result.default_export = result.default_export or name
            else:
                result.api_names.add(name)                     # var res = Object.create(…); module.exports = res
                if held.type == "object":
                    self._object(held)
                result.value_notes.append(("<module>", "module.exports", (name,)))
        elif value.type in FUNCTIONS or value.type in CLASSES:
            name = value.child_by_field_name("name")
            result.default_export = result.default_export or (_text(name) if name is not None else "default")
        elif value.type == "call_expression" and _GATHERS.search(_place(value.child_by_field_name("function"))):
            for one in value.child_by_field_name("arguments").named_children:
                if one.type in ("identifier", "object"):
                    self._whole(one, [])
        else:
            result.api_names.update(also)
            result.value_notes.extend(("<module>", "module.exports", chain) for chain in chains_of(value))

    def _object(self, value) -> None:
        for one in value.named_children:
            if one.type == "shorthand_property_identifier":
                self._one(_text(one), one)
            elif one.type == "pair" and _WORD.match(key := _text(one.child_by_field_name("key")).strip("'\"")):
                self._one(key, _settled(one.child_by_field_name("value")))
            elif one.type == "method_definition":
                name = _text(one.child_by_field_name("name"))
                given = _given_back(one) if any(child.type == "get" for child in one.children) else None
                self._one(name, given if required(given) or (given is not None and given.type == "identifier") else one)
            elif one.type == "spread_element" and one.named_children:
                spread = one.named_children[0]
                held = self.held.get(_text(spread)) if spread.type == "identifier" else None
                if (module := required(spread) or required(held)) is not None:
                    self._reexport(module, "*")

    def _one(self, name: str, value) -> None:
        """`exports.name = value`."""
        result = self.result
        if value is None or not _WORD.match(name):
            return
        if value.type in ("identifier", "shorthand_property_identifier"):
            if name == "default":
                result.default_export = result.default_export or _text(value)
            elif _text(value) != name:
                result.export_aliases[name] = _text(value)
        elif (module := required(value)) is not None:
            self._reexport(module, None, name)
            return
        elif value.type == "member_expression" and (module := required(value.child_by_field_name("object"))) is not None:
            self._reexport(module, _text(value.child_by_field_name("property")), name)
            return
        elif value.type in CLASSES and (own := value.child_by_field_name("name")) is not None:
            if _text(own) != name:
                result.export_aliases[name] = _text(own)
        elif value.type not in FUNCTIONS and value.type not in CLASSES and value.type != "method_definition":
            result.value_notes.extend(("<module>", name, chain) for chain in chains_of(value))
        if name not in result.exports and name != "default":
            result.exports.append(name)


def _is_object_api(value) -> bool:
    return value.type == "object" and any(
        child.type == "method_definition" or (child.type == "pair" and (held := child.child_by_field_name("value"))
                                              is not None and held.type in FUNCTIONS) for child in value.named_children)


def _given_back(method):
    """`x` of `get name () { return x }`."""
    body = method.child_by_field_name("body")
    only = body.named_children[0] if body is not None and len(body.named_children) == 1 else None
    return only.named_children[0] if only is not None and only.type == "return_statement" and only.named_children else None


def read(root, source: bytes, result: ParsedFile) -> None:
    """Note what a JavaScript file says at its top, before it is walked."""
    if b"exports" in source or b".prototype" in source or b"inherits" in source:
        _Top(root, result).read()
