# parse/js_values.py
"""What JavaScript and TypeScript names are made from, as the chains of py_values.py.

    this.client.get()          ("self", ".client", ".get", "()")
    new Runner(cfg)            ("Runner", "()")
    xs.map((x) => x.id)        x is ("xs", "[]")
    x: Map<string, Runner[]>   (":dict[str, list[Runner]]",)

Types are written down in Python's notation, so value_types.py reads both languages alike.
"""
from __future__ import annotations

from typing import Iterator, Optional

from .js_docs import cast
from .py_values import LONGEST, OTHER, Chain

FUNCTIONS = ("arrow_function", "function_expression", "function", "generator_function")

_LITERALS = frozenset({"string", "template_string", "number", "true", "false", "regex", "null", "undefined",
                       "unary_expression", "update_expression"})
_WRAPS = frozenset({"await_expression", "parenthesized_expression", "as_expression", "satisfies_expression",
                    "non_null_expression"})
_ITEMS = frozenset({"Array", "ReadonlyArray", "Set", "ReadonlySet", "WeakSet", "Iterable", "AsyncIterable",
                    "Iterator", "AsyncIterator", "IterableIterator", "Generator", "AsyncGenerator", "ArrayLike",
                    # `.current` / `.value` of a reference is its one item
                    "RefObject", "MutableRefObject", "Ref", "ShallowRef"})
_MAPS = frozenset({"Map", "ReadonlyMap", "WeakMap", "Record"})
_SAME = frozenset({"Promise", "PromiseLike", "Awaited", "Readonly", "Partial", "Required", "NonNullable", "Pick",
                   "Omit", "Exclude", "Extract", "MaybeRef", "PropsWithChildren", "Mutable"})
_PLAIN = {"string": "str", "number": "int", "boolean": "bool", "bigint": "int", "symbol": "str"}
# f(callback): the callback is given one item of what it is called on …
_EACH = frozenset({"map", "forEach", "filter", "some", "every", "flatMap", "find", "findIndex", "findLast",
                   "findLastIndex", "sort", "toSorted"})
_SAME_VALUE = frozenset({"useContext", "use", "structuredClone", "toRaw", "unref", "readonly"})
_REFERENCES = frozenset({"useRef", "createRef", "ref", "shallowRef", "useState"})
# const Name = wrapper((props) => …): Name is that function.
WRAPPERS = frozenset({"memo", "forwardRef", "useCallback", "observer", "cache", "debounce", "throttle", "useEvent",
                      "useEffectEvent", "defineComponent", "asyncHandler", "catchAsync"})


def _text(node) -> str:
    return node.text.decode("utf-8", errors="replace")


def _arguments(call) -> list:
    arguments = call.child_by_field_name("arguments")
    return [] if arguments is None else [child for child in arguments.named_children if child.type != "comment"]


def _step(chains: list[Chain], step: str) -> list[Chain]:
    return [chain if chain == OTHER else (*chain, step) for chain in chains if len(chain) < LONGEST]


def module_name(specifier: str) -> str:
    """The name the parser gives the module of `import("./page")`: none that code can write."""
    return f"module#{specifier}"


def imported_module(call) -> Optional[str]:
    """"./page" for `import("./page")` and `require("./page")`."""
    function = call.child_by_field_name("function")
    if function is None or not (function.type == "import" or _text(function) == "require"):
        return None
    literal = next((child for child in _arguments(call) if child.type == "string"), None)
    return _text(literal).strip("'\"`") if literal is not None else None


# -- values --------------------------------------------------------------------

def chains_of(node, depth: int = 0) -> list[Chain]:
    """The values *node* can be, as chains. [] when the text does not say."""
    if node is None or depth > LONGEST:
        return []
    kind = node.type
    if kind == "identifier":
        return [(_text(node),)]
    if kind == "this":
        return [("self",)]
    if kind == "super":
        return [("super", "()")]
    if kind == "member_expression":
        name = node.child_by_field_name("property")
        return _step(chains_of(node.child_by_field_name("object"), depth + 1), f".{_text(name)}") if name else []
    if kind == "call_expression":
        return _call(node, depth)
    if kind == "new_expression":
        return _new(node, depth)
    if kind == "subscript_expression":
        return _step(chains_of(node.child_by_field_name("object"), depth + 1), "[]")
    if kind in _WRAPS:
        parts = [part for part in node.named_children if part.type != "comment"]
        if kind == "as_expression" and len(parts) == 2 and parts[1].type not in ("predefined_type", "const"):
            return [annotation(parts[1])]
        if kind == "parenthesized_expression" and (told := cast(node)) is not None:
            return [told]
        return chains_of(parts[0], depth + 1) if parts else []
    if kind == "binary_expression":
        operator = node.child_by_field_name("operator")
        operator = _text(operator) if operator is not None else ""
        right = chains_of(node.child_by_field_name("right"), depth + 1) if operator in ("||", "??", "&&") else [OTHER]
        return (chains_of(node.child_by_field_name("left"), depth + 1) if operator in ("||", "??") else []) + right
    if kind == "ternary_expression":
        return (chains_of(node.child_by_field_name("consequence"), depth + 1)
                + chains_of(node.child_by_field_name("alternative"), depth + 1))
    if kind == "assignment_expression":
        return chains_of(node.child_by_field_name("right"), depth + 1)
    if kind == "array":
        first = next((child for child in node.named_children if child.type != "comment"), None)
        if first is not None and first.type == "spread_element" and first.named_children:
            return chains_of(first.named_children[0], depth + 1)
        return [("{", chain) for chain in chains_of(first, depth + 1)]
    if kind in _LITERALS:
        return [OTHER]
    return []


def _new(node, depth: int) -> list[Chain]:
    made = node.child_by_field_name("constructor")
    if made is None:
        return []
    generic, name = node.child_by_field_name("type_arguments"), _text(made)
    if name in _MAPS or name in _ITEMS:
        if generic is not None:
            return [(f":{_generic(name, generic.named_children, 0)}",)]
        arguments = _arguments(node)
        return chains_of(arguments[0], depth + 1) if arguments and name not in _MAPS else []
    return _step(chains_of(made, depth + 1), "()") if made.type in ("identifier", "member_expression") else []


def _returned(function, depth: int) -> list[Chain]:
    """What the callback `(x) => expression` gives back, its x replaced by what it is handed;
    [] for a function with a body of statements."""
    body = function.child_by_field_name("body") if function.type == "arrow_function" else None
    if body is None or body.type == "statement_block":
        return []
    given: dict[str, list[Chain]] = {name: [] for one in _targets(function) for name, _ in bindings(one, [OTHER])}
    for name, chain in handed_in(function):
        given.setdefault(name, []).append(chain)
    out = []
    for chain in chains_of(body, depth + 1):
        out += [(*held, *chain[1:]) for held in given[chain[0]]] if chain[0] in given else [chain]
    return [chain for chain in out if len(chain) <= LONGEST]


def _targets(function) -> list:
    """The names or patterns a function's parameters are written as."""
    given = function.child_by_field_name("parameters")
    if given is None:
        one = function.child_by_field_name("parameter")
        return [one] if one is not None else []
    return [one.child_by_field_name("pattern") or one for one in given.named_children if one.type != "comment"]


class Scopes:
    """The names unnamed callbacks have of their own.

    Only named functions are nodes, so a callback's names are noted under the function (or
    file) around it. A test file has a hundred `it("…", () => { const client = … })`: each
    `client` is another one, written down as client@<where the callback starts>."""

    def __init__(self) -> None:
        self._open: list[tuple[int, Optional[int], set[str]]] = []      # (end, start, names)
        self._functions: set[str] = set()                               # those, as name() has them, that are nodes

    def reach(self, position: int) -> None:
        """The walk, in document order, has come to *position*."""
        while self._open and self._open[-1][0] <= position:
            self._open.pop()

    def enter(self, function, named: bool, names: Optional[set[str]] = None) -> None:
        if named and not self._open:
            return                                        # its names are its own already
        if names is None:
            names = {name for one in _targets(function) for name, _ in bindings(one, [OTHER])}
        self._open.append((function.end_byte, None if named else function.start_byte, names))

    def declare(self, name: str) -> str:
        if self._open and not name.startswith("self."):
            self._open[-1][2].add(name)
        return self.name(name)

    def name(self, name: str) -> str:
        for _, start, names in reversed(self._open):
            if name in names:
                return name if start is None else f"{name}@{start}"
        return name

    def defines(self, name: str) -> None:
        """`const read = useCallback(() => …)`: *name* holds a function that is a node."""
        self._functions.add(self.name(name))

    def hides(self, name: str) -> bool:
        """Whether *name* is a callback's own value here, and no function of the file."""
        own = self.name(name)
        return own != name and own not in self._functions

    def chain(self, chain: Chain) -> Chain:
        if not self._open:
            return chain
        if chain[0] == "{":
            return ("{", self.chain(chain[1]), *chain[2:])
        return (self.name(chain[0]), *chain[1:])


def _call(node, depth: int) -> list[Chain]:
    module = imported_module(node)
    if module is not None:
        return [(module_name(module),)]
    function = node.child_by_field_name("function")
    if function is None:
        return []
    arguments = _arguments(node)
    first = arguments[0] if arguments else None
    if function.type == "member_expression":
        name = _text(function.child_by_field_name("property"))
        owner = function.child_by_field_name("object")
        if owner is not None and owner.type == "identifier":
            if (_text(owner), name) in (("Object", "values"), ("Array", "from"), ("Object", "assign"),
                                        ("Object", "freeze"), ("Promise", "resolve")) and first is not None:
                return chains_of(first, depth + 1)
        if name == "bind":                                 # this.send.bind(this): the same function
            return chains_of(owner, depth + 1)
        if first is not None and first.type in FUNCTIONS:
            if name == "map":
                return [("{", chain) for chain in _returned(first, depth)]
            if name == "then":
                return _returned(first, depth)
    else:
        name = _text(function)
        generic = node.child_by_field_name("type_arguments")
    if name in _REFERENCES or name in ("createContext", "useMemo", "useContext") or name in _SAME_VALUE:
        generic = node.child_by_field_name("type_arguments")
        if generic is not None and generic.named_children:
            inner = _pythonic(generic.named_children[0], 0)
            return [(f":tuple[{inner}, None]" if name == "useState" else
                     f":list[{inner}]" if name in _REFERENCES else f":{inner}",)]
        if name == "useMemo" and first is not None and first.type in FUNCTIONS:
            return _returned(first, depth)
        if name in _SAME_VALUE or name == "createContext":
            return chains_of(first, depth + 1)
        if name in _REFERENCES and name != "useState":
            return [("{", chain) for chain in chains_of(first, depth + 1)]
    return _step(chains_of(function, depth + 1), "()")


# -- types ---------------------------------------------------------------------

def annotation(node) -> Chain:
    """A type as an annotation chain, in Python's notation: `Foo[]` is (":list[Foo]",)."""
    if node.type == "type_annotation" and node.named_children:
        node = node.named_children[0]
    return (":" + _pythonic(node, 0),)


def _pythonic(node, depth: int) -> str:
    if depth > 8:
        return "None"
    kind, parts = node.type, [child for child in node.named_children if child.type != "comment"]
    inner = lambda one: _pythonic(one, depth + 1)
    if kind in ("type_identifier", "nested_type_identifier", "identifier"):
        return _text(node)
    if kind == "predefined_type":
        return _PLAIN.get(_text(node), "None")
    if kind == "generic_type" and parts:
        arguments = next((child for child in parts if child.type == "type_arguments"), None)
        return _generic(_text(parts[0]), arguments.named_children if arguments is not None else [], depth)
    if kind == "array_type" and parts:
        return f"list[{inner(parts[0])}]"
    if kind == "tuple_type" and parts:
        return f"tuple[{', '.join(inner(part) for part in parts)}]"
    if kind in ("union_type", "intersection_type") and parts:
        return " | ".join(inner(part) for part in parts)
    if kind in ("parenthesized_type", "readonly_type", "optional_type", "type_annotation", "required_parameter",
                "rest_type") and parts:
        return inner(parts[-1])
    if kind == "this_type" or kind == "this":
        return "Self"
    if kind == "type_query" and parts and parts[0].type == "identifier":
        return f"type[{_text(parts[0])}]"
    return "None"


def _generic(name: str, arguments: list, depth: int) -> str:
    inside = [_pythonic(one, depth + 1) for one in arguments if one.type != "comment"]
    last = name.rpartition(".")[2]
    if not inside:
        return name
    if last in _ITEMS:
        return f"list[{inside[0]}]"
    if last in _MAPS:
        return f"dict[None, {inside[-1]}]"
    if last in _SAME:
        return inside[0]
    return f"{name}[{', '.join(inside)}]"


# -- names ---------------------------------------------------------------------

def bindings(target, chains: list[Chain]) -> Iterator[tuple[str, Chain]]:
    """(name, chain) for each name an assignment to *target* binds: `const {a, b: c} = x`
    binds a to x.a and c to x.b; `this.x` counts as a name of its own."""
    if target is None or not chains:
        return
    kind = target.type
    if kind in ("identifier", "shorthand_property_identifier_pattern"):
        for chain in chains:
            yield _text(target), chain
    elif kind == "member_expression":
        owner, name = target.child_by_field_name("object"), target.child_by_field_name("property")
        if owner is not None and name is not None and owner.type == "this":
            for chain in chains:
                yield f"self.{_text(name)}", chain
    elif kind == "object_pattern":
        for part in target.named_children:
            if part.type == "shorthand_property_identifier_pattern":
                yield from bindings(part, _step(chains, f".{_text(part)}"))
            elif part.type == "pair_pattern" and (key := part.child_by_field_name("key")) is not None:
                yield from bindings(part.child_by_field_name("value"), _step(chains, f".{_text(key)}"))
            elif part.type == "object_assignment_pattern" and (left := part.child_by_field_name("left")) is not None:
                yield from bindings(left, _step(chains, f".{_text(left)}"))
    elif kind == "array_pattern":
        position = 0
        for part in target.children:
            if part.type == ",":
                position += 1
            elif part.is_named and part.type != "comment":
                yield from bindings(part, _step(chains, f"#{position}"))
    elif kind == "assignment_pattern":                      # `{retry = 3} = options`, `(x = make()) =>`
        yield from bindings(target.child_by_field_name("left"), chains)


def assigned(node) -> Iterator[tuple[str, Chain]]:
    """What a declaration, assignment or `for (const x of xs)` binds."""
    kind = node.type
    if kind == "variable_declarator":
        declared, value = node.child_by_field_name("type"), node.child_by_field_name("value")
        yield from bindings(node.child_by_field_name("name"),
                            [annotation(declared)] if declared is not None else chains_of(value))
    elif kind == "assignment_expression":
        yield from bindings(node.child_by_field_name("left"), chains_of(node.child_by_field_name("right")))
    elif kind == "for_in_statement":
        operator, target = node.child_by_field_name("operator"), node.child_by_field_name("left")
        if operator is None or _text(operator) != "of" or target is None:
            return
        items = _step(chains_of(node.child_by_field_name("right")), "[]")
        if target.type == "array_pattern" and len(target.named_children) == 2:
            # `[key, value] of map`: the value is the map's item. Of an array of pairs, its second part.
            items = [(*chain[:-2], "[]") if chain[-2:-1] == ("()",) and chain[-3:-2] == (".entries",)
                     else chain for chain in items]
            yield from bindings(target.named_children[1], items + _step(items, "#1"))
        else:
            yield from bindings(target, items)


def parameters(function, declared_as=None) -> Iterator[tuple[str, Chain]]:
    """What the parameters of *function* hold, by their types and defaults. `self.x` too for
    a constructor's `private x: Client`. *declared_as*: the type of the variable it is
    assigned to, `const Page: FC<Props> = ({title}) => …`."""
    given = function.child_by_field_name("parameters")
    for position, one in enumerate(child for child in (given.named_children if given is not None else ())
                                   if child.type != "comment"):
        target = one.child_by_field_name("pattern") or one
        declared, default = one.child_by_field_name("type"), one.child_by_field_name("value")
        if one.type == "assignment_pattern":
            target, default = one.child_by_field_name("left"), one.child_by_field_name("right")
        chains = [annotation(declared)] if declared is not None else chains_of(default)
        if not chains and position == 0 and declared_as is not None:
            chains = _properties(declared_as)
        for name, chain in bindings(target, chains):
            yield name, chain
            if any(child.type in ("accessibility_modifier", "readonly", "override_modifier") for child in one.children):
                yield f"self.{name}", chain


def _properties(declared) -> list[Chain]:
    node = declared.named_children[0] if declared.type == "type_annotation" and declared.named_children else declared
    if node.type != "generic_type" or not node.named_children:
        return []
    if _text(node.named_children[0]).rpartition(".")[2] not in ("FC", "FunctionComponent", "VFC", "ComponentType"):
        return []
    arguments = node.named_children[-1]
    return [annotation(arguments.named_children[0])] if arguments.named_children else []


def handed_in(function) -> Iterator[tuple[str, Chain]]:
    """What an unnamed callback is called with: `xs.forEach((x) => …)` gives x an item of
    xs, `load().then((page) => …)` what load() comes to."""
    call = function.parent.parent if function.parent is not None and function.parent.type == "arguments" else None
    callee = call.child_by_field_name("function") if call is not None and call.type == "call_expression" else None
    given = function.child_by_field_name("parameters")
    if callee is None or (given is not None and any(
            one.child_by_field_name("type") is not None for one in given.named_children)):
        yield from parameters(function)
        return
    targets, member = _targets(function), callee.type == "member_expression"
    name = _text(callee.child_by_field_name("property")) if member else ""
    source = callee.child_by_field_name("object") if member else None
    if name in _EACH:
        item = _step(chains_of(source), "[]")
        for target in targets[:2 if "ort" in name else 1]:
            yield from bindings(target, item)
    elif name == "then" and targets:
        yield from bindings(targets[0], chains_of(source))
    elif name in ("reduce", "reduceRight") and len(targets) > 1:
        yield from bindings(targets[1], _step(chains_of(source), "[]"))
    elif targets:
        # stream(c, async (api) => api.write()): what the function says it calls it with.
        place = next((n for n, one in enumerate(_arguments(call)) if one == function), None)
        for n, target in enumerate(targets) if place is not None else ():
            yield from bindings(target, _step(chains_of(callee), f"({place}>{n}"))


def callbacks(function) -> Iterator[tuple[str, Chain]]:
    """What a function calls the functions it is given with: `cb: (api: Api) => void` as its
    second parameter is ("(1>0", Api), which handed_in's chains end in."""
    given = function.child_by_field_name("parameters")
    listed = [one for one in given.named_children if one.type in ("required_parameter", "optional_parameter")] \
        if given is not None else []
    for place, one in enumerate(listed):
        pending = list(one.child_by_field_name("type").named_children) if one.child_by_field_name("type") is not None else []
        while pending:
            kind = pending.pop()
            if kind.type in ("union_type", "parenthesized_type"):
                pending += kind.named_children
            elif kind.type == "function_type" and (inside := kind.child_by_field_name("parameters")) is not None:
                for n, part in enumerate(p for p in inside.named_children if p.type != "comment"):
                    if (declared := part.child_by_field_name("type")) is not None:
                        yield f"({place}>{n}", annotation(declared)


def narrowed(node) -> Optional[tuple[str, Chain]]:
    """("shape", (":Circle",)) for `shape instanceof Circle`."""
    operator, left, right = (node.child_by_field_name(field) for field in ("operator", "left", "right"))
    if operator is None or _text(operator) != "instanceof" or left is None or right is None:
        return None
    if left.type != "identifier" or right.type not in ("identifier", "member_expression"):
        return None
    return _text(left), (":" + _text(right),)
