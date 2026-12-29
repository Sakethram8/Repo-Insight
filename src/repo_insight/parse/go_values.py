# parse/go_values.py
"""What Go names are made from, as the chains of py_values.py.

    r.log.Printf()                  ("r", ".log", ".Printf", "()"), r noted as the receiver's type
    s, err := store.Open(path)      s is ("store", ".Open", "()", "#0")
    for _, item := range s.items    item is ("s", ".items", "[]")
    &MemRepo{…}, x.(*MemRepo)       (":MemRepo",)

Types are written in Python's notation (`map[string][]*Repo` is dict[None, list[Repo]]), so
value_types.py reads every language alike.
"""
from __future__ import annotations

from typing import Iterator, Optional

from .py_values import LONGEST, OTHER, Chain

_LITERALS = frozenset({"interpreted_string_literal", "raw_string_literal", "int_literal", "float_literal",
                       "imaginary_literal", "rune_literal", "true", "false", "nil", "iota", "binary_expression"})
BUILTIN = frozenset("""
    append cap clear close complex copy delete imag len make max min new panic print println real recover
    bool byte complex64 complex128 error float32 float64 int int8 int16 int32 int64 rune string uint uint8
    uint16 uint32 uint64 uintptr any comparable true false iota nil str
""".split())


def _text(node) -> str:
    return node.text.decode("utf-8", "replace") if node is not None else ""


def _step(chains: list[Chain], step: str) -> list[Chain]:
    return [chain if chain == OTHER else (*chain, step) for chain in chains if len(chain) < LONGEST]


def chains_of(node, depth: int = 0) -> list[Chain]:
    """The values *node* can be, as chains. [] when the text does not say."""
    if node is None or depth > LONGEST:
        return []
    kind = node.type
    if kind in ("identifier", "package_identifier", "type_identifier"):
        return [(_text(node),)]
    if kind == "qualified_type":                              # store.New in store.New[int](x)
        return [(_text(node.child_by_field_name("package")), f".{_text(node.child_by_field_name('name'))}")]
    if kind == "selector_expression":
        return _step(chains_of(node.child_by_field_name("operand"), depth + 1),
                     f".{_text(node.child_by_field_name('field'))}")
    if kind == "call_expression":
        return _call(node, depth)
    if kind == "index_expression":
        return _step(chains_of(node.child_by_field_name("operand"), depth + 1), "[]")
    if kind == "slice_expression":
        return chains_of(node.child_by_field_name("operand"), depth + 1)
    if kind == "unary_expression":
        inner = chains_of(node.child_by_field_name("operand"), depth + 1)
        return _step(inner, "[]") if _text(node.child_by_field_name("operator")) == "<-" else inner
    if kind == "type_conversion_expression" and (called := instantiated(node)) is not None:
        return _step(chains_of(called, depth + 1), "()")
    if kind in ("composite_literal", "type_assertion_expression", "type_conversion_expression"):
        return [annotation(node.child_by_field_name("type"))]
    if kind in ("parenthesized_expression", "literal_element") and node.named_children:
        return chains_of(node.named_children[0], depth + 1)
    return [OTHER] if kind in _LITERALS else []


def instantiated(node):
    """The function of `As[*Recorder](w)`, which the grammar reads as a conversion to the
    generic type `As[*Recorder]`; only what the name stands for tells the two apart."""
    kind = node.child_by_field_name("type")
    return kind.child_by_field_name("type") if kind is not None and kind.type == "generic_type" else None


def _call(node, depth: int) -> list[Chain]:
    function, arguments = node.child_by_field_name("function"), node.child_by_field_name("arguments")
    if function is None:
        return []
    given = arguments.named_children if arguments is not None else []
    if function.type == "identifier" and given:
        name = _text(function)
        if name in ("make", "new"):
            return [annotation(given[0])]
        if name == "append":
            return chains_of(given[0], depth + 1)
    if function.type == "parenthesized_expression" and function.named_children \
            and function.named_children[0].type == "unary_expression":           # (*T)(x)
        return _step(chains_of(function.named_children[0], depth + 1), "()")
    if function.type == "generic_type" or (function.type == "index_expression" and node.child_by_field_name("type_arguments")):
        function = function.named_children[0]                                    # New[int](…)
    elif function.type == "index_expression":
        # `New[string]()` reads the same as `handlers[i]()`: both, and only the one that stands
        # for something is ever found.
        return _step(chains_of(function, depth + 1), "()") + _step(chains_of(function.child_by_field_name("operand"), depth + 1), "()")
    return _step(chains_of(function, depth + 1), "()")


# -- types ---------------------------------------------------------------------

def annotation(node) -> Chain:
    return (":" + _pythonic(node, 0),)


def _pythonic(node, depth: int) -> str:
    if node is None or depth > 8:
        return "None"
    kind, parts = node.type, [child for child in node.named_children if child.type != "comment"]
    if kind in ("type_identifier", "qualified_type", "identifier", "selector_expression", "package_identifier"):
        return _text(node).replace(" ", "")
    if kind in ("pointer_type", "parenthesized_type", "unary_expression", "negated_type") and parts:
        return _pythonic(parts[-1], depth + 1)
    if kind in ("slice_type", "array_type", "implicit_length_array_type"):
        return f"list[{_pythonic(node.child_by_field_name('element'), depth + 1)}]"
    if kind == "map_type":
        return f"dict[None, {_pythonic(node.child_by_field_name('value'), depth + 1)}]"
    if kind == "channel_type":
        return f"list[{_pythonic(node.child_by_field_name('value'), depth + 1)}]"
    if kind == "generic_type":
        return _pythonic(node.child_by_field_name("type") or (parts[0] if parts else None), depth + 1)
    if kind == "parameter_list":                              # the results of a function
        results = []
        for one in parts:
            names = [child for child in one.named_children if child.type == "identifier"]
            results += [_pythonic(one.child_by_field_name("type"), depth + 1)] * max(1, len(names))
        return results[0] if len(results) == 1 else f"tuple[{', '.join(results)}]" if results else "None"
    return "None"


# -- names ---------------------------------------------------------------------

def _names(node) -> list:
    if node is None:
        return []
    return [child for child in node.named_children if child.type != "comment"] if node.type == "expression_list" else [node]


def assigned(node) -> Iterator[tuple[str, Chain]]:
    """What `:=`, `=`, `var`, `range` and a type switch bind."""
    kind = node.type
    if kind in ("short_var_declaration", "assignment_statement", "receive_statement"):
        targets, values = _names(node.child_by_field_name("left")), _names(node.child_by_field_name("right"))
    elif kind == "var_spec":
        targets = node.children_by_field_name("name")
        declared = node.child_by_field_name("type")
        if declared is not None:
            for target in targets:
                yield _text(target), annotation(declared)
            return
        values = _names(node.child_by_field_name("value"))
    elif kind == "range_clause":
        # One name over a channel is what it carries. (Over a list it is the index: a number,
        # which has no methods to mistake for the items'.)
        targets = _names(node.child_by_field_name("left"))
        if targets and targets[-1].type == "identifier" and _text(targets[-1]) != "_":
            for chain in _step(chains_of(node.child_by_field_name("right")), "[]"):
                yield _text(targets[-1]), chain
        return
    else:
        return
    if len(values) == 1 and len(targets) > 1:
        # `v, ok := m[key]`, `x.(T)`, `<-ch` give the value itself; a call gives its results.
        chains = chains_of(values[0])
        for position, target in enumerate(targets):
            if target.type == "identifier" and _text(target) != "_":
                for chain in _step(chains, f"#{position}") if values[0].type == "call_expression" else (
                        chains if position == 0 else [OTHER]):
                    yield _text(target), chain
        return
    for target, value in zip(targets, values):
        if target.type == "identifier" and _text(target) != "_":
            for chain in chains_of(value):
                yield _text(target), chain


def switched(node) -> Iterator[tuple[str, Chain]]:
    """`switch v := x.(type) { case *MemRepo: … }`: v is any of the types named."""
    alias = node.child_by_field_name("alias")
    names = [_text(one) for one in _names(alias)] if alias is not None else []
    for case in node.named_children if names else ():
        if case.type == "type_case":
            for one in case.children_by_field_name("type"):
                yield names[0], annotation(one)


def parameters(node) -> Iterator[tuple[str, Chain]]:
    """(name, its type) for each of a parameter list; `items ...Item` is a list of them."""
    for one in node.named_children if node is not None else ():
        if one.type not in ("parameter_declaration", "variadic_parameter_declaration"):
            continue
        told = annotation(one.child_by_field_name("type"))
        if one.type == "variadic_parameter_declaration":
            told = (f":list[{told[0][1:]}]",)
        for name in one.children_by_field_name("name"):
            yield _text(name), told


def handed_on(node) -> Optional[Chain]:
    """The chain of a name used as a value, not called: `http.HandleFunc("/", s.index)`."""
    parent = node.parent
    if parent is None or parent.type not in ("argument_list", "expression_list", "literal_element", "var_spec",
                                             "return_statement", "send_statement", "binary_expression"):
        return None
    if parent.type == "expression_list" and parent.parent is not None \
            and parent.parent.type in ("short_var_declaration", "assignment_statement", "range_clause") \
            and parent.parent.child_by_field_name("left") == parent:
        return None
    if parent.type == "var_spec" and node.type == "identifier" and node in parent.children_by_field_name("name"):
        return None
    chains = chains_of(node)
    return chains[0] if len(chains) == 1 and chains[0] != OTHER and chains[0][0][:1] != ":" else None
