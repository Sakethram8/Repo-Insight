# parse/py_values.py
"""What Python names are made from, read off the syntax tree.

`runner = Runner(); runner.run()` can only be linked to Runner.run by knowing what
`runner` holds. This module writes down, per file, where each value comes from; the
indexer (value_types.py) follows those notes across files once all are parsed.

A value is a *chain*: a head and the steps applied to it, as a tuple of strings.

    Runner(cfg)               ("Runner", "()")
    self.client.session       ("self", ".client", ".session")
    await pool.get(key)       ("pool", ".get", "()")
    items[0], `for x in items`  ("items", "[]")
    session.get(User, 1)      ("session", ".get", "(@User")   called with one class
    with open_db() as db      ("open_db", "()", "%")       % is entering it
    a, b = make()             ("make", "()", "#1")         #n is the n-th of a tuple
    x: Optional[Runner]       (":Optional[Runner]",)       an annotation, as written
    [Runner(n) for n in ns]   ("{", chain)                 a container of those

`a or B()` and `A() if x else B()` are two values, so everything here returns a list.
"""
from __future__ import annotations

import re
from typing import Iterator, Optional

Chain = tuple

CLASS_LIKE = re.compile(r"(?:^|\.)_*[A-Z]\w*[a-z]\w*$")
LONGEST = 48                 # steps in a chain: zerolog's tests write log.Log().Str(…).Int(…)… twenty deep
OTHER = ("?",)               # a literal: known not to be one of the repository's objects

# f(xs) that gives back xs, or something with the same items.
_SAME_ITEMS = frozenset({"list", "tuple", "set", "frozenset", "sorted", "reversed", "iter", "deque"})
_SAME_VALUE = frozenset({"copy", "deepcopy"})
_LITERALS = frozenset({"string", "integer", "float", "true", "false", "concatenated_string",
                       "comparison_operator", "not_operator", "lambda"})


def _text(node) -> str:
    return node.text.decode("utf-8", errors="replace")


def _arguments(call) -> list:
    arguments = call.child_by_field_name("arguments")
    return [] if arguments is None else [child for child in arguments.named_children
                                         if child.type != "comment"]


def chains_of(node, depth: int = 0) -> list[Chain]:
    """The values *node* can be, as chains. [] when the text does not say."""
    if node is None or depth > LONGEST:
        return []
    kind = node.type
    if kind == "identifier":
        return [(_text(node),)]
    if kind == "attribute":
        attr = node.child_by_field_name("attribute")
        return _step(chains_of(node.child_by_field_name("object"), depth + 1), f".{_text(attr)}") if attr else []
    if kind == "call":
        return _call(node, depth)
    if kind == "subscript":
        return _step(chains_of(node.child_by_field_name("value"), depth + 1), "[]")
    if kind == "assignment":                               # self.link = self.first = link
        return chains_of(node.child_by_field_name("right"), depth + 1)
    if kind in ("await", "parenthesized_expression", "named_expression", "expression_list") and node.named_children:
        if kind == "expression_list" and len(node.named_children) > 1:
            return []
        inner = node.child_by_field_name("value") if kind == "named_expression" else node.named_children[0]
        return chains_of(inner, depth + 1)
    if kind == "boolean_operator":
        return (chains_of(node.child_by_field_name("left"), depth + 1)
                + chains_of(node.child_by_field_name("right"), depth + 1))
    if kind == "conditional_expression" and len(node.named_children) == 3:
        then, _, other = node.named_children
        return chains_of(then, depth + 1) + chains_of(other, depth + 1)
    if kind in ("list", "set", "tuple"):
        items = [child for child in node.named_children if child.type not in ("comment", "list_splat")]
        return [("{", chain) for chain in chains_of(items[0], depth + 1)] if items else []
    if kind in ("list_comprehension", "set_comprehension", "generator_expression"):
        return [("{", chain) for chain in chains_of(node.child_by_field_name("body"), depth + 1)]
    if kind in ("dictionary", "dictionary_comprehension"):
        pair = next((child for child in node.named_children if child.type == "pair"), None)
        return [("{", chain) for chain in chains_of(pair.child_by_field_name("value"), depth + 1)] if pair else []
    if kind in _LITERALS:
        return [OTHER]
    return []


def _step(chains: list[Chain], step: str) -> list[Chain]:
    return [(*chain, step) for chain in chains if len(chain) < LONGEST and chain != OTHER]


def _call(node, depth: int) -> list[Chain]:
    function = node.child_by_field_name("function")
    if function is None:
        return []
    if function.type in ("identifier", "attribute"):
        name, arguments = _text(function).rpartition(".")[2], _arguments(node)
        if name == "cast" and len(arguments) == 2:
            return [annotation(arguments[0])]
        if function.type == "identifier" and arguments:
            if name in _SAME_ITEMS:
                return chains_of(arguments[0], depth + 1)
            if name == "next":
                return _step(chains_of(arguments[0], depth + 1), "[]")
            if name == "type" and len(arguments) == 1:
                return _step(chains_of(arguments[0], depth + 1), "^")
        if name in _SAME_VALUE and len(arguments) == 1:
            return chains_of(arguments[0], depth + 1)
    # query_one("#title", Static): the class handed over may be what comes back.
    handed = [_text(one) for one in map(_handed, _arguments(node)) if one is not None and CLASS_LIKE.search(_text(one))]
    return _step(chains_of(function, depth + 1), f"(@{handed[0]}" if len(handed) == 1 else "()")


def _handed(argument):
    if argument.type == "keyword_argument":
        argument = argument.child_by_field_name("value")
    return argument if argument is not None and argument.type in ("identifier", "attribute") \
        and argument.end_byte - argument.start_byte < 100 else None


def annotation(node) -> Chain:
    """A type as written, for the indexer to read: (":Optional[Runner]",)."""
    return (":" + _text(node).strip(),)


def bindings(target, chains: list[Chain]) -> Iterator[tuple[str, Chain]]:
    """(name, chain) for each name an assignment to *target* binds. `self.x` counts as a
    name of its own; `a, b = make()` binds the parts."""
    if target is None:
        return
    if target.type == "identifier":
        for chain in chains:
            yield _text(target), chain
    elif target.type == "attribute":
        obj, attr = target.child_by_field_name("object"), target.child_by_field_name("attribute")
        if obj is not None and attr is not None and obj.type == "identifier" and _text(obj) in ("self", "cls"):
            for chain in chains:
                yield f"self.{_text(attr)}", chain
    elif target.type in ("pattern_list", "tuple_pattern", "list_pattern"):
        for position, part in enumerate(target.named_children):
            yield from bindings(part, _step(chains, f"#{position}"))


def assigned(node) -> Iterator[tuple[str, Chain]]:
    """What an assignment, loop, comprehension clause, `with` item or walrus binds."""
    kind = node.type
    if kind == "assignment":
        target, value, declared = (node.child_by_field_name(field) for field in ("left", "right", "type"))
        if declared is not None:
            yield from bindings(target, [annotation(declared)])
        elif target is not None and value is not None:
            if target.type in ("pattern_list", "tuple_pattern") and value.type in ("expression_list", "tuple") \
                    and len(target.named_children) == len(value.named_children):
                for part, one in zip(target.named_children, value.named_children):
                    yield from bindings(part, chains_of(one))
            else:
                yield from bindings(target, chains_of(value))
    elif kind == "named_expression":
        yield from bindings(node.child_by_field_name("name"), chains_of(node.child_by_field_name("value")))
    elif kind in ("for_statement", "for_in_clause"):
        yield from _loop(node.child_by_field_name("left"), node.child_by_field_name("right"))
    elif kind == "with_item":
        value = node.child_by_field_name("value")
        if value is not None and value.type == "as_pattern":
            target = value.child_by_field_name("alias")
            if target is not None and target.type == "as_pattern_target" and target.named_children:
                target = target.named_children[0]
            source = value.named_children[0] if value.named_children else None
            yield from bindings(target, _step(chains_of(source), "%"))


def _loop(target, source) -> Iterator[tuple[str, Chain]]:
    if target is None or source is None:
        return
    pair = target.named_children if target.type in ("pattern_list", "tuple_pattern") else []
    if source.type == "call" and (function := source.child_by_field_name("function")) is not None:
        arguments = _arguments(source)
        if function.type == "identifier" and _text(function) == "enumerate" and arguments and len(pair) == 2:
            yield from bindings(pair[1], _step(chains_of(arguments[0]), "[]"))
            return
        if function.type == "identifier" and _text(function) == "zip" and len(pair) == len(arguments):
            for part, one in zip(pair, arguments):
                yield from bindings(part, _step(chains_of(one), "[]"))
            return
        if function.type == "attribute" and len(pair) == 2 \
                and _text(function.child_by_field_name("attribute")) == "items":
            yield from bindings(pair[1], _step(chains_of(function.child_by_field_name("object")), "[]"))
            return
    yield from bindings(target, _step(chains_of(source), "[]"))


def narrowed(call) -> Optional[tuple[str, Chain]]:
    """("shape", (":Circle",)) for `isinstance(shape, Circle)`: where it is asked, the
    answer is usually yes."""
    function, arguments = call.child_by_field_name("function"), _arguments(call)
    if function is None or function.type != "identifier" or _text(function) != "isinstance" or len(arguments) != 2:
        return None
    value, kind = arguments
    if value.type != "identifier" or kind.type not in ("identifier", "attribute", "tuple"):
        return None
    names = [_text(child) for child in kind.named_children] if kind.type == "tuple" else [_text(kind)]
    return _text(value), (":" + " | ".join(names),)
