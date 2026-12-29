"""The names a function gives a value itself, one walk per function.

In `def takes(edges): return edges()` the call is of the parameter, though the file has a
function edges() too. Linked to it, such calls were wrong callers marked certain. Names the
function imports, or defines as a function or class, are left out: those do mean something."""
from __future__ import annotations

_PY_OWN = ("function_definition", "class_definition")
_JS_OWN = ("function_declaration", "generator_function_declaration", "function_expression", "arrow_function",
           "function", "generator_function", "method_definition", "class_declaration", "class",
           "abstract_class_declaration")


def _text(node) -> str:
    return node.text.decode("utf-8", errors="replace")


def _targets(node) -> set[str]:
    """The plain names in an assignment's left side: not those of `x.y` or `x[i]`."""
    out, pending = set(), [node]
    while pending:
        one = pending.pop()
        if one is None:
            continue
        if one.type in ("identifier", "shorthand_property_identifier_pattern"):
            out.add(_text(one))
        elif one.type in ("assignment_pattern", "object_assignment_pattern", "default_parameter",
                          "typed_default_parameter"):
            pending.append(one.child_by_field_name("left") or one.child_by_field_name("name"))
        elif one.type == "typed_parameter":
            pending += one.named_children[:1]
        elif one.type in ("required_parameter", "optional_parameter"):
            pending.append(one.child_by_field_name("pattern"))
        elif one.type == "pair_pattern":
            pending.append(one.child_by_field_name("value"))
        elif one.type not in ("attribute", "subscript", "member_expression", "subscript_expression",
                              "selector_expression", "index_expression", "type_annotation"):
            pending += one.named_children
    return out


def python(function) -> set[str]:
    out, imported = _targets(function.child_by_field_name("parameters")), set()
    pending = [function.child_by_field_name("body")]
    while pending:
        node = pending.pop()
        if node is None or node.type in _PY_OWN:
            continue
        if node.type in ("assignment", "for_statement", "for_in_clause"):
            out |= _targets(node.child_by_field_name("left"))
        elif node.type == "named_expression":
            out |= _targets(node.child_by_field_name("name"))
        elif node.type == "lambda":
            out |= _targets(node.child_by_field_name("parameters"))
        elif node.type == "as_pattern_target":
            out |= _targets(node)
        elif node.type in ("global_statement", "nonlocal_statement"):
            imported |= {_text(one) for one in node.named_children}
        elif node.type in ("import_statement", "import_from_statement"):
            for one in node.named_children:
                name = one.child_by_field_name("alias") or one if one.type == "aliased_import" else one
                imported.add(_text(name).partition(".")[0])
            continue
        pending += node.named_children
    return out - imported


def javascript(function) -> set[str]:
    out = _targets(function.child_by_field_name("parameters") or function.child_by_field_name("parameter"))
    pending = [function.child_by_field_name("body")]
    while pending:
        node = pending.pop()
        if node is None or node.type in _JS_OWN:
            continue
        if node.type == "variable_declarator":
            value = node.child_by_field_name("value")
            while value is not None and value.type in ("await_expression", "member_expression", "parenthesized_expression"):
                value = value.child_by_field_name("object") if value.type == "member_expression" \
                    else next(iter(value.named_children), None)
            called = value.child_by_field_name("function") if value is not None and value.type == "call_expression" else None
            if called is None or not (called.type == "import" or _text(called) == "require"):
                out |= _targets(node.child_by_field_name("name"))
        elif node.type == "for_in_statement" and node.child_by_field_name("kind") is not None:
            out |= _targets(node.child_by_field_name("left"))
        elif node.type == "catch_clause":
            out |= _targets(node.child_by_field_name("parameter"))
        pending += node.named_children
    return out


def go(function) -> set[str]:
    out: set[str] = set()
    pending = [function.child_by_field_name("body")]
    for field in ("receiver", "parameters", "result"):
        listed = function.child_by_field_name(field)
        for one in listed.named_children if listed is not None and listed.type == "parameter_list" else ():
            out |= {_text(name) for name in one.children_by_field_name("name")}
    while pending:
        node = pending.pop()
        if node is None or node.type == "func_literal":            # its names are its own
            continue
        if node.type in ("short_var_declaration", "range_clause"):
            names, value = _targets(node.child_by_field_name("left")), node.child_by_field_name("right")
            # `logger := logger()` calls the outer one.
            out |= {name for name in names if value is None or f"{name}(" not in _text(value)}
        elif node.type == "var_spec":
            out |= {_text(name) for name in node.children_by_field_name("name")}
        pending += node.named_children
    return out
