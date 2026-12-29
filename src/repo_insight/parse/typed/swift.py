# parse/typed/swift.py
"""Swift. Files of a module see each other without imports; extensions add methods to a type."""
from __future__ import annotations

from .base import MANY, UNKNOWN, Reader, child, children, flat, line, text

_TYPES = ("user_type", "optional_type", "array_type", "dictionary_type", "function_type", "tuple_type", "opaque_type",
          "existential_type", "protocol_composition_type", "metatype")


def _bare(node) -> str:
    return flat(node).split("<", 1)[0].strip() if node is not None else ""


class SwiftReader(Reader):
    blocks = frozenset({"function_body", "statements", "if_statement", "for_statement", "while_statement", "switch_entry", "catch_block"})
    walkers = {
        "import_declaration": "w_import", "class_declaration": "w_type", "protocol_declaration": "w_type",
        "function_declaration": "w_function", "protocol_function_declaration": "w_function", "init_declaration": "w_init",
        "deinit_declaration": "w_deinit", "property_declaration": "w_property", "protocol_property_declaration": "w_property",
        "call_expression": "w_call", "lambda_literal": "w_lambda", "for_statement": "w_each", "if_statement": "w_if",
        "guard_statement": "w_if", "while_statement": "w_if", "typealias_declaration": "w_alias",
    }
    values = {
        "simple_identifier": "v_name", "self_expression": "v_this", "super_expression": "v_super", "navigation_expression": "v_field",
        "call_expression": "v_call", "try_expression": "v_inner", "await_expression": "v_inner", "postfix_expression": "v_first",
        "optional_chain_marker": "v_first", "tuple_expression": "v_tuple", "as_expression": "v_cast", "nil_coalescing_expression": "v_first",
        "constructor_expression": "v_made",
    }

    def w_import(self, node) -> None:
        self.imported(text(node.named_children[-1]))

    def marks(self, node) -> list[str]:
        mods = child(node, "modifiers")
        out = []
        for one in mods.named_children if mods is not None else ():
            if one.type == "attribute":
                out.append(text(one).lstrip("@").split("(")[0])
            elif text(one) in ("static", "class", "override", "mutating"):
                out.append("static" if text(one) == "class" else text(one))
        return out

    def w_type(self, node) -> None:
        named, body = node.child_by_field_name("name"), node.child_by_field_name("body")
        kind = "protocol" if node.type == "protocol_declaration" else next(
            (c.type for c in node.children if c.type in ("class", "struct", "enum", "extension", "actor")), "class")
        bases = [_bare(c.child_by_field_name("inherits_from")) for c in children(node, "inheritance_specifier")]
        if kind == "extension":
            path = _bare(named)
            self.facts.bases_added += [(path, base) for base in bases if base]
            if body is not None:
                self.inside_type(path, body)
        else:
            self.open_type(node, text(named), kind, bases, body, self.marks(node))

    def parameters(self, node) -> tuple[list[tuple], tuple[int, int]]:
        params, variadic = [], False
        for one in node.children:
            if one.type == "parameter":
                names = [c for c in one.named_children if c.type == "simple_identifier"]
                kind = child(one, *_TYPES)
                params.append((text(names[-1]) if names else "_", kind, False))
            elif one.type in ("=",) and params:
                params[-1] = (*params[-1][:2], True)
            elif one.type == "..." and params:
                variadic = True
                params[-1] = (*params[-1][:2], True)
        return params, (sum(not p[2] for p in params), MANY if variadic else len(params))

    def w_function(self, node) -> None:
        params, arity = self.parameters(node)
        kinds = children(node, *_TYPES)
        self.function(node, text(node.child_by_field_name("name")), params, flat(kinds[-1]) if kinds else None,
                      node.child_by_field_name("body"), self.marks(node), arity=arity)

    def w_init(self, node) -> None:
        params, arity = self.parameters(node)
        self.function(node, "init", params, None, node.child_by_field_name("body"), [*self.marks(node), "constructor"], arity=arity)

    def w_deinit(self, node) -> None:
        self.function(node, "deinit", [], None, node.child_by_field_name("body") or child(node, "function_body"))

    def w_alias(self, node) -> None:
        kind = child(node, *_TYPES)
        if kind is not None:
            self.facts.typedefs[text(node.child_by_field_name("name"))] = flat(kind)

    def w_property(self, node) -> None:
        named = child(node.child_by_field_name("name"), "simple_identifier") or node.child_by_field_name("name")
        holder, value = child(node, "type_annotation"), node.child_by_field_name("value")
        kind = child(holder, *_TYPES) if holder is not None else None
        chain = self.typed(kind) if kind is not None else self.value(value)
        computed = node.child_by_field_name("computed_value")
        if self.caller != "<module>":
            for one in (value, computed):
                if one is not None:
                    self.walk(one)
            self.bind(text(named), chain)
            self.use(kind)
            return
        if self.types:
            self.add_field(text(named), chain, kind)
        else:
            self.facts.fields.append(("", text(named), chain))
        for one in node.named_children:
            if one.type not in ("modifiers", "value_binding_pattern", "pattern", "type_annotation"):
                self.walk(one)

    def w_if(self, node) -> None:                      # if let x = y, guard let x = y else {…}
        opens = node.type != "guard_statement"
        if opens:
            self.env.append({})
        name = None
        for i, one in enumerate(node.children):
            if node.field_name_for_child(i) == "bound_identifier":
                name = one
                following = [c for c in node.children[i + 1:i + 3]]
                if not any(c.type == "=" for c in following):             # if let x
                    self.bind(text(one), self.value(one))
                    name = None
            elif one.is_named and one.type != "value_binding_pattern":
                self.walk(one)
                if name is not None:
                    self.bind(text(name), self.value(one))
                    name = None
        if opens:
            self.env.pop()

    def w_each(self, node) -> None:
        self.env.append({})
        named, over = child(node.child_by_field_name("item"), "simple_identifier"), node.child_by_field_name("collection")
        if over is not None:
            self.walk(over)
            if named is not None:
                self.bind(text(named), self.value(over) + ("[]",))
        for one in node.named_children:
            if one != over and one != node.child_by_field_name("item"):
                self.walk(one)
        self.env.pop()

    def arguments(self, node) -> tuple[int, list]:
        suffix = child(node, "call_suffix")
        given = child(suffix, "value_arguments")
        lambdas = children(suffix, "lambda_literal")
        return (len(children(given, "value_argument")) if given is not None else 0) + len(lambdas), lambdas

    def w_call(self, node) -> None:
        function = node.named_children[0]
        count, _ = self.arguments(node)
        chain = self.value(node)
        named = function
        if function.type == "navigation_expression":
            named = child(function.child_by_field_name("suffix"), "simple_identifier") or function
            if chain == UNKNOWN:
                chain = UNKNOWN + ("." + text(named) + "()",)
        if function.type in ("simple_identifier", "navigation_expression"):
            self.call(node, chain, count, text(function), at=named)
        over = self.value(function.child_by_field_name("target")) if function.type == "navigation_expression" else UNKNOWN
        if function.type != "simple_identifier":
            self.walk(function)
        suffix = child(node, "call_suffix")
        for one in suffix.named_children if suffix is not None else ():
            if one.type == "value_arguments":
                for argument in children(one, "value_argument"):
                    self.hand_on(children(argument, "simple_identifier"), ("simple_identifier",))
                    self.walk_children(argument)
            else:
                self.over = over + ("[]",) if over != UNKNOWN else UNKNOWN
                self.walk(one)
                self.over = UNKNOWN

    over = UNKNOWN

    def w_lambda(self, node) -> None:
        over, self.over = self.over, UNKNOWN
        kind = node.child_by_field_name("type")
        names = [c for c in children(child(kind, "lambda_function_type_parameters"), "lambda_parameter")] if kind is not None else []
        scope = {"$0": over}
        for one in names:
            typed = child(one, *_TYPES)
            scope[text(child(one, "simple_identifier"))] = self.typed(typed) if typed is not None else over if len(names) == 1 else UNKNOWN
        self.env.append(scope)
        for one in node.named_children:
            if kind is None or one.id != kind.id:
                self.walk(one)
        self.env.pop()

    def v_field(self, node, depth) -> tuple:
        suffix = node.child_by_field_name("suffix")
        target = node.child_by_field_name("target")
        if target is not None and target.type in _TYPES:
            return (_bare(target), "." + text(child(suffix, "simple_identifier")))
        return self.value(target, depth) + ("." + text(child(suffix, "simple_identifier")),)

    def v_call(self, node, depth) -> tuple:
        return self.called(self.value(node.named_children[0], depth))

    def v_first(self, node, depth) -> tuple:
        return self.value(node.named_children[0], depth)

    def v_tuple(self, node, depth) -> tuple:
        return self.value(node.named_children[0], depth) if len(node.named_children) == 1 else UNKNOWN

    def v_cast(self, node, depth) -> tuple:
        return self.typed(node.named_children[-1])

    def v_made(self, node, depth) -> tuple:
        return self.typed(node.named_children[0])
