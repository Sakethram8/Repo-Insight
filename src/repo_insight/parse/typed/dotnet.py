# parse/typed/dotnet.py
"""C#."""
from __future__ import annotations

from .base import LITERAL, MANY, UNKNOWN, Reader, child, children, flat, line, text


def _bare(node) -> str:
    return flat(node).split("<", 1)[0].strip().rstrip("?") if node is not None else ""


class CSharpReader(Reader):
    blocks = frozenset({"block", "for_statement", "foreach_statement", "using_statement", "switch_section", "catch_clause"})
    walkers = {
        "using_directive": "w_using", "namespace_declaration": "w_namespace", "file_scoped_namespace_declaration": "w_namespace",
        "class_declaration": "w_type", "struct_declaration": "w_type", "interface_declaration": "w_type", "record_declaration": "w_type",
        "record_struct_declaration": "w_type", "enum_declaration": "w_type", "delegate_declaration": "w_skip",
        "method_declaration": "w_method", "constructor_declaration": "w_method", "destructor_declaration": "w_skip_name",
        "local_function_statement": "w_method", "operator_declaration": "w_skip_name", "property_declaration": "w_property",
        "field_declaration": "w_variable", "event_field_declaration": "w_variable", "local_declaration_statement": "w_variable",
        "using_statement": "w_scope", "invocation_expression": "w_call", "object_creation_expression": "w_new",
        "foreach_statement": "w_each", "lambda_expression": "w_lambda", "catch_declaration": "w_caught",
        "declaration_pattern": "w_pattern", "declaration_expression": "w_pattern", "assignment_expression": "w_assign",
        "constructor_initializer": "w_chained", "attribute_list": "w_attributes",
    }
    literals = Reader.literals | {"predefined_type"}          # string.IsNullOrEmpty(…)
    values = {
        "identifier": "v_name", "this": "v_this", "base": "v_super", "this_expression": "v_this", "base_expression": "v_super",
        "parenthesized_expression": "v_inner", "member_access_expression": "v_field", "invocation_expression": "v_call",
        "conditional_access_expression": "v_maybe", "object_creation_expression": "v_new", "await_expression": "v_held",
        "cast_expression": "v_cast", "as_expression": "v_as", "element_access_expression": "v_element", "generic_name": "v_generic",
        "postfix_unary_expression": "v_first", "binary_expression": "v_coalesce", "qualified_name": "v_field",
        "conditional_expression": "v_either",
    }

    def w_skip(self, node) -> None:
        pass

    def w_skip_name(self, node) -> None:
        body = node.child_by_field_name("body")
        if body is not None:
            self.nested("", [], body)

    def w_attributes(self, node) -> None:
        for one in children(node, "attribute"):
            if self.types:
                name = text(one.child_by_field_name("name"))
                self.facts.uses.append((".".join(self.types), name if name.endswith("Attribute") else name + "Attribute", line(one)))

    def w_using(self, node) -> None:
        alias = node.child_by_field_name("name")
        path = node.named_children[-1] if node.named_children else None
        if path is None:
            return
        if alias is not None and alias.id != path.id:
            self.facts.aliases[text(alias)] = flat(path)
        else:
            self.facts.usings.append(flat(path))
        self.imported(flat(path), None, text(alias) if alias is not None and alias.id != path.id else None)

    def w_namespace(self, node) -> None:
        name = flat(node.child_by_field_name("name"))
        self.space.append(name)
        if not self.facts.space:
            self.facts.space = ".".join(self.space)
        for one in node.named_children:
            if one.type == "declaration_list":
                self.walk_children(one)
            elif one.id != node.child_by_field_name("name").id:
                self.walk(one)
        if node.type == "namespace_declaration":        # (a file-scoped one covers what follows it)
            self.space.pop()

    def marks(self, node) -> list[str]:
        out = [text(c) for c in children(node, "modifier") if text(c) in ("static", "abstract", "virtual", "override", "async", "partial")]
        for group in children(node, "attribute_list"):
            out += [text(c.child_by_field_name("name")) for c in children(group, "attribute")]
        return out

    def w_type(self, node) -> None:
        name = text(node.child_by_field_name("name"))
        kind = node.type.split("_")[0]
        above = child(node, "base_list")
        bases = [_bare(c.child_by_field_name("type") or c.named_children[0] if c.type == "primary_constructor_base_type" else c)
                 for c in above.named_children if c.type != "argument_list"] if above is not None else []
        given = child(node, "parameter_list")
        self.open_type(node, name, kind, bases, None, self.marks(node))
        if self.caller != "<module>":
            return
        self.types.append(name)
        for name_, kind_node, _ in self.parameters(given)[0] if given is not None else ():
            self.add_field(name_, self.typed(kind_node), kind_node)
        body = node.child_by_field_name("body") or child(node, "declaration_list")
        env, self.env = self.env, [{}]
        if body is not None and kind != "enum":
            self.walk_children(body)
        self.env = env
        self.types.pop()

    def parameters(self, node) -> tuple[list[tuple], tuple[int, int]]:
        params, variadic = [], False
        for one in children(node, "parameter"):
            many = any(text(c) == "params" for c in one.children)
            variadic = variadic or many
            params.append((text(one.child_by_field_name("name")), one.child_by_field_name("type"),
                           many or any(c.type in ("=", "equals_value_clause") for c in one.children)))
        if node is not None and any(c.type == "params" for c in node.children):
            variadic = True
        return params, (sum(not p[2] for p in params), MANY if variadic else len(params))

    def w_method(self, node) -> None:
        params, arity = self.parameters(node.child_by_field_name("parameters"))
        kind = node.child_by_field_name("returns") or node.child_by_field_name("type")
        marks = self.marks(node) + (["constructor"] if node.type == "constructor_declaration" else [])
        owner = None
        first = next(iter(children(node.child_by_field_name("parameters"), "parameter")), None)
        if first is not None and self.types and text(first).startswith("this ") and first.child_by_field_name("type") is not None:
            marks.append("extension:" + _bare(first.child_by_field_name("type")))
            arity = (max(arity[0] - 1, 0), arity[1])
        self.chained = child(node, "constructor_initializer")
        self.function(node, text(node.child_by_field_name("name")), params, flat(kind) if kind is not None else None,
                      node.child_by_field_name("body"), marks, owner, arity)

    chained = None

    def in_body(self, node, body) -> None:
        chained, self.chained = self.chained, None
        if chained is not None:
            self.walk(chained)
        self.walk(body)

    def w_chained(self, node) -> None:
        given = child(node, "argument_list")
        kind = "this" if any(c.type == "this" for c in node.children) else "super"
        self.call(node, (kind + "()",), len(given.named_children) if given is not None else 0, "base" if kind == "super" else kind)
        self.walk_children(given) if given is not None else None

    def w_property(self, node) -> None:
        kind = node.child_by_field_name("type")
        self.add_field(text(node.child_by_field_name("name")), self.typed(kind), kind)
        self.env.append({"value": self.typed(kind)})
        for one in node.named_children:
            if one.type in ("accessor_list", "arrow_expression_clause") or one == node.child_by_field_name("value"):
                self.walk(one)
        self.env.pop()

    def w_variable(self, node) -> None:
        holder = child(node, "variable_declaration") or node
        kind = holder.child_by_field_name("type")
        inferred = kind is None or kind.type == "implicit_type" or text(kind) == "var"
        for one in children(holder, "variable_declarator"):
            named = one.child_by_field_name("name") or child(one, "identifier")
            value = next((c for c in reversed(one.named_children) if named is None or c.id != named.id), None)
            chain = self.value(value) if inferred else self.typed(kind)
            if value is not None:
                if value.type == "implicit_object_creation_expression" and not inferred:
                    given = child(value, "argument_list")
                    self.call(value, ("new " + flat(kind),), len(given.named_children) if given is not None else 0, _bare(kind))
                self.hand_on([value])
                self.walk(value)
            if self.caller != "<module>" or not self.types:
                self.bind(text(named), chain)
                self.use(None if inferred else kind)
            else:
                self.add_field(text(named), chain, None if inferred else kind)

    def w_scope(self, node) -> None:
        self.env.append({})
        if child(node, "variable_declaration") is not None:
            self.w_variable(node)
        for one in node.named_children:
            if one.type != "variable_declaration":
                self.walk(one)
        self.env.pop()

    def w_caught(self, node) -> None:
        if node.child_by_field_name("name") is not None:
            self.bind(text(node.child_by_field_name("name")), self.typed(node.child_by_field_name("type")))

    def w_pattern(self, node) -> None:
        named = node.child_by_field_name("name")
        if named is not None and named.type == "identifier":
            kind = node.child_by_field_name("type")
            self.bind(text(named), UNKNOWN if text(kind) == "var" else self.typed(kind))

    def w_each(self, node) -> None:
        self.env.append({})
        kind, over = node.child_by_field_name("type"), node.child_by_field_name("right")
        self.walk(over)
        inferred = kind is None or text(kind) == "var"
        if node.child_by_field_name("left") is not None and node.child_by_field_name("left").type == "identifier":
            self.bind(text(node.child_by_field_name("left")), self.value(over) + ("[]",) if inferred else self.typed(kind))
        self.walk(node.child_by_field_name("body"))
        self.env.pop()

    def w_assign(self, node) -> None:
        right = node.child_by_field_name("right")
        if right is not None:
            self.hand_on([right])
        self.walk_children(node)

    def w_lambda(self, node) -> None:
        over, self.over = self.over, UNKNOWN
        given = node.child_by_field_name("parameters") or child(node, "implicit_parameter", "parameter_list")
        names = {}
        if given is not None and given.type in ("implicit_parameter", "identifier"):
            names[text(given)] = over
        elif given is not None:
            plain = self.parameters(given)[0]
            names = {name: self.typed(kind) if kind is not None else over if len(plain) == 1 else UNKNOWN for name, kind, _ in plain}
        self.env.append(names)
        self.walk(node.child_by_field_name("body") or node.named_children[-1])
        self.env.pop()

    over = UNKNOWN

    def function_chain(self, node, depth: int = 0) -> tuple:
        """What an invocation calls, `x?.Go()` seen through its `x`."""
        function = node.child_by_field_name("function")
        if function is not None and function.type == "member_binding_expression":
            around = node.parent
            while around is not None and around.type != "conditional_access_expression":
                around = around.parent
            held = self.value(around.child_by_field_name("condition"), depth) if around is not None else UNKNOWN
            return held + ("." + self.simple(function.child_by_field_name("name")),)
        return self.value(function, depth)

    @staticmethod
    def simple(node) -> str:
        return text(node).split("<", 1)[0].strip()

    def w_call(self, node) -> None:
        function, given = node.child_by_field_name("function"), node.child_by_field_name("arguments")
        named = function.child_by_field_name("name") if function is not None else None
        chain = self.called(self.function_chain(node))
        if chain == UNKNOWN and named is not None:
            chain = UNKNOWN + ("." + self.simple(named) + "()",)
        shown = text(function)
        if text(function) != "nameof" and function is not None and function.type != "parenthesized_expression":
            self.call(node, chain, len(given.named_children), shown.split("<", 1)[0] if shown.endswith(">") else shown, at=named or node)
        held = function.child_by_field_name("expression") if function is not None else None
        over = self.value(held) + ("[]",) if held is not None else UNKNOWN
        if function is not None:
            self.walk(function)
        for one in children(given, "argument"):
            self.hand_on(one.named_children[-1:])
            for part in one.named_children[-1:]:
                self.over = over if over[0] != "?" else UNKNOWN
                self.walk(part)
        self.over = UNKNOWN

    def w_new(self, node) -> None:
        kind, given = node.child_by_field_name("type"), node.child_by_field_name("arguments")
        self.call(node, ("new " + flat(kind),), len(given.named_children) if given is not None else 0, _bare(kind))
        self.walk_children(node)

    def v_field(self, node, depth) -> tuple:
        held = node.child_by_field_name("expression") or node.child_by_field_name("qualifier")
        name = self.simple(node.child_by_field_name("name"))
        if held is None:                                # the grammar leaves `this` and `base` unnamed
            first = node.children[0].type if node.children else ""
            return ({"this": "this", "base": "super"}.get(first, "?"), "." + name)
        return self.value(held, depth) + ("." + name,)

    def v_call(self, node, depth) -> tuple:
        return self.called(self.function_chain(node, depth))

    def v_maybe(self, node, depth) -> tuple:
        return self.value(node.named_children[-1], depth)

    def v_new(self, node, depth) -> tuple:
        return self.typed(node.child_by_field_name("type"))

    def v_cast(self, node, depth) -> tuple:
        return self.typed(node.child_by_field_name("type"))

    def v_as(self, node, depth) -> tuple:
        return self.typed(node.child_by_field_name("right"))

    def v_element(self, node, depth) -> tuple:
        return self.value(node.child_by_field_name("expression"), depth) + ("[]",)

    def v_generic(self, node, depth) -> tuple:
        return (self.simple(node),)

    def v_first(self, node, depth) -> tuple:
        return self.value(node.named_children[0], depth)

    def v_coalesce(self, node, depth) -> tuple:
        return self.value(node.child_by_field_name("left"), depth) if any(c.type == "??" for c in node.children) else UNKNOWN

    def v_either(self, node, depth) -> tuple:
        first = self.value(node.child_by_field_name("consequence"), depth)
        return first if first not in (UNKNOWN, LITERAL) else self.value(node.child_by_field_name("alternative"), depth)
