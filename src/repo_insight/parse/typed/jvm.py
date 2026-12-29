# parse/typed/jvm.py
"""Java and Kotlin (they call each other, and share a resolver)."""
from __future__ import annotations

from .base import LITERAL, MANY, UNKNOWN, Reader, child, children, flat, line, text


def _bare(node) -> str:
    """A type's name without its type arguments."""
    return flat(node).split("<", 1)[0].strip() if node is not None else ""


class JavaReader(Reader):
    blocks = frozenset({"block", "for_statement", "enhanced_for_statement", "lambda_expression", "try_with_resources_statement",
                        "switch_block_statement_group", "catch_clause"})
    walkers = {
        "package_declaration": "w_package", "import_declaration": "w_import", "class_declaration": "w_type",
        "interface_declaration": "w_type", "enum_declaration": "w_type", "record_declaration": "w_type",
        "annotation_type_declaration": "w_type", "method_declaration": "w_method", "constructor_declaration": "w_method",
        "compact_constructor_declaration": "w_method", "field_declaration": "w_variable", "constant_declaration": "w_variable",
        "local_variable_declaration": "w_variable", "resource": "w_resource", "method_invocation": "w_call",
        "object_creation_expression": "w_new", "explicit_constructor_invocation": "w_chained", "lambda_expression": "w_lambda",
        "method_reference": "w_reference", "enhanced_for_statement": "w_each", "catch_formal_parameter": "w_caught",
        "instanceof_expression": "w_instanceof", "record_pattern_component": "w_pattern", "type_pattern": "w_pattern",
        "marker_annotation": "w_annotation", "annotation": "w_annotation",
    }
    values = {
        "identifier": "v_name", "this": "v_this", "super": "v_super", "parenthesized_expression": "v_inner",
        "field_access": "v_field", "method_invocation": "v_call", "object_creation_expression": "v_new",
        "cast_expression": "v_cast", "array_access": "v_element", "ternary_expression": "v_either", "scoped_identifier": "v_field",
        "assignment_expression": "v_inner", "type_identifier": "v_name",
    }

    def w_package(self, node) -> None:
        self.facts.space = text(node.named_children[-1])
        self.space = [self.facts.space]

    def w_import(self, node) -> None:
        path = text(child(node, "scoped_identifier", "identifier"))
        if child(node, "asterisk") is not None:
            self.facts.usings.append(path)
            self.imported(path)
        else:
            owner, _, name = path.rpartition(".")
            self.facts.aliases[name] = path
            self.imported(path, None, None)

    def annotations(self, node) -> list[str]:
        return [text(a.child_by_field_name("name")) for a in children(child(node, "modifiers"), "marker_annotation", "annotation")]

    def modifiers(self, node) -> list[str]:
        mods = child(node, "modifiers")
        return [c.type for c in mods.children if c.type in ("static", "abstract")] if mods is not None else []

    def w_annotation(self, node) -> None:
        named = node.child_by_field_name("name")
        if self.types and named is not None:
            self.facts.uses.append((".".join(self.types), text(named), line(node)))

    def w_type(self, node) -> None:
        kind = {"annotation_type_declaration": "annotation"}.get(node.type, node.type.split("_")[0])
        bases = []
        above = node.child_by_field_name("superclass")
        if above is not None:
            bases += [_bare(c) for c in above.named_children]
        for clause in children(node, "super_interfaces", "extends_interfaces"):
            bases += [_bare(c) for c in (child(clause, "type_list") or clause).named_children]
        name = text(node.child_by_field_name("name"))
        body = node.child_by_field_name("body")
        self.open_type(node, name, kind, bases, body, [*self.modifiers(node), *self.annotations(node)])
        if kind == "record" and self.caller == "<module>":
            self.types.append(name)
            for one in children(node.child_by_field_name("parameters"), "formal_parameter"):
                self.add_field(text(one.child_by_field_name("name")), self.typed(one.child_by_field_name("type")),
                               one.child_by_field_name("type"))
            self.types.pop()

    def parameters(self, node) -> tuple[list[tuple], tuple[int, int]]:
        params, most = [], 0
        for one in children(node, "formal_parameter", "spread_parameter"):
            if one.type == "spread_parameter":
                kind = next((c for c in one.named_children if c.type not in ("modifiers", "variable_declarator")), None)
                params.append((text(child(one, "variable_declarator")), kind, True))
                most = MANY
            else:
                params.append((text(one.child_by_field_name("name")), one.child_by_field_name("type"), False))
                most += 1
        return params, (sum(not p[2] for p in params), most)

    def w_method(self, node) -> None:
        params, arity = self.parameters(node.child_by_field_name("parameters"))
        body = node.child_by_field_name("body")
        marks = [*self.modifiers(node), *self.annotations(node)]
        if node.type != "method_declaration":
            marks.append("constructor")
        self.function(node, text(node.child_by_field_name("name")), params, flat(node.child_by_field_name("type")), body, marks, arity=arity)

    def w_variable(self, node) -> None:
        kind = node.child_by_field_name("type")
        local = node.type == "local_variable_declaration"
        for one in children(node, "variable_declarator"):
            name, value = text(one.child_by_field_name("name")), one.child_by_field_name("value")
            chain = self.typed(kind) if text(kind) != "var" else self.value(value)
            if value is not None:
                self.walk(value)
            if local or self.caller != "<module>":
                self.bind(name, chain)
                self.use(kind if text(kind) != "var" else None)
            else:
                self.add_field(name, chain, kind)

    def w_resource(self, node) -> None:
        kind, value = node.child_by_field_name("type"), node.child_by_field_name("value")
        if value is not None:
            self.walk(value)
        if node.child_by_field_name("name") is not None:
            self.env[-1][text(node.child_by_field_name("name"))] = \
                self.typed(kind) if kind is not None and text(kind) != "var" else self.value(value)

    def w_caught(self, node) -> None:
        self.bind(text(node.child_by_field_name("name")), self.typed(child(node, "catch_type")))

    def w_instanceof(self, node) -> None:
        self.walk_children(node)
        named = node.child_by_field_name("name")
        if named is not None:                           # if (x instanceof Foo f)
            self.bind(text(named), self.typed(node.child_by_field_name("right")))
        self.use(node.child_by_field_name("right"))

    def w_pattern(self, node) -> None:
        named = child(node, "identifier")
        if named is not None and node.named_children[0].id != named.id:
            self.bind(text(named), self.typed(node.named_children[0]))

    def w_each(self, node) -> None:
        self.env.append({})
        kind, over = node.child_by_field_name("type"), node.child_by_field_name("value")
        self.walk(over)
        self.bind(text(node.child_by_field_name("name")),
                  self.typed(kind) if text(kind) != "var" else self.value(over) + ("[]",))
        self.walk(node.child_by_field_name("body"))
        self.env.pop()

    def w_call(self, node) -> None:
        named, given = node.child_by_field_name("name"), node.child_by_field_name("arguments")
        shown = text(node.child_by_field_name("object"))
        chain = self.value(node)
        if chain == UNKNOWN:
            chain = UNKNOWN + ("." + text(named) + "()",)
        self.call(node, chain, len(given.named_children), (shown + "." if shown else "") + text(named), at=named)
        over = self.value(node.child_by_field_name("object")) if shown else UNKNOWN
        for one in node.named_children:
            if one.id == given.id:
                for argument in given.named_children:
                    self.over = over
                    self.walk(argument)
                self.over = UNKNOWN
            else:
                self.walk(one)

    over = UNKNOWN                                      # what a lambda being read is applied to: list.forEach(x -> …)

    def w_lambda(self, node) -> None:
        over, self.over = self.over, UNKNOWN
        given = node.child_by_field_name("parameters")
        names = {}
        if given.type == "identifier":
            names[text(given)] = over + ("[]",) if over != UNKNOWN else UNKNOWN
        elif given.type == "inferred_parameters":
            plain = children(given, "identifier")
            names = {text(c): over + ("[]",) if over != UNKNOWN and len(plain) == 1 else UNKNOWN for c in plain}
        else:
            names = {name: self.typed(kind) for name, kind, _ in self.parameters(given)[0]}
        self.env.append(names)
        self.walk(node.child_by_field_name("body"))
        self.env.pop()

    def w_reference(self, node) -> None:
        parts = node.named_children
        if parts:
            first = self.value(parts[0]) if parts[0].type in self.values else self.typed(parts[0])
            if len(parts) > 1:
                self.refer(node, first + ("." + text(parts[-1]),) if not first[0].startswith(":") else (first[0][1:], "." + text(parts[-1])))
            elif text(node).endswith("::new"):
                self.refer(node, (_bare(parts[0]),))

    def w_new(self, node) -> None:
        kind, given = node.child_by_field_name("type"), node.child_by_field_name("arguments")
        body = child(node, "class_body")
        self.call(node, ("new " + flat(kind),), len(given.named_children) if given is not None else 0, _bare(kind))
        self.walk_children(given)
        if body is not None:                           # new Runnable() { public void run() {…} }: read as part of this function
            self.env.append({})
            for one in body.named_children:
                if one.type == "method_declaration" and one.child_by_field_name("body") is not None:
                    self.nested(text(one.child_by_field_name("name")), self.parameters(one.child_by_field_name("parameters"))[0],
                                one.child_by_field_name("body"))
            self.env.pop()

    def w_chained(self, node) -> None:                 # super(…) and this(…)
        kind, given = node.child_by_field_name("constructor"), node.child_by_field_name("arguments")
        self.call(node, (text(kind) + "()",), len(given.named_children), text(kind))
        self.walk_children(given)

    def v_field(self, node, depth) -> tuple:
        held = node.child_by_field_name("object") or node.child_by_field_name("scope")
        return self.value(held, depth) + ("." + text(node.child_by_field_name("field") or node.child_by_field_name("name")),)

    def v_call(self, node, depth) -> tuple:
        name, held = text(node.child_by_field_name("name")), node.child_by_field_name("object")
        return (name + "()",) if held is None else self.value(held, depth) + ("." + name + "()",)

    def v_new(self, node, depth) -> tuple:
        return self.typed(node.child_by_field_name("type"))

    def v_cast(self, node, depth) -> tuple:
        return self.typed(node.child_by_field_name("type"))

    def v_element(self, node, depth) -> tuple:
        return self.value(node.child_by_field_name("array"), depth) + ("[]",)

    def v_either(self, node, depth) -> tuple:
        first = self.value(node.child_by_field_name("consequence"), depth)
        return first if first not in (UNKNOWN, LITERAL) else self.value(node.child_by_field_name("alternative"), depth)


_TYPES = ("user_type", "nullable_type", "function_type", "parenthesized_type", "non_nullable_type")
_ITSELF = ("let", "also", "takeIf", "takeUnless", "use")          # x.let { it … }: `it` is x


class KotlinReader(Reader):
    blocks = frozenset({"block", "function_body", "control_structure_body", "if_expression", "when_entry", "catch_block"})
    walkers = {
        "package_header": "w_package", "import": "w_import", "class_declaration": "w_type", "object_declaration": "w_type",
        "companion_object": "w_companion", "function_declaration": "w_function", "secondary_constructor": "w_constructor",
        "property_declaration": "w_property", "call_expression": "w_call", "for_statement": "w_each",
        "callable_reference": "w_reference", "lambda_literal": "w_lambda", "type_alias": "w_alias", "getter": "w_accessor",
        "setter": "w_accessor", "object_literal": "w_object", "infix_expression": "w_infix",
    }
    values = {
        "identifier": "v_name", "this_expression": "v_this", "super_expression": "v_super", "navigation_expression": "v_field",
        "call_expression": "v_call", "parenthesized_expression": "v_inner", "as_expression": "v_cast", "unary_expression": "v_bang",
        "index_expression": "v_element", "elvis_expression": "v_first", "binary_expression": "v_elvis", "if_expression": "v_unknown",
        "await_expression": "v_held",
    }

    def w_package(self, node) -> None:
        self.facts.space = text(child(node, "qualified_identifier", "identifier"))
        self.space = [self.facts.space]

    def w_import(self, node) -> None:
        path = text(node.named_children[0])
        alias = text(node.named_children[1]) if len(node.named_children) > 1 else None
        if text(node).rstrip().endswith("*"):
            self.facts.usings.append(path)
        else:
            self.facts.aliases[alias or path.rpartition(".")[2]] = path
        self.imported(path, None, alias)

    def marks(self, node) -> list[str]:
        mods = child(node, "modifiers")
        out = []
        for one in mods.named_children if mods is not None else ():
            if one.type == "annotation":
                out.append(_bare(one).lstrip("@").split("(")[0])
            elif text(one) in ("abstract", "suspend", "override", "inline", "data", "sealed"):
                out.append(text(one))
        return out

    def w_type(self, node) -> None:
        name = text(node.child_by_field_name("name") or child(node, "identifier"))
        body = child(node, "class_body", "enum_class_body")
        kind = "object" if node.type == "object_declaration" else next(
            (c.type for c in node.children if c.type in ("interface", "class", "object")), "class")
        kind = "enum" if body is not None and body.type == "enum_class_body" else kind
        bases, built = [], []
        for one in children(child(node, "delegation_specifiers"), "delegation_specifier"):
            made = child(one, "constructor_invocation")
            bases.append(_bare(child(made, "user_type") if made is not None else child(one, *_TYPES)))
            built += [made] if made is not None else []
        given = children(child(child(node, "primary_constructor"), "class_parameters"), "class_parameter")
        self.open_type(node, name, kind, bases, None, self.marks(node))
        if self.caller != "<module>":
            return
        params = [(text(child(one, "identifier")), child(one, *_TYPES), "=" in [c.type for c in one.children]) for one in given]
        qualname = self.qualified(name)
        self.facts.arity[(qualname, line(node))] = (sum(not p[2] for p in params), len(params))
        self.types.append(name)
        scope = {}
        for one, (field_name, kind_node, _) in zip(given, params):
            if any(c.type in ("val", "var") for c in one.children):
                self.add_field(field_name, self.typed(kind_node), kind_node)
            else:
                scope[field_name] = self.typed(kind_node)
                if kind_node is not None:
                    self.facts.uses.append((qualname, flat(kind_node), line(kind_node)))
        env, self.env = self.env, [scope]
        for made in built:                              # class A : B(x)
            arguments = child(made, "value_arguments")
            self.call(made, ("new " + flat(child(made, "user_type")),), len(arguments.named_children) if arguments is not None else 0,
                      _bare(child(made, "user_type")))
            self.walk_children(arguments) if arguments is not None else None
        if body is not None:
            self.walk_children(body)
        self.env = env
        self.types.pop()

    def w_companion(self, node) -> None:               # A.mk() is found on A
        body = child(node, "class_body")
        if body is not None:
            self.walk_children(body)

    def w_object(self, node) -> None:
        for one in children(child(node, "class_body"), "function_declaration"):
            self.nested(text(one.child_by_field_name("name")), self.parameters(one)[0], child(one, "function_body"))

    def parameters(self, node) -> tuple[list[tuple], tuple[int, int]]:
        holder = child(node, "function_value_parameters")
        params, variadic, pending = [], False, False
        for one in holder.children if holder is not None else ():
            if one.type == "parameter_modifiers":
                pending = "vararg" in text(one)
            elif one.type == "parameter":
                params.append((text(child(one, "identifier")), child(one, *_TYPES), pending))
                variadic, pending = variadic or pending, False
            elif one.type == "=" and params:
                params[-1] = (*params[-1][:2], True)
        return params, (sum(not p[2] for p in params), MANY if variadic else len(params))

    def w_function(self, node) -> None:
        named, body = node.child_by_field_name("name"), child(node, "function_body")
        params, arity = self.parameters(node)
        before, after, seen = None, None, False
        for one in node.named_children:
            if one.type == "function_value_parameters":
                seen = True
            elif one.type in _TYPES:
                before, after = (before, one) if seen else (one, after)
        result = None
        if after is None and body is not None and body.children and body.children[0].type == "=":
            env, self.env = self.env, [*self.env, {p[0]: self.typed(p[1]) for p in params}]
            result = self.value(body.named_children[-1] if body.named_children else None)
            self.env = env
        marks = self.marks(node)
        if before is not None:                          # fun String.shout()
            marks.append("extension")
        self.function(node, text(named), params, flat(after) if after is not None else None, body, marks,
                      owner=_bare(before).rstrip("?") if before is not None else None, arity=arity, result=result)

    def w_constructor(self, node) -> None:
        params, arity = self.parameters(node)
        name = self.types[-1] if self.types else "constructor"
        self.function(node, name, params, None, child(node, "block"), ["constructor"], arity=arity)

    def w_accessor(self, node) -> None:
        self.walk_children(node)

    def w_alias(self, node) -> None:
        named, kind = child(node, "identifier"), child(node, *_TYPES)
        if named is not None and kind is not None:
            self.facts.typedefs[text(named)] = flat(kind)

    def w_property(self, node) -> None:
        holder = child(node, "variable_declaration")
        value = None
        seen = False
        for one in node.children:
            if one.type == "=":
                seen = True
            elif seen and one.is_named:
                value = one
                break
        lazy = child(node, "property_delegate")
        if holder is None:                              # val (a, b) = …
            self.walk_children(node)
            return
        kind, name = child(holder, *_TYPES), text(child(holder, "identifier"))
        if kind is not None:
            chain = self.typed(kind)
        elif value is not None:
            chain = self.value(value)
        else:
            lambda_ = child(child(child(lazy, "call_expression"), "annotated_lambda"), "lambda_literal") if lazy is not None else None
            chain = self.value(lambda_.named_children[-1]) if lambda_ is not None and lambda_.named_children else UNKNOWN
        if self.caller != "<module>":
            self.walk_children(node)
            self.bind(name, chain)
            self.use(kind)
        else:
            if self.types:
                self.add_field(name, chain, kind)
            else:
                self.facts.fields.append(("", name, chain))
            self.walk_children(node)

    def arguments(self, node) -> tuple[int, list]:
        given = child(node, "value_arguments")
        lambdas = children(node, "annotated_lambda", "lambda_literal")
        return (len(given.named_children) if given is not None else 0) + len(lambdas), lambdas

    def w_call(self, node) -> None:
        function = node.named_children[0]
        count, lambdas = self.arguments(node)
        chain = self.value(node)
        named = function.named_children[-1] if function.type == "navigation_expression" else function
        if chain == UNKNOWN and function.type == "navigation_expression":
            chain = UNKNOWN + ("." + text(named) + "()",)
        if function.type in ("identifier", "navigation_expression"):
            self.call(node, chain, count, text(function), at=named)
        over = self.value(function.named_children[0]) if function.type == "navigation_expression" else UNKNOWN
        self.walk(function) if function.type != "identifier" else None
        for one in node.named_children[1:]:
            self.over = (over if text(named) in _ITSELF else over + ("[]",)) if one.type in ("annotated_lambda", "lambda_literal") \
                and over != UNKNOWN else UNKNOWN
            self.within = over if text(named) in ("apply", "run", "with") else UNKNOWN
            self.walk(one)
        self.over = self.within = UNKNOWN

    over = within = UNKNOWN

    def w_infix(self, node) -> None:
        self.walk_children(node)

    def w_lambda(self, node) -> None:
        over, self.over = self.over, UNKNOWN
        given = child(node, "lambda_parameters")
        names = children(given, "variable_declaration") if given is not None else []
        if names:
            scope = {text(child(one, "identifier")): self.typed(child(one, *_TYPES)) if child(one, *_TYPES) is not None
                     else over if len(names) == 1 else UNKNOWN for one in names}
        else:
            scope = {"it": over}
        self.env.append(scope)
        for one in node.named_children:
            if given is None or one.id != given.id:
                self.walk(one)
        self.env.pop()

    def w_reference(self, node) -> None:
        parts = [c for c in node.named_children if c.type in ("identifier", "user_type")]
        if parts:
            self.refer(node, tuple([_bare(parts[0]), *("." + text(p) for p in parts[1:])]))

    def w_each(self, node) -> None:
        self.env.append({})
        holder = child(node, "variable_declaration")
        rest = [c for c in node.named_children if holder is None or c.id != holder.id]
        if holder is not None and rest:
            kind = child(holder, *_TYPES)
            self.bind(text(child(holder, "identifier")), self.typed(kind) if kind is not None else self.value(rest[0]) + ("[]",))
        for one in rest:
            self.walk(one)
        self.env.pop()

    def v_field(self, node, depth) -> tuple:
        return self.value(node.named_children[0], depth) + ("." + text(node.named_children[-1]),)

    def v_call(self, node, depth) -> tuple:
        function = node.named_children[0]
        if function.type == "navigation_expression" and text(function.named_children[-1]) in ("also", "apply", "takeIf"):
            return self.value(function.named_children[0], depth)
        return self.called(self.value(function, depth))

    def v_cast(self, node, depth) -> tuple:
        return self.typed(node.named_children[-1])

    def v_bang(self, node, depth) -> tuple:            # x!!
        return self.value(node.named_children[0], depth)

    def v_first(self, node, depth) -> tuple:
        return self.value(node.named_children[0], depth)

    def v_elvis(self, node, depth) -> tuple:
        return self.value(node.named_children[0], depth) if any(c.type == "?:" for c in node.children) else UNKNOWN

    def v_element(self, node, depth) -> tuple:
        return self.value(node.named_children[0], depth) + ("[]",)

    def v_unknown(self, node, depth) -> tuple:
        return UNKNOWN
