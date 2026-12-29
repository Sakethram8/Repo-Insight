# parse/typed/php.py
"""PHP: namespaces, typed and constructor-assigned properties, `@var` and `@return` in comments."""
from __future__ import annotations

import re

from .base import MANY, UNKNOWN, Reader, child, children, flat, line, text

_SAID = {tag: re.compile(rf"@{tag}\s+\??\\?([A-Za-z_][\w\\]*(?:\[\])?)") for tag in ("var", "return")}
_PLAIN = {"int", "string", "bool", "float", "array", "mixed", "void", "null", "object", "callable", "iterable", "false", "true"}


def _var(node) -> str:
    return text(node).lstrip("$&.")


class PhpReader(Reader):
    reads_bodies = True
    walkers = {
        "namespace_definition": "w_namespace", "namespace_use_declaration": "w_use", "class_declaration": "w_type",
        "interface_declaration": "w_type", "trait_declaration": "w_type", "enum_declaration": "w_type", "use_declaration": "w_trait",
        "method_declaration": "w_function", "function_definition": "w_function", "property_declaration": "w_property",
        "function_call_expression": "w_call", "member_call_expression": "w_call", "nullsafe_member_call_expression": "w_call",
        "scoped_call_expression": "w_call", "object_creation_expression": "w_new", "assignment_expression": "w_assign",
        "foreach_statement": "w_each", "anonymous_function": "w_closure", "anonymous_function_creation_expression": "w_closure",
        "arrow_function": "w_closure", "catch_clause": "w_catch", "class_constant_access_expression": "w_constant",
        "attribute": "w_attribute",
    }
    values = {
        "variable_name": "v_variable", "name": "v_name", "qualified_name": "v_qualified", "relative_scope": "v_relative",
        "member_access_expression": "v_field", "nullsafe_member_access_expression": "v_field", "member_call_expression": "v_call",
        "nullsafe_member_call_expression": "v_call", "scoped_call_expression": "v_call", "function_call_expression": "v_call",
        "scoped_property_access_expression": "v_static", "object_creation_expression": "v_new", "parenthesized_expression": "v_inner",
        "subscript_expression": "v_element", "assignment_expression": "v_assigned", "clone_expression": "v_inner",
    }

    def w_namespace(self, node) -> None:
        named, body = node.child_by_field_name("name"), node.child_by_field_name("body")
        space = text(named).replace("\\", ".")
        self.space = [space] if space else []
        self.facts.space = self.facts.space or space
        if body is not None:
            self.walk_children(body)

    def w_use(self, node) -> None:
        before = child(node, "namespace_name")
        prefix = text(before).replace("\\", ".") + "." if before is not None else ""
        for one in [*children(node, "namespace_use_clause"), *children(node.child_by_field_name("body"), "namespace_use_clause")]:
            alias = one.child_by_field_name("alias")
            named = next((c for c in one.named_children if c.type in ("qualified_name", "name")), None)
            path = prefix + text(named).strip("\\").replace("\\", ".")
            name = text(alias) if alias is not None else path.rpartition(".")[2]
            self.facts.aliases[name] = path
            self.imported(path, None, name)

    def w_type(self, node) -> None:
        bases = [text(c).strip("\\").replace("\\", ".") for clause in children(node, "base_clause", "class_interface_clause")
                 for c in children(clause, "name", "qualified_name")]
        name = text(node.child_by_field_name("name"))
        kind = node.type.split("_")[0]
        self.open_type(node, name, kind, bases, node.child_by_field_name("body"))

    def w_trait(self, node) -> None:                   # use Loggable; its methods are the class's
        for one in children(node, "name", "qualified_name"):
            if self.types:
                self.facts.bases_added.append((".".join(self.types), text(one).strip("\\").replace("\\", ".")))

    def w_attribute(self, node) -> None:
        named = child(node, "name", "qualified_name")
        if self.types and named is not None:
            self.facts.uses.append((".".join(self.types), text(named), line(node)))
        self.walk_children(node)

    def said(self, node, tag: str) -> tuple:
        """The type a doc comment gives: `@var Repo $r`, `@return Repo`."""
        above = node.prev_named_sibling
        if above is None or above.type != "comment":
            return UNKNOWN
        found = _SAID[tag].search(text(above))
        return (":" + found.group(1),) if found and found.group(1).lower() not in _PLAIN else UNKNOWN

    def w_property(self, node) -> None:
        kind = node.child_by_field_name("type")
        for one in children(node, "property_element"):
            named = one.child_by_field_name("name")
            chain = self.typed(kind) if kind is not None else self.said(node, "var")
            self.add_field(_var(named), chain, kind)

    def parameters(self, node) -> tuple[list[tuple], tuple[int, int]]:
        params, variadic = [], False
        for one in children(node, "simple_parameter", "variadic_parameter", "property_promotion_parameter"):
            variadic = variadic or one.type == "variadic_parameter"
            params.append((_var(one.child_by_field_name("name")), one.child_by_field_name("type"),
                           one.type == "variadic_parameter" or one.child_by_field_name("default_value") is not None))
        return params, (sum(not p[2] for p in params), MANY if variadic else len(params))

    def w_function(self, node) -> None:
        given = node.child_by_field_name("parameters")
        params, arity = self.parameters(given)
        kind = node.child_by_field_name("return_type")
        for one in children(given, "property_promotion_parameter"):
            self.add_field(_var(one.child_by_field_name("name")), self.typed(one.child_by_field_name("type")), one.child_by_field_name("type"))
        marks = [c.type.split("_")[0] for c in node.named_children if c.type in ("static_modifier", "abstract_modifier")]
        marks += [text(child(c, "name", "qualified_name")) for group in children(node.child_by_field_name("attributes"), "attribute_group")
                  for c in children(group, "attribute")]
        result = self.said(node, "return") if kind is None else None
        self.function(node, text(node.child_by_field_name("name")), params, flat(kind) if kind is not None else None,
                      node.child_by_field_name("body"), marks, arity=arity, result=result)

    def w_closure(self, node) -> None:
        params, _ = self.parameters(node.child_by_field_name("parameters"))
        self.env.append({name: self.typed(kind) for name, kind, _ in params})
        self.walk(node.child_by_field_name("body"))
        self.env.pop()

    def w_catch(self, node) -> None:
        if node.child_by_field_name("name") is not None:
            self.bind(_var(node.child_by_field_name("name")), self.typed(node.child_by_field_name("type")))
        self.walk_children(node)

    def w_assign(self, node) -> None:
        left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
        self.walk(right)
        if left is None:
            return
        if left.type == "variable_name":
            said = self.said(node.parent, "var") if node.parent is not None and node.parent.type == "expression_statement" else UNKNOWN
            self.bind(_var(left), said if said != UNKNOWN else self.value(right))
        elif left.type == "member_access_expression" and text(left.child_by_field_name("object")) == "$this" and self.types:
            chain = self.value(right)
            if chain[0] != "!" and chain != UNKNOWN:
                self.add_field(text(left.child_by_field_name("name")), chain)
        else:
            self.walk(left)

    def w_each(self, node) -> None:
        over = node.named_children[0]
        self.walk(over)
        target = node.named_children[1] if len(node.named_children) > 1 else None
        if target is not None and target.type == "pair":
            target = target.named_children[-1]
        if target is not None and target.type == "variable_name":
            self.bind(_var(target), self.value(over) + ("[]",))
        for one in node.named_children[2:]:
            self.walk(one)

    def w_constant(self, node) -> None:
        if self.caller != "<module>" and node.named_children and node.named_children[0].type in ("name", "qualified_name"):
            self.facts.uses.append((self.caller, text(node.named_children[0]), line(node)))      # Foo::class

    def w_call(self, node) -> None:
        named = node.child_by_field_name("name") or node.child_by_field_name("function")
        given = node.child_by_field_name("arguments")
        chain = self.value(node)
        held = node.child_by_field_name("object") or node.child_by_field_name("scope")
        if named.type in ("name", "qualified_name"):
            if chain == UNKNOWN:
                chain = UNKNOWN + ("." + text(named) + "()",)
            shown = (text(held).replace("$", "") + "." if held is not None else "") + text(named)
            self.call(node, chain, len(given.named_children) if given is not None else -1, shown, at=named)
        self.walk_children(node)

    def w_new(self, node) -> None:
        kind = next((c for c in node.named_children if c.type in ("name", "qualified_name", "relative_scope")), None)
        given = child(node, "arguments")
        if kind is not None:
            self.call(node, ("new " + text(kind),), len(given.named_children) if given is not None else 0, text(kind))
        self.walk_children(node)

    def v_variable(self, node, depth) -> tuple:
        name = _var(node)
        return ("this",) if name == "this" else self.lookup(name) or UNKNOWN

    def v_name(self, node, depth) -> tuple:
        return (text(node),)

    def v_qualified(self, node, depth) -> tuple:
        words = text(node).strip("\\").split("\\")
        return (words[0], *("." + w for w in words[1:]))

    def v_relative(self, node, depth) -> tuple:
        return ("super",) if text(node) == "parent" else ("this",)

    def v_field(self, node, depth) -> tuple:
        return self.value(node.child_by_field_name("object"), depth) + ("." + text(node.child_by_field_name("name")),)

    def v_static(self, node, depth) -> tuple:
        return self.value(node.child_by_field_name("scope"), depth) + ("." + _var(node.child_by_field_name("name")),)

    def v_call(self, node, depth) -> tuple:
        held = node.child_by_field_name("object") or node.child_by_field_name("scope")
        named = node.child_by_field_name("name")
        if held is None:
            return self.called(self.value(node.child_by_field_name("function"), depth))
        return self.value(held, depth) + ("." + text(named) + "()",) if named.type == "name" else UNKNOWN

    def v_new(self, node, depth) -> tuple:
        kind = next((c for c in node.named_children if c.type in ("name", "qualified_name", "relative_scope")), None)
        return (":" + text(kind),) if kind is not None else UNKNOWN

    def v_element(self, node, depth) -> tuple:
        return self.value(node.named_children[0], depth) + ("[]",)

    def v_assigned(self, node, depth) -> tuple:
        return self.value(node.child_by_field_name("right"), depth)
