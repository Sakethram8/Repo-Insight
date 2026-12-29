# parse/typed/rust.py
"""Rust. Calls inside macros (`assert_eq!(store.len(), 1)`) are read from the macro's words."""
from __future__ import annotations

from .base import UNKNOWN, Reader, child, children, flat, line, text


def _bare(node) -> str:
    """`&mut a::B<T>` → `a::B`"""
    while node is not None and node.type in ("reference_type", "pointer_type"):
        node = node.child_by_field_name("type")
    if node is not None and node.type == "generic_type":
        node = node.child_by_field_name("type")
    if node is not None and node.type == "dynamic_type":
        return _bare(node.named_children[0]) if node.named_children else ""
    return flat(node).replace("::", ".") if node is not None else ""


class RustReader(Reader):
    blocks = frozenset({"block", "match_arm", "if_expression", "while_expression", "for_expression"})
    walkers = {
        "use_declaration": "w_use", "mod_item": "w_mod", "function_item": "w_function", "function_signature_item": "w_function",
        "struct_item": "w_struct", "union_item": "w_struct", "enum_item": "w_struct", "trait_item": "w_trait", "impl_item": "w_impl",
        "type_item": "w_alias", "macro_definition": "w_macro", "macro_invocation": "w_expand", "call_expression": "w_call",
        "struct_expression": "w_literal", "let_declaration": "w_let", "let_condition": "w_condition", "for_expression": "w_each",
        "closure_expression": "w_closure", "const_item": "w_static", "static_item": "w_static", "match_expression": "w_match",
        "attribute_item": "w_skip",
    }
    values = {
        "identifier": "v_name", "self": "v_this", "field_expression": "v_field", "call_expression": "v_call",
        "scoped_identifier": "v_path", "generic_function": "v_generic", "reference_expression": "v_inner", "unary_expression": "v_inner",
        "parenthesized_expression": "v_inner", "try_expression": "v_held", "await_expression": "v_held", "struct_expression": "v_literal",
        "index_expression": "v_element", "type_cast_expression": "v_cast", "generic_type": "v_type", "type_identifier": "v_name",
        "scoped_type_identifier": "v_path",
    }

    def top(self, root) -> None:
        self.facts.space = module_path(self.rel)
        self.space = [self.facts.space] if self.facts.space else []
        self.walk_children(root)

    def w_skip(self, node) -> None:
        pass

    def w_use(self, node) -> None:
        def follow(one, before: list[str]) -> None:
            if one is None:
                return
            if one.type == "use_as_clause":
                path = [*before, *text(one.child_by_field_name("path")).split("::")]
                name(path, text(one.child_by_field_name("alias")))
            elif one.type == "scoped_use_list":
                path = one.child_by_field_name("path")
                for item in one.child_by_field_name("list").named_children:
                    follow(item, [*before, *(text(path).split("::") if path is not None else [])])
            elif one.type == "use_list":
                for item in one.named_children:
                    follow(item, before)
            elif one.type == "use_wildcard":
                path = [*before, *(text(one.named_children[0]).split("::") if one.named_children else [])]
                self.facts.usings.append(".".join(path))
                self.imported(".".join(path))
            elif one.type in ("identifier", "scoped_identifier", "self", "crate", "super"):
                path = [*before, *text(one).split("::")]
                if path[-1] == "self" and len(path) > 1:
                    path.pop()
                name(path, path[-1])

        def name(path: list[str], alias: str) -> None:
            self.facts.aliases[alias] = ".".join(path)
            self.imported(".".join(path), None, alias)
        follow(node.child_by_field_name("argument"), [])

    def w_mod(self, node) -> None:
        body = node.child_by_field_name("body")
        if body is not None:
            self.space.append(text(node.child_by_field_name("name")))
            self.walk_children(body)
            self.space.pop()

    def attributes(self, node) -> list[str]:
        out, prev = [], node.prev_named_sibling
        while prev is not None and prev.type in ("attribute_item", "line_comment"):
            if prev.type == "attribute_item":
                out.append(text(child(prev, "attribute")).split("(")[0].strip())
            prev = prev.prev_named_sibling
        return out

    def parameters(self, node) -> list[tuple]:
        params = []
        for one in children(node, "parameter"):
            named = one.child_by_field_name("pattern")
            while named is not None and named.type in ("mut_pattern", "reference_pattern", "ref_pattern"):
                named = named.named_children[-1] if named.named_children else None
            params.append((text(named) if named is not None and named.type == "identifier" else f"arg{len(params) + 1}",
                           one.child_by_field_name("type"), False))
        return params

    def w_function(self, node) -> None:
        kind = node.child_by_field_name("return_type")
        given = node.child_by_field_name("parameters")
        marks = self.attributes(node) + ([] if child(given, "self_parameter") is not None or not self.types else ["static"])
        self.function(node, text(node.child_by_field_name("name")), self.parameters(given), flat(kind) if kind is not None else None,
                      node.child_by_field_name("body"), marks)

    def w_struct(self, node) -> None:
        name, body = text(node.child_by_field_name("name")), node.child_by_field_name("body")
        self.open_type(node, name, node.type.split("_")[0], decorators=[a for a in self.attributes(node) if a != "derive"])
        self.types.append(name)
        for one in children(body, "field_declaration"):
            kind = one.child_by_field_name("type")
            self.add_field(text(one.child_by_field_name("name")), self.typed(kind), kind)
        if body is not None and body.type == "ordered_field_declaration_list":
            for i, kind in enumerate(body.children_by_field_name("type")):
                self.add_field(str(i), self.typed(kind), kind)
        for variant in children(body, "enum_variant"):
            for kind in children(variant.child_by_field_name("body"), "type_identifier", "generic_type", "scoped_type_identifier"):
                self.facts.uses.append((self.qualified("")[:-1], flat(kind), line(kind)))
        self.types.pop()

    def w_trait(self, node) -> None:
        above = node.child_by_field_name("bounds")
        self.open_type(node, text(node.child_by_field_name("name")), "trait",
                       [_bare(c) for c in children(above, "type_identifier", "generic_type", "scoped_type_identifier")],
                       node.child_by_field_name("body"))

    def w_impl(self, node) -> None:
        kind, trait = _bare(node.child_by_field_name("type")), node.child_by_field_name("trait")
        body = node.child_by_field_name("body")
        if trait is not None and kind:
            self.facts.bases_added.append((kind, _bare(trait)))
        if body is not None and kind:
            self.inside_type(kind.rpartition(".")[2], body)

    def w_alias(self, node) -> None:
        if not self.types:
            self.facts.typedefs[text(node.child_by_field_name("name"))] = flat(node.child_by_field_name("type"))

    def w_static(self, node) -> None:
        if self.caller == "<module>" and not self.types:
            self.facts.fields.append(("", text(node.child_by_field_name("name")), self.typed(node.child_by_field_name("type"))))
        self.walk_children(node)

    def w_macro(self, node) -> None:
        if self.caller == "<module>" and not self.types:
            self.function(node, text(node.child_by_field_name("name")), [], decorators=["macro"], arity=(0, 99))

    # -- calls ---------------------------------------------------------------------------

    def w_call(self, node) -> None:
        function, given = node.child_by_field_name("function"), node.child_by_field_name("arguments")
        chain = self.value(node)
        plain = function.child_by_field_name("function") if function.type == "generic_function" else function
        named = plain.child_by_field_name("field") if plain.type == "field_expression" else plain
        if chain == UNKNOWN and plain.type == "field_expression":
            chain = UNKNOWN + ("." + text(named) + "()",)
        if plain.type in ("identifier", "field_expression", "scoped_identifier"):
            self.call(node, chain, len(given.named_children), text(plain), at=named)
        over = UNKNOWN
        if plain.type == "field_expression":
            over = self.value(plain.child_by_field_name("value"))
            self.walk(plain.child_by_field_name("value"))
        for one in given.named_children:
            self.hand_on([one])
            if one.type == "scoped_identifier":
                self.refer(one, self.value(one))
            self.over = over + ("[]",) if over != UNKNOWN else UNKNOWN
            self.walk(one)
        self.over = UNKNOWN

    over = UNKNOWN

    def w_expand(self, node) -> None:
        named, tokens = node.child_by_field_name("macro"), child(node, "token_tree")
        self.call(node, (text(named) + "!()",), -1, text(named))
        if tokens is not None and not self.reread(tokens):
            self.tokens(tokens)

    def reread(self, tokens) -> bool:
        """`assert!(…)` holds ordinary expressions: read them as such, if they are."""
        inside = text(tokens)[1:-1]
        if "(" not in inside or self.depth >= MAX_NEST - 2 or len(inside) > 100_000:
            return "(" not in inside
        row, column = tokens.start_point
        source = "fn f() {(\n" + " " * (column + 1) + inside + "\n);}"
        root = self.parser.parse(source.encode()).root_node
        if root.has_error:
            return False
        shift, self.shift, self.depth = self.shift, self.shift + row - 1, self.depth + 1
        for one in child(root.named_children[0], "block").named_children:
            self.walk(one)
        self.shift, self.depth = shift, self.depth - 1
        return True

    def tokens(self, tree) -> None:
        """Calls among a macro's words: `a.b(…)`, `A::b(…)`, `f(…)`."""
        parts, seen = tree.children, 0
        for i, one in enumerate(parts):
            if one.type != "token_tree":
                continue
            seen += 1
            if seen <= 400 and self.depth < MAX_NEST:
                self.depth += 1
                self.tokens(one)
                self.depth -= 1
            if not text(one).startswith("(") or i == 0 or parts[i - 1].type not in ("identifier",):
                continue
            words, j = [text(parts[i - 1])], i - 2
            while j >= 1 and text(parts[j]) in (".", "::") and parts[j - 1].type in ("identifier", "self", "super", "crate"):
                words.insert(0, text(parts[j - 1]))
                j -= 2
            if j >= 0 and text(parts[j]) in (".", "::"):
                chain = UNKNOWN + ("." + words[-1] + "()",)
            else:
                first = "this" if words[0] == "self" else words[0]
                head = self.lookup(first) or (first,)
                chain = self.called(head + tuple("." + w for w in words[1:]))
            if chain != UNKNOWN:
                self.call(one, chain, -1, ".".join(words), at=parts[i - 1])

    def w_literal(self, node) -> None:
        kind = node.child_by_field_name("name")
        self.call(node, ("new " + flat(kind),), -1, _bare(kind))
        self.walk_children(node)

    def pattern(self, node, chain: tuple) -> None:
        """Bind the names of a pattern: `x`, `Some(x)`, `Ok(mut x)`, `(a, b)`."""
        if node is None:
            return
        if node.type == "identifier":
            self.bind(text(node), chain)
        elif node.type in ("mut_pattern", "ref_pattern", "reference_pattern", "match_pattern"):
            self.pattern(node.named_children[-1] if node.named_children else None, chain)
        elif node.type == "tuple_struct_pattern":
            inner = node.named_children[1:]
            held = chain + ("~",) if text(node.child_by_field_name("type")) in ("Some", "Ok") and chain != UNKNOWN else UNKNOWN
            for one in inner:
                self.pattern(one, held if len(inner) == 1 else UNKNOWN)
        elif node.type in ("tuple_pattern", "slice_pattern", "struct_pattern", "or_pattern", "captured_pattern", "field_pattern"):
            for one in node.named_children:
                if one.type != "type_identifier":
                    self.pattern(one, UNKNOWN)
            for one in children(node, "shorthand_field_identifier"):
                self.bind(text(one), UNKNOWN)

    def w_let(self, node) -> None:
        kind, value = node.child_by_field_name("type"), node.child_by_field_name("value")
        if value is not None:
            self.walk(value)
        self.pattern(node.child_by_field_name("pattern"), self.typed(kind) if kind is not None else self.value(value))
        self.use(kind)
        other = node.child_by_field_name("alternative")
        if other is not None:
            self.walk(other)

    def w_condition(self, node) -> None:
        self.walk(node.child_by_field_name("value"))
        self.pattern(node.child_by_field_name("pattern"), self.value(node.child_by_field_name("value")))

    def w_match(self, node) -> None:
        value = node.child_by_field_name("value")
        self.walk(value)
        for arm in children(node.child_by_field_name("body"), "match_arm"):
            self.env.append({})
            self.pattern(arm.child_by_field_name("pattern"), self.value(value))
            for one in arm.named_children:
                if one != arm.child_by_field_name("pattern"):
                    self.walk(one)
            self.env.pop()

    def w_each(self, node) -> None:
        self.env.append({})
        over = node.child_by_field_name("value")
        self.walk(over)
        self.pattern(node.child_by_field_name("pattern"), self.value(over) + ("[]",))
        self.walk(node.child_by_field_name("body"))
        self.env.pop()

    def w_closure(self, node) -> None:
        over, self.over = self.over, UNKNOWN
        self.env.append({})
        given = [c for c in node.child_by_field_name("parameters").named_children]
        for one in given:
            if one.type == "parameter":
                self.pattern(one.child_by_field_name("pattern"), self.typed(one.child_by_field_name("type")))
            else:
                self.pattern(one, over if len(given) == 1 else UNKNOWN)
        self.walk(node.child_by_field_name("body"))
        self.env.pop()

    # -- values --------------------------------------------------------------------------

    def v_field(self, node, depth) -> tuple:
        return self.value(node.child_by_field_name("value"), depth) + ("." + text(node.child_by_field_name("field")),)

    def v_call(self, node, depth) -> tuple:
        function = node.child_by_field_name("function")
        if function.type == "identifier" and text(function) in ("Some", "Ok"):      # held by it, and unwrapped as such later
            given = node.child_by_field_name("arguments")
            return self.value(given.named_children[0] if given.named_children else None, depth)
        return self.called(self.value(function, depth))

    def v_path(self, node, depth) -> tuple:
        path, name = node.child_by_field_name("path"), text(node.child_by_field_name("name"))
        if path is None:
            return (name,)
        words = _bare(path).split(".")
        if words == ["Self"]:
            return ("this", "." + name)
        return (words[0], *("." + w for w in words[1:]), "." + name)

    def v_generic(self, node, depth) -> tuple:
        return self.value(node.child_by_field_name("function"), depth)

    def v_type(self, node, depth) -> tuple:
        words = _bare(node).split(".")
        return (words[0], *("." + w for w in words[1:]))

    def v_literal(self, node, depth) -> tuple:
        return self.typed(node.child_by_field_name("name"))

    def v_element(self, node, depth) -> tuple:
        return self.value(node.named_children[0], depth) + ("[]",)

    def v_cast(self, node, depth) -> tuple:
        return self.typed(node.child_by_field_name("type"))


MAX_NEST = 120


def module_path(rel: str) -> str:
    """`crates/core/src/a/mod.rs` → `crates/core.a` as words: the crate's folder, then its modules.
    The folder is replaced by the crate's name in languages/typed.py."""
    parts = rel.split("/")
    parts[-1] = parts[-1].removesuffix(".rs")
    if parts[-1] in ("mod", "lib", "main"):
        parts.pop()
    if "src" in parts:
        cut = len(parts) - 1 - parts[::-1].index("src")
        return ".".join(["@" + "/".join(parts[:cut]), *parts[cut + 1:]])
    return ".".join(["@", *parts])
