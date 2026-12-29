# parse/typed/ruby.py
"""Ruby. No types are written, so values are followed from `Foo.new` through variables, `@fields`
and what methods return; what stays unknown is linked only when one class has a method of that name."""
from __future__ import annotations

from .base import LITERAL, MANY, UNKNOWN, Reader, child, children, line, text

_ACCESSORS = {"attr_reader", "attr_accessor", "attr_writer"}
_MIXINS = {"include", "extend", "prepend"}
_QUIET = {"private", "public", "protected", "module_function", "attr_reader", "attr_accessor", "attr_writer", "raise", "puts", "require",
          "require_relative", "include", "extend", "prepend", "lambda", "proc", "loop", "binding", "block_given?"}


def _path(node) -> str:
    return text(node).strip(":").replace("::", ".")


class RubyReader(Reader):
    reads_bodies = True
    literals = Reader.literals | {"simple_symbol", "delimited_symbol", "array", "hash", "regex", "heredoc_beginning", "string_array"}
    walkers = {
        "class": "w_type", "module": "w_type", "singleton_class": "w_singleton", "method": "w_method", "singleton_method": "w_method",
        "call": "w_call", "assignment": "w_assign", "operator_assignment": "w_assign", "identifier": "w_word", "super": "w_super",
        "block": "w_block", "do_block": "w_block", "lambda": "w_block", "method_parameters": "w_skip", "block_parameters": "w_skip",
        "lambda_parameters": "w_skip", "undef": "w_skip", "alias": "w_skip", "exception_variable": "w_skip", "pair": "w_pair",
        "string_array": "w_skip",
    }
    values = {
        "identifier": "v_name", "constant": "v_constant", "scope_resolution": "v_path", "instance_variable": "v_field",
        "class_variable": "v_field", "self": "v_this", "call": "v_call", "parenthesized_statements": "v_inner",
        "element_reference": "v_element", "assignment": "v_assigned", "operator_assignment": "v_assigned", "body_statement": "v_last", "begin": "v_last", "binary": "v_or",
    }

    def w_skip(self, node) -> None:
        pass

    def w_type(self, node) -> None:
        path = _path(node.child_by_field_name("name")).split(".")
        above = node.child_by_field_name("superclass")
        bases = [_path(above.named_children[0])] if above is not None and above.named_children else []
        self.types += path[:-1]
        self.open_type(node, path[-1], node.type, bases, node.child_by_field_name("body"))
        del self.types[len(self.types) - len(path) + 1:]

    def w_singleton(self, node) -> None:
        body = node.child_by_field_name("body")
        if body is not None:
            self.walk_children(body)

    def w_method(self, node) -> None:
        params, variadic = [], False
        for one in (node.child_by_field_name("parameters").named_children if node.child_by_field_name("parameters") is not None else ()):
            named = one if one.type == "identifier" else one.child_by_field_name("name")
            variadic = variadic or one.type in ("splat_parameter", "hash_splat_parameter", "forward_parameter")
            if named is not None and one.type != "block_parameter":
                params.append((text(named), None, one.type != "identifier"))
        body = node.child_by_field_name("body")
        env, self.env = self.env, [{p[0]: UNKNOWN for p in params}]
        result = self.value(body) if body is not None else None
        self.env = env
        # Arguments given by name count as one hash: no upper limit is certain.
        named = any(one.type == "keyword_parameter" for one in (node.child_by_field_name("parameters").named_children
                                                                if node.child_by_field_name("parameters") is not None else ()))
        self.function(node, text(node.child_by_field_name("name")), params, None, body,
                      ["static"] if node.type == "singleton_method" else [],
                      arity=(sum(not p[2] for p in params), MANY if variadic or named else len(params)),
                      result=result if result not in (UNKNOWN, LITERAL) else None)

    def w_assign(self, node) -> None:
        left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
        self.walk(right)
        chain = self.value(right)
        if left.type == "identifier":
            self.bind(text(left), chain)
        elif left.type in ("instance_variable", "class_variable"):
            if chain not in (UNKNOWN, LITERAL):
                self.add_field(text(left), chain)
        elif left.type == "constant" and self.caller == "<module>":
            (self.add_field(text(left), chain) if self.types else self.facts.fields.append(("", text(left), chain)))
        elif left.type == "left_assignment_list":
            for one in children(left, "identifier"):
                self.bind(text(one), UNKNOWN)
        else:
            self.walk(left)

    def w_block(self, node) -> None:
        over, self.over = self.over, UNKNOWN
        given = node.child_by_field_name("parameters")
        names = [text(c) for c in children(given, "identifier")] if given is not None else []
        self.env.append({name: over if len(names) == 1 else UNKNOWN for name in names})
        for one in node.named_children:
            self.walk(one)
        self.env.pop()

    over = UNKNOWN

    def w_pair(self, node) -> None:
        for one in node.named_children:
            if one != node.child_by_field_name("key"):
                self.walk(one)

    def w_word(self, node) -> None:
        """A bare word that is no variable: a call without parentheses."""
        name = text(node)
        if self.lookup(name) is None and name not in _QUIET:
            self.call(node, (name + "()",), 0, name)

    def w_super(self, node) -> None:
        if self.caller != "<module>":
            name = self.caller.rpartition(".")[2]
            self.call(node, ("super", "." + name + "()"), -1, "super")

    def w_call(self, node) -> None:
        held, named, given = (node.child_by_field_name(f) for f in ("receiver", "method", "arguments"))
        name = text(named)
        arguments = [c for c in given.named_children if c.type != "block_argument"] if given is not None else []
        if held is None and self.caller == "<module>" and self.types and name in _MIXINS:
            for one in arguments:
                if one.type in ("constant", "scope_resolution"):
                    self.facts.bases_added.append((".".join(self.types), _path(one)))
            return
        if held is None and self.caller == "<module>" and self.types and name in _ACCESSORS:
            for one in arguments:
                if one.type == "simple_symbol":
                    self.add_field(text(one)[1:], ("this", ".@" + text(one)[1:]))
            return
        if held is None and name in ("require", "require_relative") and arguments and arguments[0].type == "string":
            path = text(arguments[0]).strip("'\"")
            self.facts.includes.append(("./" if name == "require_relative" else "") + path)
            self.imported(path)
            return
        if named is not None and named.type == "super":
            self.call(node, ("super", "." + self.caller.rpartition(".")[2] + "()"), len(arguments), "super")
        elif named is not None and name not in _QUIET:
            chain = self.value(node)
            if chain == UNKNOWN:
                chain = UNKNOWN + ("." + name + "()",)
            if name == "new" and held is not None and held.type in ("constant", "scope_resolution"):
                self.call(node, ("new " + _path(held),), len(arguments), _path(held))
            else:
                self.call(node, chain, len(arguments), (text(held) + "." if held is not None else "") + name, at=named)
        for one in given.named_children if given is not None else ():
            if one.type == "simple_symbol" and self.caller == "<module>" and self.types:
                self.refer(one, ("this", "." + text(one)[1:]))              # before_action :authenticate
            elif one.type == "block_argument" and one.named_children and one.named_children[0].type == "simple_symbol":
                pass
        if held is not None:
            self.walk(held)
        if given is not None:
            self.walk_children(given)
        block = node.child_by_field_name("block")
        if block is not None:
            over = self.value(held) if held is not None else UNKNOWN
            self.over = over if name in ("tap", "then", "yield_self") else over + ("[]",) if over != UNKNOWN else UNKNOWN
            self.walk(block)
            self.over = UNKNOWN

    def v_name(self, node, depth) -> tuple:
        known = self.lookup(text(node))
        return known if known is not None else (text(node) + "()",)

    def v_constant(self, node, depth) -> tuple:
        return (text(node),)

    def v_path(self, node, depth) -> tuple:
        words = _path(node).split(".")
        return (words[0], *("." + w for w in words[1:]))

    def v_field(self, node, depth) -> tuple:
        return ("this", "." + text(node))

    def v_call(self, node, depth) -> tuple:
        held, name = node.child_by_field_name("receiver"), text(node.child_by_field_name("method"))
        if held is None:
            return (name + "()",)
        if name == "new" and held.type in ("constant", "scope_resolution"):
            return (":" + _path(held),)
        return self.value(held, depth) + ("." + name + "()",)

    def v_element(self, node, depth) -> tuple:
        return self.value(node.child_by_field_name("object"), depth) + ("[]",)

    def v_assigned(self, node, depth) -> tuple:
        return self.value(node.child_by_field_name("right"), depth)

    def v_last(self, node, depth) -> tuple:
        last = next((c for c in reversed(node.named_children) if c.type not in self.comments), None)
        return self.value(last, depth)

    def v_or(self, node, depth) -> tuple:              # @x || Foo.new
        if text(node.child_by_field_name("operator")) not in ("||", "or"):
            return UNKNOWN
        first = self.value(node.child_by_field_name("right"), depth)
        return first if first not in (UNKNOWN, LITERAL) else self.value(node.child_by_field_name("left"), depth)
