# parse/typed/cfamily.py
"""C and C++.

Macros are the difficulty: `static UNUSED int f(…)` or `class API_EXPORT Foo` is not C until
the preprocessor ran. Where the grammar stumbles, words that can only be such macros are
blanked (same length, so lines and columns hold) and the file is read again; the reading
with less trouble is kept.
"""
from __future__ import annotations

import re

from .base import LITERAL, MANY, UNKNOWN, Reader, child, children, flat, line, text

_CPP = re.compile(rb"^\s*(?:class\s+\w|namespace\b|template\s*<|using\s+\w|public:|private:|protected:|\w*BEGIN_NAMESPACE\b|\w*NAMESPACE_BEGIN\b)|"
                  rb"\bstd::|\bconstexpr\b|\bnoexcept\b|\boperator\s*[=<>+\-*!\[(]|\bvirtual\s", re.M)
_C_COMMENT = re.compile(rb"/\*.*?\*/|//[^\n]*", re.S)


def looks_like_cpp(source: bytes) -> bool:
    """Whether a .h file is C++ (its comments and `#ifdef __cplusplus` parts aside)."""
    bare = _C_COMMENT.sub(b"", source)
    bare = re.sub(rb"^\s*#\s*ifdef\s+__cplusplus.*?^\s*#\s*(?:endif|else)", b"", bare, flags=re.S | re.M)
    return bool(_CPP.search(bare))


_CAPS = rb"(?:[A-Z][A-Z0-9_]*[A-Z0-9]|[A-Z_]+[A-Z0-9_]*_[A-Z0-9_]*)\b"
_KEEP = rb"(?<![\w#])(?<!struct )(?<!enum )(?<!union )(?<!return )(?<!case )(?<!goto )(?<!define )(?<!typedef )(?<!ifdef )(?<!ifndef )(?<!else )"
_MARKS = [
    # LEVELDB_EXPORT class X / static UNUSED int f / API void *f
    re.compile(_KEEP + rb"(" + _CAPS + rb")(?=[ \t\n]+(?:const |static |inline |extern |struct |class |union |enum |virtual |explicit |unsigned )*\w+(?:::\w+|<[^;{}()]*>)*[ \t*&\n]+\w)"),
    # class EXPORT Foo, struct PACKED Foo {
    # template <typename T, FMT_ENABLE_IF(…)>
    re.compile(rb",\s*[A-Z_]*(?:ENABLE_IF|REQUIRES)\w*\s*\((?:[^()]|\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\))*\)(?=\s*[,>])"),
    re.compile(rb"(?<=\bif )(" + _CAPS + rb")(?= ?\()"),                       # if UNLIKELY (x)
    re.compile(rb"(?<=class )(" + _CAPS + rb")(?=\s+\w)|(?<=struct )(" + _CAPS + rb")(?=\s+\w+\s*[:{])"),
    # PyObject UNUSED *self, int x UNUSED, … ) NOEXCEPT {
    re.compile(rb"(?<=[\w*)] )(?<!return )(?<!case )(?<!sizeof )(" + _CAPS + rb")(?=\s*[*,){])"),
    # printf-like and thread-safety marks: int f(…) PRINTF(1, 2);  Mutex m GUARDED_BY(x);
    re.compile(rb"(?<=[\w)] )(?<!return )(?<!else )(?<!case )(?<!goto )(?<!do )(?<!sizeof )(" + _CAPS + rb"\s*\((?:[^()]|\([^()]*\))*\))(?=\s*(?:[;{=]|[A-Z_]{3,}))"),
    # EXPORT(int) at the start of a definition, or a whole line of its own: MACRO(x)
    re.compile(rb"(?m)^((?:" + _CAPS + rb")\s*\([^()\n;]*\))(?=[ \t]*$(?!\s*\{)|[ \t]+(?:static|inline|class|struct|void|int|bool|const)\b)"),
]


# Clang's thread-safety marks parse as something else, so they always go.
# The kernel's marks go too, and `struct` in container_of(p, struct foo, node): a type is no argument in C.
_KERNEL = re.compile(rb"__(?:(?:iomem|user|rcu|percpu|kernel|force|init|exit|initdata|initconst|exitdata|must_check|always_inline|"
                     rb"maybe_unused|always_unused|packed|read_mostly|ro_after_init|cold|hot|pure|noreturn|weak|visible|private|bitwise|nocast|safe|"
                     rb"cacheline_aligned|cacheline_aligned_in_smp|deprecated|used|noclone|noinline|refdata|sched|malloc|"
                     rb"__cacheline_aligned(?:_in_smp)?)\b(?!\s*\()|"
                     rb"(?:aligned|printf|scanf|section|counted_by|acquires|releases|must_hold|alloc_size|cond_lock|guarded_by)"
                     rb"\s*\((?:[^()]|\([^()]*\))*\))|noinline\b(?!\s*\()|asmlinkage\b(?!\s*\()")
# `redisAtomic uint32_t flags;`: two types in a row, so the first is a macro.
_MARKER = re.compile(rb"(?m)^([ \t]*(?:(?:static|extern|const|volatile)[ \t]+)*)"
                     rb"(?!(?:static|extern|const|volatile|unsigned|signed|long|short|struct|union|enum|typedef|return|goto|else|case|register|inline|"
                     rb"auto|sizeof|new|delete|throw|using|typename|friend|virtual|constexpr|mutable|explicit|operator|public|private|"
                     rb"protected|class|template|thread_local|void|int|char|float|double|bool|do|default|consteval|constinit|_Atomic|co_return|"
                     rb"co_yield|co_await|export|import|module|namespace)\b)"
                     rb"(\w+)(?=[ \t]+(?:(?:const|volatile)[ \t]+)*(?:struct[ \t]+\w+|(?:unsigned|long|int|char|short)(?:[ \t]+(?:long|int|char|short))*|"
                     rb"\w+_t)[ \t*]+\w+[ \t]*(?:\[[^\]\n]*\][ \t]*)*[;=])")
_WORD_BEFORE = re.compile(rb"(?:\w|define )\Z")
_TYPE_ARGUMENT = re.compile(rb",(\s*)(struct|union|enum)(?=\s+\w+\s*[,)])")
# Who fills what their first argument points at; who gives back the struct an address is inside.
_FILLS = frozenset("memset memcpy memmove bzero memzero_explicit strcpy strncpy strlcpy strscpy strcat strncat snprintf sprintf scnprintf "
                   "vsnprintf WRITE_ONCE atomic_set atomic_long_set atomic_inc atomic_dec atomic64_set refcount_set kref_init smp_store_release "
                   "store_release xchg cmpxchg cmpxchg_relaxed atomic_xchg atomic_cmpxchg init_completion reinit_completion complete "
                   "INIT_LIST_HEAD INIT_WORK INIT_DELAYED_WORK mutex_init spin_lock_init init_waitqueue_head rcu_assign_pointer "
                   "atomic_store atomic_store_explicit copy_from_user".split())
_FILLS_SECOND = frozenset("assign_bit __assign_bit set_bit clear_bit __set_bit __clear_bit change_bit test_and_set_bit test_and_clear_bit atomic_or atomic_andnot atomic_add "
                          "atomic_sub atomic_and list_add list_add_tail".split())
# Those whose result is the old or new value, and those that only look.
_ALSO_READS = re.compile(r"^(?:__)?(?:test_and_\w+|a?try_cmpxchg\w*|cmpxchg\w*|a?xchg\w*|atomic\w*_(?:x?chg|cmpxchg|return|fetch\w*|and_test)\w*|"
                         r"atomic\w*fetch\w*|refcount_dec_and\w*|kref_put\w*)$")
_LOOKS = re.compile(r"^(?:atomic\w*_read(?:_acquire)?|refcount_read|kref_read|smp_load_acquire|list_empty(?:_careful)?|completion_done|"
                    r"mutex_is_locked|spin_is_locked|memcmp|strcmp|strncmp|strlen|strnlen|copy_to_user)$")
_LOOKS_SECOND = re.compile(r"^(?:test_bit(?:_acquire)?|memcpy|memmove|strcpy|strscpy|strlcpy|strncpy|memcmp|strcmp|strncmp|copy_to_user|"
                           r"find_(?:first|next)_\w*bit)$")
_WHOLE = frozenset("memset memcpy memmove bzero memzero_explicit copy_from_user".split())
_HOLDER = re.compile(r"^(?:container_of\w*|\w*list_(?:first_|last_)?entry(?:_or_null)?|\w*rb_entry\w*|from_timer|timer_container_of|rb_to_\w+)$")
_ANALYSIS = re.compile(rb"\b\w*(?:GUARDED_BY|LOCKS?_REQUIRED|LOCKS_EXCLUDED|LOCK_FUNCTION|LOCK_RETURNED|ACQUIRED_BEFORE|ACQUIRED_AFTER|"
                       rb"TS_REQUIRES|TS_ACQUIRE|TS_RELEASE|TS_EXCLUDES|ABSL_REQUIRES)\s*\((?:[^()]|\([^()]*\))*\)")


_EXPORTED = re.compile(rb"(?<=class )(?:" + _CAPS + rb")(?:\([^()\n]*\))?(?=\s+\w+(?:\s+final)?\s*(?:[{]|:[^:]))|"
                       rb"(?<=struct )(?:" + _CAPS + rb")(?:\([^()\n]*\))?(?=\s+\w+(?:\s+final)?\s*(?:[{]|:[^:]))")
# FMT_BEGIN_NAMESPACE on a line of its own: read as `namespace FMT_BEGIN_NAMESPACE {`.
_OPENING = rb"\w*(?:BEGIN_\w*NAMESPACE|NAMESPACE\w*_BEGIN|OPEN_NAMESPACE|NAMESPACE_OPEN)\w*"
_SPACE_OPENS = re.compile(rb"(?m)^[ \t]*(" + _OPENING + rb")[ \t]*;?[ \t]*(?=$|//)")
_SPACE_CLOSES = re.compile(rb"(?m)^[ \t]*\w*(?:END_\w*NAMESPACE|NAMESPACE\w*_END|CLOSE_NAMESPACE|NAMESPACE_CLOSE)\w*[ \t]*;?[ \t]*(?=$|//)")
_SPACE_MACRO = re.compile(rb"(?m)^[ \t]*#[ \t]*define[ \t]+(" + _OPENING + rb")((?:[^\n\\]|\\.|\\\n)*)", re.S)


def _blank(match) -> bytes:
    return re.sub(rb"[^\n]", b" ", match.group(0))


def _trouble(root) -> int:
    """How many bytes the grammar could not read."""
    if not root.has_error:
        return 0
    total, stack = 0, [root]
    while stack:
        node = stack.pop()
        if node.is_error:
            total += node.end_byte - node.start_byte + 1
        elif node.is_missing:
            total += 1
        elif node.has_error:
            stack.extend(node.children)
    return total


def _without_marks(source: bytes, marks) -> bytes:
    values = set(re.findall(rb"\b([A-Z][A-Z0-9_]+)[ \t]*(?:=(?!=)|\[|\.\w|->)", source))       # JV_NULL = …: no mark
    blank = lambda m: m.group(0) if m.group(0).strip() in values else _blank(m)
    out = []
    for one in re.split(rb"(^[ \t]*#(?:[^\n\\]|\\.|\\\n)*)", source, flags=re.M | re.S):
        if not one.lstrip().startswith(b"#"):
            for pattern in marks:
                one = pattern.sub(blank, one)
        out.append(one)
    return b"".join(out)


def _one_branch(source: bytes) -> bytes:
    """`#if` lines blanked, and what stands after an `#else`: for code they cut mid-expression."""
    out, other = [], []
    for one in source.splitlines(keepends=True):
        word = one.lstrip()[1:].split(b"(")[0].split() if one.lstrip().startswith(b"#") else []
        if word and word[0] in (b"if", b"ifdef", b"ifndef"):
            other.append(False)
        elif word and word[0] in (b"else", b"elif") and other:
            other[-1] = True
        elif word and word[0] == b"endif" and other:
            other.pop()
        elif not any(other):
            out.append(one)
            continue
        out.append(re.sub(rb"[^\n]", b" ", one))
    return b"".join(out)


_FUNCTION_VARIABLE = re.compile(r"\w+ ?\( ?\* ?(\w+) ?\) ?\(")


def _declared(node):
    """(the node naming what a declarator declares, its function declarator or None)."""
    function = None
    while node is not None:
        if node.type == "function_declarator":
            inner = node.child_by_field_name("declarator")
            if inner is not None and inner.type == "parenthesized_declarator" and _points(inner):
                return _declared(inner)[0], None       # int (*callback)(int): a variable
            function = node
            node = inner
            continue
        inner = node.child_by_field_name("declarator")
        if inner is None and node.type in ("reference_declarator", "parenthesized_declarator", "structured_binding_declarator",
                                           "attributed_declarator", "pointer_declarator", "array_declarator"):
            inner = next((c for c in node.named_children if c.type not in ("type_qualifier", "ms_pointer_modifier")), None)
        if inner is None:
            return node, function
        node = inner
    return None, function


def _points(node) -> bool:
    return any(c.type in ("pointer_declarator", "reference_declarator", "ms_call_modifier") for c in node.named_children)


_MACRO_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_WORDS = frozenset("if while for switch return sizeof do else case defined alignof typeof __typeof__ __attribute__ "
                   "static_cast reinterpret_cast const_cast dynamic_cast decltype and or not".split())
_TEST_MACRO = re.compile(r"^(?:TYPED_)?TEST(?:_F|_P|_CASE)?$|^(?:BOOST_(?:AUTO|FIXTURE)_)?TEST_CASE$|^BENCHMARK$")


class CReader(Reader):
    reads_bodies = True                                # functions are stored in fields inside bodies
    blocks = frozenset({"compound_statement", "for_statement", "for_range_loop", "if_statement", "while_statement"})
    walkers = {
        "preproc_include": "w_include", "preproc_function_def": "w_macro", "preproc_def": "w_rename", "field_expression": "w_access", "identifier": "w_name", "compound_statement": "w_block",
        "function_definition": "w_function", "declaration": "w_declaration", "field_declaration": "w_field",
        "struct_specifier": "w_type", "class_specifier": "w_type", "union_specifier": "w_type", "enum_specifier": "w_type",
        "type_definition": "w_typedef", "alias_declaration": "w_alias", "namespace_definition": "w_namespace",
        "using_declaration": "w_using", "call_expression": "w_call", "new_expression": "w_new",
        "compound_literal_expression": "w_new", "lambda_expression": "w_lambda", "for_range_loop": "w_each",
        "initializer_list": "w_values", "initializer_pair": "w_values", "assignment_expression": "w_values",
        "return_statement": "w_values", "field_initializer": "w_init", "friend_declaration": "w_skip",
        "attribute_declaration": "w_skip", "static_assert_declaration": "w_skip",
    }
    values = {
        "identifier": "v_name", "this": "v_this", "parenthesized_expression": "v_inner", "pointer_expression": "v_inner",
        "field_expression": "v_field", "call_expression": "v_call", "subscript_expression": "v_element",
        "new_expression": "v_new", "compound_literal_expression": "v_new", "cast_expression": "v_cast",
        "qualified_identifier": "v_path", "template_function": "v_template", "conditional_expression": "v_either",
        "field_identifier": "v_name", "co_await_expression": "v_held", "type_identifier": "v_name",
    }

    def tree(self):
        if self.out.language == "cpp" and b"define" not in self.source.split(b"GUARDED_BY(")[0][-60:]:
            self.source = _ANALYSIS.sub(_blank, self.source)
        # (Told by what stands before in a function: a look-behind makes the search three times as slow.)
        told = self.source
        self.source = _KERNEL.sub(lambda m: m.group(0) if _WORD_BEFORE.search(told, max(m.start() - 8, 0), m.start()) else _blank(m), told)
        self.source = _MARKER.sub(lambda m: m.group(1) + b" " * len(m.group(2)), self.source)
        self.source = _TYPE_ARGUMENT.sub(lambda m: b"," + m.group(1) + b" " * len(m.group(2)), self.source)
        if self.source:
            # `class API Foo {` passes for a function called Foo: no trouble is seen, so it always goes.
            self.source = _EXPORTED.sub(_blank, self.source)
        if self.out.language == "cpp" and b"import" in self.source:
            self.source = re.sub(rb"(?m)^[ \t]*(?:export[ \t]+)?import[ \t]+[\w.:<>\"/]+[ \t]*;", _blank, self.source)
        if b"NAMESPACE" in self.source:
            for name, value in _SPACE_MACRO.findall(self.source):       # what it opens, for every file that uses it
                words = [w for path in re.findall(rb"namespace\s+((?:\w+(?:::(?:inline )?)?)+)", value)
                         for w in path.replace(b"inline ", b"").split(b"::")]
                self.facts.typedefs[name.decode()] = "namespace " + ".".join(w.decode() for w in words)
            for name, value in re.findall(rb"(?m)^[ \t]*#[ \t]*define[ \t]+(\w*NAMESPACE\w*)[ \t]+(\w+)[ \t]*$", self.source):
                self.facts.typedefs.setdefault(name.decode(), "namespace " + value.decode())
            if len(_SPACE_OPENS.findall(self.source)) == len(_SPACE_CLOSES.findall(self.source)):
                self.source = _SPACE_CLOSES.sub(rb"}", _SPACE_OPENS.sub(rb"namespace \1 {", self.source))
        tree = self.parser.parse(self.source)
        trouble = _trouble(tree.root_node)
        for clean in (lambda t: _without_marks(t, _MARKS[:5]), lambda t: _without_marks(t, _MARKS),
                      lambda t: _one_branch(_without_marks(t, _MARKS))) if trouble else ():
            cleaned = clean(self.source)
            if cleaned == self.source:
                continue
            again = self.parser.parse(cleaned)
            less = _trouble(again.root_node)
            if less < trouble:
                tree, trouble = again, less
            if not trouble:
                break
        return tree

    # -- declarations --------------------------------------------------------------------

    def w_skip(self, node) -> None:
        pass

    def w_include(self, node) -> None:
        path = node.child_by_field_name("path")
        if path is not None and path.type in ("string_literal", "system_lib_string"):
            self.facts.includes.append(text(path).strip('"<>'))
            self.imported(text(path).strip('"<>'))

    def w_rename(self, node) -> None:
        name, value = node.child_by_field_name("name"), text(node.child_by_field_name("value")).strip()
        if name is not None and re.fullmatch(r"[A-Za-z_]\w*", value) and value != text(name):
            self.facts.renames[text(name)] = value

    def w_block(self, node) -> None:
        """`SYSCALL_DEFINE2(foo, …) { … }`: a function its macro makes, named by the first argument."""
        before = node.prev_named_sibling
        if self.caller == "<module>" and not self.types and before is not None and before.type == "expression_statement" \
                and before.named_children and before.named_children[0].type == "call_expression" and before.end_point[0] >= node.start_point[0] - 1:
            made = before.named_children[0]
            given = made.child_by_field_name("arguments")
            if text(made.child_by_field_name("function")).isupper() and given is not None and given.named_children \
                    and given.named_children[0].type == "identifier":
                self.function(before, text(given.named_children[0]), [], body=node, decorators=[text(made.child_by_field_name("function"))],
                              arity=(0, MANY))
                self.out.functions[-1].end_line = node.end_point[0] + 1
                return
        self.walk_children(node)

    # -- fields and global variables -----------------------------------------------------

    def w_access(self, node) -> None:
        if self.bodies and (self.caller != "<module>" or not self.types) and (how := self.used(node)):
            chain = self.value(node)
            if chain == UNKNOWN:
                chain = UNKNOWN + ("." + (self.path_of(node.child_by_field_name("field")) or [""])[-1],)
            self.facts.accesses += [(self.caller, chain, line(node.child_by_field_name("field")), one) for one in how.split("+")]
        self.walk(node.child_by_field_name("argument"))

    def w_name(self, node) -> None:
        """A name that is no local: perhaps a global variable, or in C++ a field."""
        if self.caller != "<module>" and self.bodies and self.lookup(text(node)) is None and (how := self.used(node)):
            self.facts.accesses += [(self.caller, (text(node),), line(node), one) for one in how.split("+")]

    @staticmethod
    def used(node) -> str:
        """What is done to a variable where it stands: r(ead), w(ritten), m(odified), c(alled), a(ddress taken);
        "m+r" when it is changed and its value used: `if (dev->users++)`."""
        address = False
        used_too = lambda one: "" if one.parent is None or one.parent.type in ("expression_statement", "comma_expression", "for_statement") else "+r"
        while (above := node.parent) is not None:
            kind = above.type
            first = lambda name: (one := above.child_by_field_name(name)) is not None and one.id == node.id
            if kind == "parenthesized_expression" or (kind == "subscript_expression" and first("argument")) or (
                    kind == "cast_expression" and address):
                pass
            elif kind == "field_expression":
                if text(above.child_by_field_name("operator")) != ".":
                    return "r"
            elif kind == "pointer_expression":
                if text(above.child_by_field_name("operator")) != "&":
                    return "c" if above.parent is not None and above.parent.type == "parenthesized_expression" and \
                        above.parent.parent is not None and above.parent.parent.type == "call_expression" and \
                        above.parent.parent.child_by_field_name("function").id == above.parent.id else "r"
                address = True
            elif kind == "assignment_expression" and first("left") and not address:
                return "w" if text(above.child_by_field_name("operator")) == "=" else "m" + used_too(above)
            elif kind == "update_expression":
                return "m" + used_too(above)
            elif kind == "call_expression" and first("function"):
                return "c"
            elif kind == "argument_list" and above.parent is not None and above.parent.type == "call_expression":
                called = text(above.parent.child_by_field_name("function"))
                place = next((i for i, one in enumerate(above.named_children) if one.id == node.id), -1)
                if (place == 0 and called in _FILLS) or (place == 1 and called in _FILLS_SECOND) or (
                        address and place in (0, 1) and _ALSO_READS.match(called)):
                    return "m+r" if _ALSO_READS.match(called) else "w"
                if address and ((place == 0 and _LOOKS.match(called)) or (place == 1 and _LOOKS_SECOND.match(called))):
                    return "r"
                return ("a" if address else "r") + (f" {called} {place}" if called.isidentifier() else "")
            elif kind == "sizeof_expression":
                return ""
            else:
                return "a" if address else "r"
            node = above
        return "r"

    def filled(self, values, chain: tuple, depth: int = 0) -> None:
        """`{ .open = my_open, .n = 1 }`, `{ a, b }`: what goes in which field of *chain*'s type."""
        if chain == UNKNOWN or depth > 6:
            return
        several = chain[-1].endswith("[]") and chain[-1] != "[]"
        place = 0
        for one in values.named_children:
            if one.type in self.comments:
                continue
            held, inner = one, chain + ("[]",) if several else chain + (f"#{place}",)
            if one.type == "initializer_pair":
                marks, held = one.children_by_field_name("designator"), one.child_by_field_name("value")
                names = [text(m)[1:] for m in marks if m.type == "field_designator"]
                if names:
                    inner = (chain + ("[]",) if several else chain) + tuple("." + n for n in names)
                elif not several and depth == 0:
                    inner = chain + ("[]",)
            place += 1
            if held is None:
                continue
            if held.type == "initializer_list":
                self.filled(held, inner, depth + 1)
            if inner[-1] != "[]":
                self.facts.accesses.append((self.caller, inner, line(one), "w"))
            self.store(inner if inner[-1] != "[]" else chain, held)

    def store(self, chain: tuple, value) -> None:
        """A function put in a field or a variable: calls through that run it."""
        while value is not None and value.type in ("parenthesized_expression", "pointer_expression", "cast_expression"):
            value = value.child_by_field_name("value") or (value.named_children[-1] if value.named_children else None)
        if value is not None and value.type == "conditional_expression":
            self.store(chain, value.child_by_field_name("consequence"))
            self.store(chain, value.child_by_field_name("alternative"))
        if value is not None and value.type in ("identifier", "qualified_identifier") and self.lookup(text(value)) is None and chain != UNKNOWN:
            self.facts.stored.append((self.caller, chain, text(value).replace("::", "."), line(value)))

    def w_macro(self, node) -> None:
        if self.caller != "<module>" or self.types:
            return
        name = text(node.child_by_field_name("name"))
        given = [(text(c), None, False) for c in children(node.child_by_field_name("parameters"), "identifier")]
        most = MANY if "..." in text(node.child_by_field_name("parameters")) else len(given)
        self.function(node, name, given, decorators=["macro"], arity=(0, most))
        if node.end_point[1] == 0:                      # the grammar takes the line end too
            self.out.functions[-1].end_line = max(line(node), node.end_point[0])
        body, own = text(node.child_by_field_name("value")), {g[0] for g in given}
        for i, (one, _, _) in enumerate(given):         # #define atomicSet(var, value) atomic_store(&var, value)
            of = r"&?\s*\(?\s*" + re.escape(one) + r"\s*\)?"
            if re.search(rf"(?<![\w.>]){of}\s*(?:=(?!=)|[-+|&^*/]=|<<=|>>=|\+\+|--)|(?:\+\+|--)\s*{of}", body) or any(
                    m[1] in _FILLS or m[1].startswith(("atomic_store", "atomic_fetch", "atomic_exchange", "__atomic_store", "__atomic_add",
                                                       "__atomic_sub", "__atomic_fetch", "__atomic_exchange", "__sync_"))
                    for m in re.finditer(rf"(\w+)\s*\(\s*{of}\s*[,)]", body)):
                self.facts.fills.append((name, i))
        if self.bodies:
            self.caller = name
            for called in dict.fromkeys(_MACRO_CALL.findall(body)):
                if called not in _WORDS and called not in own and called != name:
                    self.call(node, (called + "()",), -1, called)
            self.caller = "<module>"

    def parameters(self, declarator) -> tuple[list[tuple], tuple[int, int]]:
        params, fewest, most = [], 0, 0
        for one in declarator.child_by_field_name("parameters").children if declarator is not None \
                and declarator.child_by_field_name("parameters") is not None else ():
            if one.type in ("variadic_parameter", "...", "variadic_parameter_declaration"):
                most = MANY
            if one.type not in ("parameter_declaration", "optional_parameter_declaration", "variadic_parameter_declaration"):
                continue
            kind = one.child_by_field_name("type")
            name, _ = _declared(one.child_by_field_name("declarator"))
            if name is None and text(kind) == "void":
                continue
            default = one.type == "optional_parameter_declaration"
            params.append((text(name) if name is not None and name.type in ("identifier", "type_identifier") else f"arg{len(params) + 1}",
                           kind, default))
            fewest += not default and one.type == "parameter_declaration"
            most += 1
        return params, (fewest, most)

    @staticmethod
    def path_of(node) -> list[str]:
        """`a::B<T>::~B` → ["a", "B", "~B"]"""
        out = []
        while node is not None and node.type == "qualified_identifier":
            scope = node.child_by_field_name("scope")
            if scope is not None:
                out.append(text(scope.child_by_field_name("name") or scope) if scope.type == "template_type" else text(scope))
            node = node.child_by_field_name("name")
        if node is not None:
            if node.type in ("template_function", "template_type", "template_method"):
                node = node.child_by_field_name("name")
            out.append(" ".join(text(node).split()))
        return [one for one in out if one]

    def result_type(self, node, function) -> str:
        trailing = child(function, "trailing_return_type")
        if trailing is not None:
            return flat(trailing).removeprefix("->").strip()
        kind = node.child_by_field_name("type")
        said = self.type_text(kind)
        return "" if said in ("auto", "decltype(auto)") else said

    @staticmethod
    def type_text(kind) -> str:
        if kind is None:
            return ""
        if kind.type in ("struct_specifier", "class_specifier", "union_specifier", "enum_specifier"):
            return flat(kind.child_by_field_name("name"))
        return flat(kind)

    def typed(self, node, declarator=None) -> tuple:
        said = self.type_text(node)
        while said and declarator is not None:                      # Foo *x[3]: several
            if declarator.type == "array_declarator" and "char" not in said:
                said += "[]"
                break
            declarator = declarator.child_by_field_name("declarator")
        return (":" + said,) if said and not said.startswith(("auto", "decltype")) else UNKNOWN

    def w_function(self, node) -> None:
        named, function = _declared(node.child_by_field_name("declarator"))
        body = node.child_by_field_name("body")
        if named is None or function is None:
            self.walk_children(node)
            return
        path = self.path_of(named)
        name = path[-1].replace(" ", "") if path else ""
        params, arity = self.parameters(function)
        whole = node.parent if node.parent is not None and node.parent.type == "template_declaration" else node
        if not name or name in _WORDS:
            return
        if node.child_by_field_name("type") is None and _TEST_MACRO.match(name):       # gtest, Catch2, Boost
            said = [text(c.child_by_field_name("type") or c).strip('"') for c in function.child_by_field_name("parameters").named_children]
            title = re.sub(r"\W+", "_", "_".join(said[:2])).strip("_") or name
            self.function(node, title, [], body=body, decorators=[name], whole=whole)
            return
        if node.child_by_field_name("type") is None and self.out.language == "c" and name.isupper() and params and body is not None:
            first = text(function.child_by_field_name("parameters").named_children[0])
            if re.fullmatch(r"\w+", first):                              # DEFINE_THING(foo) { … }
                self.function(node, first, [], body=body, decorators=[name], arity=(0, MANY))
                return
        marks = [text(c) for c in node.named_children if c.type == "storage_class_specifier" and text(c) == "static"]
        marks += ["virtual"] if child(node, "virtual") is not None or any(c.type == "virtual" for c in node.children) else []
        owner = ".".join([*self.types, *path[:-1]]) if len(path) > 1 else None
        starts = child(node, "field_initializer_list")
        self.starts = starts
        self.function(node, name, params, self.result_type(node, function), body, marks, owner, arity, whole=whole)
        if body is None and self.types and (deleted := child(node, "default_method_clause", "delete_method_clause")) is not None:
            self.out.functions[-1].decorators.append(deleted.type.split("_")[0])

    starts = None

    def in_body(self, node, body) -> None:
        starts, self.starts = self.starts, None
        if starts is not None:                         # Foo() : base(1), field(x) {}
            self.walk_children(starts)
        self.walk(body)

    def w_init(self, node) -> None:
        name = node.named_children[0] if node.named_children else None
        given = child(node, "argument_list", "initializer_list")
        if name is not None:
            called = ".".join(self.path_of(name))
            self.call(node, ("=" + called + "()",), len(given.named_children) if given is not None else 0, called)
        if given is not None:
            self.hand_on(given.named_children)
            self.walk_children(given)

    def w_declaration(self, node) -> None:
        kind = node.child_by_field_name("type")
        if kind is not None:
            self.unnamed(kind, node)
        kept = next((text(c) for c in children(node, "storage_class_specifier") if text(c) in ("static", "extern")), "")
        for one in node.children_by_field_name("declarator"):
            value = one.child_by_field_name("value") if one.type == "init_declarator" else None
            named, function = _declared(one)
            if named is None:
                continue
            if function is not None and self.caller != "<module>" and function.child_by_field_name("declarator") is named:
                # Foo x(make()); reads as declaring a function
                given = child(function, "parameter_list")
                inner = [text(p.child_by_field_name("type")) for p in children(given, "parameter_declaration")
                         if (d := p.child_by_field_name("declarator")) is not None and d.type == "abstract_function_declarator"]
                for one_ in inner:
                    self.call(function, (one_ + "()",), 0, one_)
                if inner and kind is not None:
                    self.call(one, ("new " + self.type_text(kind),), len(given.named_children), self.type_text(kind))
            if function is not None and (value is None or value.type != "argument_list") and self.caller == "<module>":
                if self.types:
                    self.declared(node, named, function)
                else:
                    self.facts.declares.append(self.path_of(named)[-1] if self.path_of(named) else "")
                continue
            name = text(named)
            chain = self.typed(kind, one.child_by_field_name("declarator") if value is not None else one)
            if chain == UNKNOWN and kind is not None and kind.child_by_field_name("body") is not None:
                chain = self.of_unnamed(node, one)
            if chain == UNKNOWN and value is not None:
                chain = self.value(value)
            if value is not None and value.type in ("argument_list", "initializer_list") and kind is not None \
                    and chain != UNKNOWN and self.caller != "<module>" and one.child_by_field_name("declarator").type == "identifier":
                self.call(one, ("new " + chain[0][1:],), len(value.named_children), chain[0][1:])     # Foo z(1);
            if self.caller == "<module>":
                if named.type == "identifier":
                    self.facts.fields.append(("", name, chain))
                    if not self.types:
                        self.facts.globals_[name] = kept if self.facts.globals_.get(name, "extern") == "extern" else self.facts.globals_[name]
                        if kept != "extern" or name not in self.facts.field_lines:
                            self.facts.field_lines[("", name)] = line(named)
            else:
                for each in ([named] if named.type == "identifier" else children(named, "identifier")):
                    self.bind(text(each), chain if named.type == "identifier" else UNKNOWN)
                self.use(kind if chain[0].startswith(":") else None)
            if value is not None:
                if value.type == "initializer_list":
                    held = chain
                    if held == UNKNOWN or (held[0].endswith("[]") and all(c.type != "initializer_list" for c in value.named_children)):
                        held = (name, "") if self.caller == "<module>" else UNKNOWN
                    if held[-1] == "":                                 # a table of functions
                        for item in value.named_children:
                            self.store((name,), item.child_by_field_name("value") if item.type == "initializer_pair" else item)
                    else:
                        self.filled(value, held)
                elif self.caller == "<module>":
                    self.store((name,), value)
                self.hand_on([value])
                self.walk(value)

    def declared(self, node, named, function) -> None:
        """A method declared in its class. Kept only if its body is nowhere (languages/typed.py)."""
        name = "".join(text(named).split())
        params, arity = self.parameters(function)
        marks = ["declared"] + (["virtual"] if any(c.type == "virtual" for c in node.children) else [])
        marks += [text(c) for c in children(node, "storage_class_specifier") if text(c) == "static"]
        whole = node.parent if node.parent.type == "template_declaration" else node
        self.function(node, name, params, self.result_type(node, function), None, marks, arity=arity, whole=whole)

    def w_field(self, node) -> None:
        kind = node.child_by_field_name("type")
        if kind is not None:
            self.unnamed(kind, node)
        for one in node.children_by_field_name("declarator"):
            named, function = _declared(one)
            if named is None:
                continue
            if function is not None:
                self.declared(node, named, function)
            else:
                pointer = one.type == "function_declarator"      # int (*read)(…): calls through it are not a type's
                held = UNKNOWN if pointer else self.typed(kind, one)
                if held == UNKNOWN and not pointer and kind is not None and kind.child_by_field_name("body") is not None:
                    held = self.of_unnamed(node, one)
                self.add_field(text(named), held, None if pointer else self.named_type(kind))
                if self.types:
                    self.facts.field_lines.setdefault((".".join(self.types), text(named)), line(named))
        for value in node.children_by_field_name("default_value"):
            self.walk(value)

    @staticmethod
    def named_type(kind):
        if kind is None or kind.type in ("primitive_type", "sized_type_specifier"):
            return None
        return kind.child_by_field_name("name") if kind.type.endswith("_specifier") else kind

    def w_type(self, node, name: str = "", whole=None) -> None:
        body, named = node.child_by_field_name("body"), node.child_by_field_name("name")
        if body is None:
            return
        path = self.path_of(named) if named is not None else [name] if name else []
        if not path or (self.caller != "<module>" and not name and node.type == "enum_specifier"):
            if self.types and not path:                # an unnamed struct in a struct: its fields are the outer's
                self.walk_children(body)
            return
        clause = child(node, "base_class_clause")
        bases = [".".join(self.path_of(one)) or flat(one) for one in (clause.named_children if clause is not None else ())
                 if one.type in ("type_identifier", "qualified_identifier", "template_type")]
        whole = whole or (node.parent if node.parent is not None and node.parent.type == "template_declaration" else node)
        if node.type == "enum_specifier":
            self.open_type(node, path[-1], "enum", whole=whole)
        else:
            self.types += path[:-1]
            self.open_type(node, path[-1], node.type.split("_")[0], bases, body, whole=whole)
            del self.types[len(self.types) - len(path) + 1:]

    def unnamed(self, kind, node) -> None:
        """`struct { … } caps;`: a type of its own, called what its first variable is called."""
        first = next(iter(node.children_by_field_name("declarator")), None)
        if kind.child_by_field_name("body") is None or kind.child_by_field_name("name") is not None or first is None or self.caller != "<module>" \
                or kind.type == "enum_specifier" or (named := _declared(first)[0]) is None:
            self.walk(kind)
            return
        body, name = kind.child_by_field_name("body"), text(named)
        self.open_type(kind, name, kind.type.split("_")[0], (), body, ["unnamed"])

    def of_unnamed(self, node, one) -> tuple:
        named = _declared(next(iter(node.children_by_field_name("declarator"))))[0]
        several = one.type == "array_declarator" or (one.child_by_field_name("declarator") is not None and
                                                     one.child_by_field_name("declarator").type == "array_declarator")
        return (":" + text(named) + ("[]" if several else ""),)

    def w_typedef(self, node) -> None:
        kind = node.child_by_field_name("type")
        for one in node.children_by_field_name("declarator"):
            named, _ = _declared(one)
            if named is None or named.type != "type_identifier":
                continue
            if kind.child_by_field_name("body") is not None and kind.child_by_field_name("name") is None:
                self.w_type(kind, text(named), node)       # typedef struct {…} Name;
                kind = kind.child_by_field_name("name")
                if kind is None:
                    return
            elif self.type_text(kind) != text(named):
                self.known_as(text(named), self.type_text(kind))
        if kind is not None:
            self.walk(kind)

    def w_alias(self, node) -> None:
        self.known_as(text(node.child_by_field_name("name")), flat(node.child_by_field_name("type")))

    def known_as(self, name: str, said: str) -> None:
        """`using name = said`; one name for two types (`#if … #else`) says neither."""
        self.facts.typedefs[name] = said if self.facts.typedefs.get(name, said) == said else "?"

    def w_namespace(self, node) -> None:
        named = node.child_by_field_name("name")
        parts = [p for p in text(named).split("::") if p] if named is not None else []
        self.space += parts
        self.walk_children(node.child_by_field_name("body"))
        if parts:
            del self.space[-len(parts):]

    def w_using(self, node) -> None:
        said = [c for c in node.named_children if c.type in ("identifier", "qualified_identifier", "namespace_identifier")]
        if said:
            path = ".".join(self.path_of(said[-1]))
            if any(c.type == "namespace" for c in node.children):
                self.facts.usings.append(path)
            else:
                self.facts.aliases[path.rpartition(".")[2]] = path

    # -- calls ---------------------------------------------------------------------------

    def w_call(self, node) -> None:
        function, given = node.child_by_field_name("function"), node.child_by_field_name("arguments")
        chain = self.value(node)
        while function is not None and function.type in ("parenthesized_expression", "pointer_expression", "subscript_expression"):
            function = (function.child_by_field_name("argument") if function.type != "parenthesized_expression" else
                        next(iter(function.named_children), None))              # (*fn)(x), table[i](x)
        if function is not None and function.id != node.child_by_field_name("function").id:
            chain = self.called(self.value(function))
        named = function
        if function is not None and function.type == "field_expression":
            named = function.child_by_field_name("field")
        shown = text(function) if function is not None else ""
        if function is not None and function.type not in ("primitive_type", "lambda_expression", "parenthesized_expression"):
            shown = re.sub(r"<[^<>]*>", "", shown) if "<" in shown else shown
            made = self.made_by(function)
            if made:                                   # make_unique<Foo>(…) runs Foo's constructor
                self.call(node, ("new " + made,), len(given.named_children) if given is not None else -1, made)
            else:
                if chain == UNKNOWN and named is not None and named.type in ("field_identifier", "template_method"):
                    chain = UNKNOWN + ("." + self.path_of(named)[-1] + "()",)
                self.call(node, chain, len(given.named_children) if given is not None else -1, shown, at=named or node)
            if shown in _WHOLE and given is not None and given.named_children and self.caller != "<module>" \
                    and (whole := self.value(given.named_children[0])) != UNKNOWN:
                self.facts.accesses.append((self.caller, whole + (".*",), line(node), "w"))
        if given is not None:
            self.hand_on([c.named_children[-1] if c.type == "pointer_expression" and c.named_children else c
                          for c in given.named_children])
        self.walk_children(node)

    @staticmethod
    def made_by(function) -> str:
        """The type `std::make_shared<T>(…)` makes."""
        while function is not None and function.type == "qualified_identifier":
            function = function.child_by_field_name("name")
        if function is None or function.type != "template_function":
            return ""
        if not text(function.child_by_field_name("name")).lower().startswith(("make_unique", "make_shared", "makeunique", "makeshared",
                                                                              "make_scoped", "makeref", "make_intrusive")):
            return ""
        given = function.child_by_field_name("arguments")
        return flat(given.named_children[0]) if given is not None and given.named_children else ""

    def w_new(self, node) -> None:
        kind = node.child_by_field_name("type")
        given = node.child_by_field_name("arguments") or node.child_by_field_name("value")
        if kind is not None and kind.type != "primitive_type":
            self.call(node, ("new " + self.type_text(kind),), len(given.named_children) if given is not None else 0, self.type_text(kind))
        if given is not None and given.type == "initializer_list":
            self.filled(given, self.v_new(node, 0))
        self.walk_children(node)

    def w_lambda(self, node) -> None:
        function = node.child_by_field_name("declarator")
        params, _ = self.parameters(function) if function is not None else ([], None)
        self.env.append({name: self.typed(kind) for name, kind, _ in params})
        self.walk(node.child_by_field_name("body"))
        self.env.pop()

    def w_each(self, node) -> None:
        self.env.append({})
        kind, over = node.child_by_field_name("type"), node.child_by_field_name("right")
        named, _ = _declared(node.child_by_field_name("declarator"))
        chain = self.typed(kind)
        if over is not None:
            self.walk(over)
            if chain == UNKNOWN:
                chain = self.value(over) + ("[]",)
        if named is not None and named.type == "identifier":
            self.bind(text(named), chain)
        if node.child_by_field_name("body") is not None:
            self.walk(node.child_by_field_name("body"))
        self.env.pop()

    def w_values(self, node) -> None:
        if node.type == "assignment_expression":
            left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
            if self.caller == "<module>" and not self.types and (made := _FUNCTION_VARIABLE.match(flat(left))):
                self.facts.fields.append(("", made[1], UNKNOWN))       # monotime (*getMonotonicUs)(void) = NULL;
                self.facts.globals_[made[1]], self.facts.field_lines[("", made[1])] = "", line(node)
                self.store((made[1],), right)
                return
            if self.caller != "<module>" and left is not None and right is not None:
                # *dev = *other, *dev = (struct dev){ … }; but *out = dev stores a pointer
                if left.type == "pointer_expression" and right.type in ("pointer_expression", "compound_literal_expression", "initializer_list") \
                        and not text(right).startswith("&") and (whole := self.value(left)) != UNKNOWN:      # *dev = …
                    self.facts.accesses.append((self.caller, whole + (".*",), line(left), "w"))
                elif left.type in ("field_expression", "subscript_expression") or (left.type == "identifier" and self.lookup(text(left)) is None):
                    chain = self.value(left)
                    self.store(chain[:-1] if chain[-1] == "[]" else chain, right)
            self.hand_on([c for c in (node.child_by_field_name("right"),) if c is not None])
        else:
            self.hand_on([c.named_children[-1] if c.type == "pointer_expression" and c.named_children else c
                          for c in node.named_children])
        self.walk_children(node)

    # -- values --------------------------------------------------------------------------

    def v_field(self, node, depth) -> tuple:
        named = node.child_by_field_name("field")
        return self.value(node.child_by_field_name("argument"), depth) + ("." + (self.path_of(named) or [""])[-1],)

    def v_call(self, node, depth) -> tuple:
        function = node.child_by_field_name("function")
        made = self.made_by(function)
        if made:
            return (":" + made,)
        if function is not None and function.type == "identifier" and _HOLDER.match(text(function)):
            given = node.child_by_field_name("arguments").named_children
            if len(given) >= 3:                                         # container_of(work, struct foo, work)
                return (":" + flat(given[1]).removeprefix("struct ").strip(" *"),)
            if len(given) == 2:                                         # list_next_entry(pos, node)
                return self.value(given[0], depth)
        return self.called(self.value(function, depth))

    def v_element(self, node, depth) -> tuple:
        return self.value(node.child_by_field_name("argument"), depth) + ("[]",)

    def v_new(self, node, depth) -> tuple:
        kind = node.child_by_field_name("type")
        return self.typed(kind.child_by_field_name("type") if kind is not None and kind.type == "type_descriptor" else kind)

    def v_cast(self, node, depth) -> tuple:
        return self.typed(child(node.child_by_field_name("type"), "type_identifier", "struct_specifier", "qualified_identifier",
                                "template_type") or node.child_by_field_name("type"))

    def v_path(self, node, depth) -> tuple:
        path = self.path_of(node)
        if len(path) == 1 and text(node).startswith("::"):             # ::close(fd): never a method
            return ("::" + path[0],)
        return (path[0], *("." + one for one in path[1:])) if path else UNKNOWN

    def v_template(self, node, depth) -> tuple:
        name = text(node.child_by_field_name("name"))
        if name.endswith("_cast"):
            given = node.child_by_field_name("arguments")
            return (":" + flat(given.named_children[0]),) if given is not None and given.named_children else UNKNOWN
        return (name,)

    def v_either(self, node, depth) -> tuple:
        first = self.value(node.child_by_field_name("consequence"), depth)
        return first if first not in (UNKNOWN, LITERAL) else self.value(node.child_by_field_name("alternative"), depth)


class CppReader(CReader):
    pass
