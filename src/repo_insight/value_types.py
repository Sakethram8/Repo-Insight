# value_types.py
"""What a value is, followed across files, so a call through it reaches its method.

The parser writes down what names are made from (parse/py_values.py). Here those notes
become *facts* that hold anywhere in the repository, and a call such as
`self.pool.get(key).close()` is walked one step at a time until its method is known.

Measured against Pyright's references on 17 repositories: before this, the map had 27% of
the callers of a method and 81% of those of a function.

Facts, by owner:

    class id     attribute name  -> values   `self.client = Client()`, `client: Client`
    class id     "+"             -> values   the types a Go struct embeds
    class id     "|"             -> values   what TypeScript's `type Shape = Circle | Square` names
    module id    variable name   -> values   `settings = Settings()`
    function id  "return"        -> values   its annotation, else what it returns
    function id  "yield"         -> values   what it yields
    function id  "@property"     -> [("?",)] reading it runs it
    function id  "@setter"       -> the function that assigning to that property runs

A value is a tuple: a head, then the parser's steps (`.name`, `()`, `[]`, `%`, `#1`, `^`).

    ("=pkg.db.connect", "()")    a name of the repository, called
    ("@pkg.db.Pool", ".get")     an instance of a class
    ("^pkg.db.Pool",)            the class itself
    ("$pkg.db.Pool", ".size")    `self` in that class, or in the subclass it runs on
    ("<pkg.db.Pool", ".close")   `super()` in that class
    ("{", value)                 a container of those; ("(", ((v, …), …)) a tuple
    ("?",)                       known not to be the repository's

A *type* is what a value comes to: "@class", "^class", ("f", function id, receiver),
("m", module id), ("{", types), ("(", (types, …)), or "?".
"""
from __future__ import annotations

import ast
import builtins
import re
from typing import TYPE_CHECKING, Callable, Iterable, Optional

from .parse.go_values import BUILTIN as GO_BUILTIN
from .parse.py_values import OTHER
from .resolve import SymbolTable, _extract_class_from_qualname, canonicalize_fqn, enclosing_local

if TYPE_CHECKING:
    from .model import FunctionDef, ParsedFile

Value = tuple
Facts = dict[str, dict[str, list[Value]]]         # owner id -> {name: values}

MOST_TYPES = 6               # a value that can be more things than this says nothing
DEEPEST = 24                 # facts followed for one value
NOTHING: frozenset = frozenset()
OUTSIDE = frozenset({"?"})

_BUILTINS = frozenset(dir(builtins))
_CONTAINERS = frozenset({
    "list", "List", "set", "Set", "frozenset", "FrozenSet", "Sequence", "MutableSequence", "Iterable",
    "Iterator", "Collection", "AsyncIterable", "AsyncIterator", "Generator", "AsyncGenerator", "deque",
    "Deque", "AbstractSet", "MutableSet", "KeysView", "ValuesView", "Reversible", "Queue"})
_MAPPINGS = frozenset({"dict", "Dict", "Mapping", "MutableMapping", "defaultdict", "DefaultDict",
                       "OrderedDict", "WeakValueDictionary"})
_TRANSPARENT = frozenset({"Optional", "Union", "Annotated", "ClassVar", "Final", "Required", "NotRequired",
                          "ReadOnly", "Awaitable", "InitVar", "ContextManager", "AbstractContextManager",
                          "AsyncContextManager", "AbstractAsyncContextManager"})
_GIVES_ITEM = frozenset({"get", "pop", "popleft", "setdefault", "get_nowait",
                         "shift", "at", "find", "findLast"})                          # … JavaScript's
_GIVES_ITEMS = frozenset({"values", "copy", "union", "intersection", "difference",
                          "filter", "slice", "concat", "sort", "reverse", "toSorted", "toReversed", "splice"})
PROPERTY = frozenset({"property", "cached_property", "abstractproperty", "hybrid_property", "lazyproperty"})

# Methods of strings, files, containers and the like. `x.append()` on an unknown x says
# nothing about the one class here that happens to define append().
COMMON_METHODS = frozenset(name for kind in (str, bytes, list, dict, set, int, float, tuple, object)
                           for name in dir(kind)) | frozenset({
    "read", "write", "close", "open", "flush", "seek", "readline", "readlines", "writelines", "fileno",
    "appendleft", "popleft", "acquire", "release", "wait", "notify", "put", "get_nowait", "put_nowait",
    "start", "run", "stop", "cancel", "done", "result", "send", "recv", "connect", "disconnect", "execute",
    "fetchone", "fetchall", "commit", "rollback", "cursor", "save", "load", "dump", "dumps", "loads", "parse",
    "group", "groups", "match", "search", "sub", "findall", "info", "debug", "warning", "error", "exception",
    "log", "exists", "mkdir", "unlink", "resolve", "is_file", "is_dir", "read_text", "write_text", "glob",
    "iterdir", "name", "value", "mean", "sum", "min", "max", "reshape", "astype", "numpy", "item", "tolist",
    "to", "cpu", "cuda", "detach", "forward", "backward", "step", "eval", "train", "size", "shape", "apply",
    "call", "invoke", "process", "handle", "create", "delete", "add_argument", "parse_args", "set", "reset",
    "json", "text", "post", "request", "patch", "head", "options", "submit", "map", "shutdown", "render",
    "validate", "register", "filter", "all", "first", "last", "count", "order_by", "query", "refresh"})

# The same for JavaScript: arrays, strings, maps, promises, the DOM, a logger, an HTTP client.
JS_COMMON_METHODS = frozenset("""
    push pop shift unshift slice splice concat join reverse sort indexOf lastIndexOf includes find findIndex
    findLast filter map forEach reduce reduceRight some every flat flatMap fill keys values entries at length
    charAt charCodeAt codePointAt startsWith endsWith padStart padEnd repeat replace replaceAll split substring
    substr toLowerCase toUpperCase trim trimStart trimEnd match matchAll search normalize localeCompare
    get set has add delete clear size then catch finally resolve reject all race any allSettled call apply bind
    toString toJSON valueOf toFixed toISOString getTime now parse stringify assign freeze create from isArray of
    addEventListener removeEventListener dispatchEvent querySelector querySelectorAll getElementById append
    appendChild removeChild remove insertBefore setAttribute getAttribute closest contains focus blur click select
    scrollTo scrollIntoView preventDefault stopPropagation getBoundingClientRect observe unobserve disconnect
    log info warn error debug trace send open close connect on off once emit subscribe unsubscribe next return
    throw json text blob arrayBuffer post put patch head options request fetch read write end pipe destroy start
    stop run pause resume cancel abort reset init load save update render mount unmount dispose exec test sync
    getState setState dispatch use listen name value current data type id key done submit validate process
    handle execute invoke register count first last query create insert upsert toArray reload refresh
""".split())
_JS_GLOBALS = frozenset("""
    Array Object String Number Boolean Symbol BigInt Math JSON Date RegExp Error TypeError RangeError Promise
    Map Set WeakMap WeakSet Proxy Reflect Intl URL URLSearchParams Blob File FileReader FormData Headers Request
    Response AbortController AbortSignal WebSocket EventSource Worker Event CustomEvent MouseEvent KeyboardEvent
    HTMLElement HTMLInputElement HTMLDivElement Element Node Document Window console window document navigator
    location history localStorage sessionStorage globalThis process Buffer require module exports fetch
    setTimeout clearTimeout setInterval clearInterval requestAnimationFrame cancelAnimationFrame queueMicrotask
    parseInt parseFloat isNaN isFinite encodeURIComponent decodeURIComponent structuredClone performance crypto
    Uint8Array ArrayBuffer DataView TextEncoder TextDecoder undefined NaN Infinity arguments alert confirm
    str int bool React
""".split())
JAVASCRIPT = frozenset({"javascript", "typescript"})


_TYPE_OF = re.compile(r"\b[tT]ype\[['\"]?(\w+)['\"]?\]")
_OPTIONAL = re.compile(r"^(?:typing\.)?Optional\[(.*)\]$")


class Annotations:
    """Type annotations of one file, read into values."""

    def __init__(self, name_of: Callable[[str], Optional[str]], classes: Callable[[str], bool],
                 builtin: frozenset = _BUILTINS, foreign: Callable[[str], bool] = lambda text: False):
        self.name_of, self.is_class, self.builtin, self.foreign = name_of, classes, builtin, foreign
        self.known: dict[str, list[Value]] = {}

    def read(self, text: str) -> list[Value]:
        found = self.known.get(text)
        if found is None:
            try:
                found = self._value(ast.parse(text.strip(), mode="eval").body, 0)
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                found = []
            self.known[text] = found
        return found

    def _value(self, node, depth: int) -> list[Value]:
        if depth > 8:
            return []
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                return self.read(node.value) if len(node.value) < 200 and not node.value.isspace() else []
            return []
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return self._value(node.left, depth + 1) + self._value(node.right, depth + 1)
        if isinstance(node, (ast.Name, ast.Attribute)):
            return self._named(node)
        if isinstance(node, ast.Subscript):
            return self._parameterised(node, depth)
        return []

    def _named(self, node) -> list[Value]:
        text = ast.unparse(node)
        if text.rpartition(".")[2] == "Self":
            return [("$",)]
        if text in ("None", "Any", "typing.Any", "object"):
            return []
        fqn = self.name_of(text)
        if fqn is None:
            return [OTHER] if text in self.builtin or self.foreign(text) else []
        return [(f"@{fqn}",)] if self.is_class(fqn) else [OTHER]

    def _parameterised(self, node, depth: int) -> list[Value]:
        name = ast.unparse(node.value).rpartition(".")[2]
        inside = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        read = lambda one: self._value(one, depth + 1)
        if name in _CONTAINERS and inside:
            return [("{", value) for value in read(inside[0])] or [OTHER]
        if name in _MAPPINGS and len(inside) == 2:
            return [("{", value) for value in read(inside[1])] or [OTHER]
        if name in ("tuple", "Tuple"):
            if len(inside) == 2 and isinstance(inside[1], ast.Constant) and inside[1].value is Ellipsis:
                return [("{", value) for value in read(inside[0])] or [OTHER]
            return [("(", tuple(tuple(read(one)) for one in inside))]
        if name in ("type", "Type"):
            return [("^" + value[0][1:],) for value in read(inside[0]) if value[0][:1] == "@"]
        if name == "Coroutine" and len(inside) == 3:
            return read(inside[2])
        if name == "Annotated":
            return read(inside[0])
        if name in _TRANSPARENT:
            return [value for one in inside for value in read(one)]
        return self._value(node.value, depth + 1)          # Repository[User]: a Repository


class FileValues:
    """One parsed file's notes, and its names turned into values that hold anywhere."""

    def __init__(self, pf: "ParsedFile", module: str, table: SymbolTable, scope, types: "Types"):
        self.pf, self.module, self.table, self.scope, self.types = pf, module, table, scope, types
        self.functions: dict[str, "FunctionDef"] = {}
        for func in pf.functions:
            self.functions.setdefault(func.qualname, func)
        self.notes: dict[str, dict[str, list[Value]]] = {}
        for where, name, chain in pf.value_notes:
            known = self.notes.setdefault(where, {}).setdefault(name, [])
            if chain not in known and len(known) < MOST_TYPES * 2:
                known.append(chain)
        self.builtin = _JS_GLOBALS if pf.language in JAVASCRIPT else GO_BUILTIN if pf.language == "go" else _BUILTINS
        self.annotations = Annotations(self._type_name, types.is_class, self.builtin, self._foreign)
        self.in_test = pf.file_path.rpartition("/")[2].startswith(("test_", "conftest")) \
            or pf.file_path.endswith("_test.py")

    def _type_name(self, text: str) -> Optional[str]:
        head, _, tail = text.partition(".")
        found = self.table.resolve(head)
        if found is None:
            found = f"{self.module}.{head}"
            if not self.types.is_known(found):
                return None
        return self.types.standing_for(self.types.canonical(f"{found}.{tail}" if tail else found))

    def _foreign(self, text: str) -> bool:
        """Whether a type no class here answers to is known to be another package's."""
        return False

    # -- a chain as a value ----------------------------------------------------

    def value(self, chain: Value, where: str, busy: frozenset = NOTHING) -> list[Value]:
        """*chain*, read in the scope *where*, as values that mean the same in any file."""
        head, steps = chain[0], tuple(chain[1:])
        if any(step[:2] == "(@" for step in steps if isinstance(step, str)):
            steps = tuple(self._handed(step) if step[:2] == "(@" else step for step in steps)
            chain = (head, *steps)
        if head == "{":
            return [("{", value, *chain[2:]) for value in self.value(chain[1], where, busy)]
        if head[:1] == ":":
            return [(*value, *steps) for value in self.annotations.read(head[1:])]
        if head == "?":
            return [OTHER]
        if self.pf.api_names:                              # CommonJS: exports.x, module.exports.x, app.x
            if head == "module" and steps[:1] == (".exports",):
                return [(f"={self.module}", *steps[1:])]
            if (head in self.pf.api_names or (head == self.pf.default_export and steps[:1]
                                              and steps[0][1:] in self.pf.exports)) and not self._bound_inside(head, where):
                return [(f"={self.module}", *steps)]
        if head == "super" and steps[:1] == ("()",):
            owner = self._class_around(where)
            return [(f"<{owner}", *steps[1:])] if owner else []
        return [(*value, *steps) if value != OTHER else OTHER for value in self._name(head, where, busy)]

    def _handed(self, step: str) -> str:
        """"(@User", a call with a class, with the class's full name; "()" when it is none of ours."""
        fqn = self._type_name(step[2:])
        return f"(@{fqn}" if fqn is not None and self.types.is_class(fqn) else "()"

    def _gives_back(self, func: "FunctionDef") -> bool:
        """`def get(self, kind: type[T]) -> T`: an object of the class it is handed."""
        if not func.return_annotation or not any("ype[" in text for text in func.param_types.values()):
            return False
        given = {name for text in func.param_types.values() for name in _TYPE_OF.findall(text)}
        back = {part.strip(" '\"") for part in _OPTIONAL.sub(r"\1", func.return_annotation.strip(" '\"")).split("|")}
        return any(self._type_name(name) is None or not self.types.is_class(self._type_name(name)) for name in given & back)

    def binds(self, name: str, where: str) -> bool:
        """Whether the function *where*, or one around it, gives *name* a value of its own;
        or the file does, to a name that is nothing else: `const { helper } = lib`."""
        return self._bound_inside(name, where) or (
            name in self.notes.get("<module>", {}) and not self.types.is_known(f"{self.module}.{name}")
            and self.table.resolve(name, where) is None
            and enclosing_local(name, where, self.module, self.types.known) is None)

    def _bound_inside(self, name: str, where: str) -> bool:
        while where and where != "<module>":
            func = self.functions.get(where)
            if name in self.notes.get(where, {}) or (func is not None and name in func.params):
                return True
            where = where.rpartition(".<locals>.")[0] if ".<locals>." in where else ""
        return False

    def _class_around(self, where: str) -> Optional[str]:
        qualname = _extract_class_from_qualname(where)
        return self.scope.get(qualname) if qualname else None

    def _name(self, name: str, where: str, busy: frozenset) -> list[Value]:
        if name in ("self", "cls"):
            owner = self._class_around(where)
            if owner is not None and self.types.is_class(owner):
                return [(("$" if name == "self" else "^") + owner,)]
            if not self.pf.api_names:
                return []
        inner = where
        while inner and inner != "<module>":
            if (inner, name) in busy:
                return []
            notes = self.notes.get(inner, {}).get(name)
            func = self.functions.get(inner)
            declared = func.param_types.get(name) if func is not None else None
            found = list(self.annotations.read(declared)) if declared else []
            if func is not None and not declared and name in func.params and self._takes_fixtures(func):
                found += self.types.fixture(name, self.pf.file_path)
            for chain in notes or ():
                found += self.value(chain, inner, busy | {(inner, name)})
            if found or notes or (func is not None and name in func.params):
                return found[:MOST_TYPES * 2]
            inner = inner.rpartition(".<locals>.")[0] if ".<locals>." in inner else ""
        nested = enclosing_local(name, where, self.module, self.types.known)
        if nested is not None:
            return [(f"={nested}",)]
        target = self.table.resolve(name, where)
        if target is None and (self.types.is_known(f"{self.module}.{name}")
                               or name in self.notes.get("<module>", {})):
            target = f"{self.module}.{name}"
        if target is None:
            return [OTHER] if name in self.builtin else []
        target = self.types.canonical(target)
        return [(f"={target}",)] if self.types.is_ours(target) else [OTHER]

    def _takes_fixtures(self, func: "FunctionDef") -> bool:
        return self.in_test and (func.name.startswith("test") or any("fixture" in d for d in func.decorators))

    # -- the facts this file states -------------------------------------------

    def facts(self) -> Facts:
        out: Facts = {}

        def add(owner: Optional[str], name: str, values: Iterable[Value]) -> None:
            if owner is None:
                return
            known = out.setdefault(owner, {}).setdefault(name, [])
            known += [value for value in values if value not in known]

        for where, names in self.notes.items():
            if where == "<module>":
                for name, chains in names.items():
                    if not name.startswith("self."):
                        add(self.module, name, (v for chain in chains for v in self.value(chain, where)))
                continue
            in_class = where.endswith(".__classbody__")
            owner = self.scope.get(where[:-len(".__classbody__")]) if in_class else self._class_around(where)
            for name, chains in names.items():
                if in_class and "." not in name:
                    add(owner, name, (v for chain in chains for v in self.value(chain, where)))
                elif name.startswith("self.") and owner is not None:
                    add(owner, name[5:], (v for chain in chains for v in self.value(chain, where)))
        for func in self.pf.functions:
            function_id = self.scope.at(func.qualname, func.start_line)
            if function_id is None:
                continue
            notes = self.notes.get(func.qualname, {})
            if func.return_annotation and self.pf.language == "python":      # else among the notes
                add(function_id, "return", self.annotations.read(func.return_annotation))
            else:
                add(function_id, "return", (v for chain in notes.get("return", ())
                                            for v in self.value(chain, func.qualname)))
            for name in notes:
                if name[:1] == "(":                          # what it calls its callbacks with
                    add(function_id, name, (v for chain in notes[name] for v in self.value(chain, func.qualname)))
            if self.pf.language == "python" and self._gives_back(func):
                add(function_id, "@given", [OTHER])
            if "yield" in notes:
                add(function_id, "yield", [v for chain in notes["yield"] for v in self.value(chain, func.qualname)]
                    or [OTHER])
            if any(d.split("(")[0].rpartition(".")[2] in PROPERTY for d in func.decorators):
                add(function_id, "@property", [OTHER])
            for decorator in func.decorators:
                if decorator == f"{func.name}.setter":
                    add(self.scope.get(func.qualname), "@setter", [(f"={function_id}",)])
        return {owner: {name: values for name, values in names.items() if values}
                for owner, names in out.items() if any(names.values())}


class GoFileValues(FileValues):
    """The same for a Go file, whose names come from its folder's files and its imports."""

    def _type_name(self, text: str) -> Optional[str]:
        head, _, rest = text.partition(".")
        names = self.pf.package_names if not rest else self.pf.imported_packages.get(head)
        return names.get(rest or head) if names else None

    def _foreign(self, text: str) -> bool:
        head, _, rest = text.partition(".")                 # http.Header, net/http not being ours
        return bool(rest) and head in self.pf.imported_packages and self.pf.imported_packages[head] is None

    def value(self, chain: Value, where: str, busy: frozenset = NOTHING) -> list[Value]:
        head = chain[0]
        if head in self.pf.imported_packages and len(chain) > 1 and not self.binds(head, where):
            names = self.pf.imported_packages[head]
            found = names.get(chain[1][1:]) if names is not None else None
            return [(f"={found}", *chain[2:])] if found else [OTHER]
        return super().value(chain, where, busy)

    def _name(self, name: str, where: str, busy: frozenset) -> list[Value]:
        if (where, name) in busy:
            return []
        notes = self.notes.get(where, {}).get(name) if where != "<module>" or "@" in name else None
        if notes is not None:
            return [value for chain in notes for value in self.value(chain, where, busy | {(where, name)})]
        if name in self.pf.bound.get(where, ()):           # a variable, of a type nobody states
            return []
        found = self.pf.package_names.get(name)
        return [(f"={found}",)] if found else [OTHER] if name in self.builtin else []

    def facts(self) -> Facts:
        out = super().facts()
        for func in self.pf.functions:
            # A method may sit in another file than its type: that type's facts name it.
            owner = self.pf.package_names.get(func.class_name) if func.is_method else None
            method = self.scope.at(func.qualname, func.start_line)
            if owner is not None and method is not None and method != f"{owner}.{func.name}":
                out.setdefault(owner, {})[func.name] = [(f"={method}",)]
        return out


class Types:
    """Walks values through the facts of the whole repository.

    *stored* answers for files not read this run: the facts of one owner id."""

    def __init__(self, classes: set[str], functions: set[str], modules: set[str],
                 bases: dict[str, list[str]], reexports: dict[str, str],
                 shadowed: Optional[dict[str, str]] = None,
                 stored: Optional[Callable[[str], dict[str, list[Value]]]] = None,
                 conftests: Optional[dict[str, str]] = None,
                 module_of_file: Optional[dict[str, str]] = None):
        self.classes, self.functions, self.modules = classes, functions, modules
        self.known = classes | functions
        self.bases, self.reexports, self.shadowed = bases, reexports, shadowed or {}
        self.stored, self.facts = stored, {}
        self.conftests, self.module_of_file = conftests or {}, module_of_file or {}
        self.tops = {module.partition(".")[0] for module in modules}
        self._scripts: Optional[set[str]] = None           # the JavaScript and TypeScript modules
        self._memo: dict[tuple, tuple[frozenset, frozenset]] = {}
        self._partial: dict[tuple, tuple[frozenset, frozenset, int]] = {}   # … and the loop's first value
        self._busy: dict[tuple, int] = {}                  # values being worked out: how deep
        self._uses: list[set[str]] = [set()]
        self._naming = 0                                   # parts of a dotted name being looked up
        self._reached: list[int] = [0]                     # the shallowest busy value each one met
        self._orders: dict[str, list[str]] = {}

    # -- names -----------------------------------------------------------------

    def is_class(self, fqn: str) -> bool:
        return fqn in self.classes

    def is_known(self, fqn: str) -> bool:
        return fqn in self.known

    def is_ours(self, fqn: str) -> bool:
        """Whether a dotted name starts at one of the repository's modules."""
        if fqn in self.known or fqn in self.modules:
            return True
        while "." in fqn:
            fqn = fqn.rpartition(".")[0]
            if fqn in self.modules or fqn in self.known:
                return True
        return False

    def canonical(self, fqn: str) -> str:
        return canonicalize_fqn(fqn, self.reexports)

    def standing_for(self, fqn: str) -> str:
        """The class a CommonJS module hands out, for a type that names the module."""
        for _ in range(4):
            if fqn in self.known or fqn not in self.modules or fqn not in self.shadowed:
                break
            fqn = self.canonical(self.shadowed[fqn])
        return fqn

    def owner_facts(self, owner: str) -> dict[str, list[Value]]:
        found = self.facts.get(owner)
        if found is None:
            found = self.facts[owner] = (self.stored(owner) if self.stored else {})
        return found

    def fixture(self, name: str, path: str) -> list[Value]:
        """The pytest fixture *name* as a test in *path* sees it: its own module's, else the
        nearest conftest.py's."""
        self._uses[-1].add(name)
        folder, modules = path, [self.module_of_file.get(path)]
        while "/" in folder:
            folder = folder.rpartition("/")[0]
            modules.append(self.conftests.get(folder))
        modules.append(self.conftests.get(""))
        for module in modules:
            if module and f"{module}.{name}" in self.functions:
                return [(f"={module}.{name}", "&")]
        return []

    # -- walking a value ---------------------------------------------------------

    def of(self, value: Value, receiver: Optional[str] = None) -> frozenset:
        """The types *value* can come to."""
        key = (value, receiver)
        found = self._memo.get(key)
        if found is not None:
            self._uses[-1] |= found[1]
            return found[0]
        # Names refer to each other in loops. A value met again while it is being worked out
        # adds nothing; what was worked out inside the loop may then be partial, so it is kept
        # until the loop's first value is done, and only complete answers are kept for good.
        # Each value is thus worked out once a question, however tangled the classes are.
        partial = self._partial.get(key)
        if partial is not None:
            self._uses[-1] |= partial[1]
            self._reached[-1] = min(self._reached[-1], partial[2])
            return partial[0]
        depth = self._busy.get(key)
        if depth is not None or len(self._busy) > DEEPEST:
            self._reached[-1] = min(self._reached[-1], depth or 0)
            return NOTHING
        depth, before = len(self._busy), len(self._partial)
        self._busy[key] = depth
        self._uses.append(set())
        self._reached.append(depth)
        try:
            types = self._start(value, receiver)
            steps = value[2:] if value[0] in ("{", "(") else value[1:]
            for step in steps:
                types = self._union(self._step(one, step) for one in types)
                if not types:
                    break
        finally:
            del self._busy[key]
            uses, reached = self._uses.pop(), self._reached.pop()
            self._uses[-1] |= uses
        if reached >= depth:
            while len(self._partial) > before:
                self._partial.popitem()
            self._memo[key] = (types, frozenset(uses))
        else:
            self._reached[-1] = min(self._reached[-1], reached)
            self._partial[key] = (types, frozenset(uses), reached)
        return types

    @staticmethod
    def _union(found: Iterable[frozenset]) -> frozenset:
        out: set = set()
        for types in found:
            out |= types
        return frozenset(out) if len(out) <= MOST_TYPES else NOTHING

    def _all(self, values: Iterable[Value], receiver: Optional[str] = None) -> frozenset:
        return self._union(self.of(value, receiver) for value in values)

    def _start(self, value: Value, receiver: Optional[str]) -> frozenset:
        head = value[0]
        if head == "{":
            return frozenset({("{", self.of(value[1], receiver))})
        if head == "(":
            return frozenset({("(", tuple(self._all(part, receiver) for part in value[1]))})
        mark, name = head[:1], head[1:]
        if mark == "=":
            return self._named(name)
        if mark == "$":
            if receiver is not None:
                return frozenset({receiver})
            return frozenset({f"@{name}"}) if name else NOTHING
        if mark == "<":
            return frozenset({("s", name, receiver)})
        if mark == "@" and (named := self.owner_facts(name).get("|")):
            return self._all(named, receiver) or frozenset({head})
        if mark in "@^":
            return frozenset({head})
        return OUTSIDE

    def _named(self, fqn: str) -> frozenset:
        fqn = self.canonical(fqn)
        if fqn in self.classes:
            return frozenset({f"^{fqn}"})
        if fqn in self.functions:
            return frozenset({("f", fqn, None)})
        if fqn in self.modules:
            # `from pkg.ops import resize` where pkg/ops/resize.py defines resize() and the
            # package re-exports it: the name is the function, though a module has it too.
            hidden = self.shadowed.get(fqn)
            if hidden is not None and (hidden := self.canonical(hidden)) != fqn and self._naming <= DEEPEST and (
                    hidden in self.known or hidden in self.modules):
                self._naming += 1                          # a.js and b.js may hand out each other
                try:
                    return self._named(hidden) | {("m", fqn)}
                finally:
                    self._naming -= 1
            made = self.owner_facts(fqn).get("module.exports")       # module.exports = new Store()
            return self._all(made) | {("m", fqn)} if made else frozenset({("m", fqn)})
        outer, _, name = fqn.rpartition(".")
        if not outer:
            return OUTSIDE
        if outer in self.modules:
            self._uses[-1].add(name)
            values = self.owner_facts(outer).get(name)
            return self._all(values) if values else NOTHING
        if self._naming > DEEPEST:                         # re-exports that name each other
            return NOTHING
        self._naming += 1
        try:
            return self._union(self._step(one, f".{name}") for one in self._named(outer))
        finally:
            self._naming -= 1

    def order(self, cls: str) -> list[str]:
        """*cls* and its first-party bases, nearest first."""
        found = self._orders.get(cls)
        if found is None:
            found, queue = [], [cls]
            while queue:
                one = queue.pop(0)
                if one not in found:
                    found.append(one)
                    # A Go struct has the methods of what it embeds.
                    queue.extend(value[0][1:] for value in self.owner_facts(one).get("+", ()) if value[0][:1] == "@")
                    queue.extend(base for base in self.bases.get(one, ()) if base in self.classes)
            self._orders[cls] = found
        self._uses[-1].update("^" + one for one in found)
        return found

    def member(self, cls: str, name: str, skip: int = 0) -> Optional[tuple[str, str]]:
        """("function" | "class" | "field", id or owner) of *name* in *cls* or its bases."""
        self._uses[-1].add(name)
        for owner in self.order(cls)[skip:]:
            fqn = f"{owner}.{name}"
            if fqn in self.functions:
                return "function", fqn
            if fqn in self.classes:
                return "class", fqn
            if name in self.owner_facts(owner):
                return "field", owner
        return None

    def is_property(self, function: str) -> bool:
        return "@property" in self.owner_facts(function)

    def returns(self, function: str, receiver: Optional[str]) -> frozenset:
        self._uses[-1].add(function.rpartition(".")[2])
        facts = self.owner_facts(function)
        found = self._all(facts.get("return", ()), receiver)
        if not found and "yield" in facts:
            return frozenset({("{", self._all(facts["yield"], receiver))})
        return found

    def _step(self, one, step: str) -> frozenset:
        if one == "?":
            return OUTSIDE
        if step[0] == ".":
            return self._attribute(one, step[1:])
        if step == "&":                                    # a fixture's value, as its test gets it
            facts = self.owner_facts(one[1]) if one[0] == "f" else {}
            types = self.returns(one[1], one[2]) if one[0] == "f" else NOTHING
            if "yield" in facts:
                types = self._union(t[1] for t in types if isinstance(t, tuple) and t[0] == "{")
                types = types or self._all(facts["yield"], one[2])
            return types
        if step[:2] == "(@":                               # called with one class, see FileValues._handed
            if one[0] == "f" and "@given" in self.owner_facts(one[1]):
                self._uses[-1].add(one[1].rpartition(".")[2])
                return frozenset({f"@{step[2:]}"})
            step = "()"
        if step[0] == "(" and step != "()":                # "(1>0": see js_values.callbacks
            if one[0] != "f":
                return NOTHING
            self._uses[-1].add(one[1].rpartition(".")[2])
            return self._all(self.owner_facts(one[1]).get(step, ()), one[2])
        if isinstance(one, str):
            return self._object_step(one[0], one[1:], one, step)
        kind = one[0]
        if kind == "f":
            return self.returns(one[1], one[2]) if step == "()" else NOTHING
        if kind == "{":
            return one[1] if step in ("[]", "%") or step[0] == "#" else NOTHING
        if kind == "(":
            if step[0] == "#":
                return one[1][int(step[1:])] if int(step[1:]) < len(one[1]) else NOTHING
            return self._union(one[1]) if step == "[]" else NOTHING
        if kind == "{.":                                   # a container's method, called
            if step != "()":
                return NOTHING
            return one[1] if one[2] in _GIVES_ITEM else (
                frozenset({("{", one[1])}) if one[2] in _GIVES_ITEMS else OUTSIDE)
        return NOTHING

    def _object_step(self, mark: str, cls: str, one: str, step: str) -> frozenset:
        def through(*methods: str) -> Optional[frozenset]:
            for method in methods:
                found = self.member(cls, method)
                if found is not None and found[0] == "function":
                    return self.returns(found[1], one)
            return None

        if step == "()":
            return frozenset({f"@{cls}"}) if mark == "^" else (through("__call__") or NOTHING)
        if step == "^":
            return frozenset({f"^{cls}"}) if mark == "@" else NOTHING
        if mark == "^":                                    # Repository[User](…): the class itself
            return frozenset({one}) if step == "[]" and not self._is_script(cls) else NOTHING
        if step == "%":
            return through("__enter__", "__aenter__") or frozenset({one})
        if step == "[]":
            found = through("__getitem__")
            if found is None:
                # What __iter__ gives is a container, or an iterator (often the object itself)
                # whose __next__ gives the items.
                found = self._union(self._object_step(t[0], t[1:], t, "next") if isinstance(t, str) and t != "?"
                                    else self._step(t, "[]") for t in through("__iter__", "__aiter__") or ())
            return found
        if step == "next":
            return through("__next__", "__anext__") or NOTHING
        return NOTHING

    def _attribute(self, one, name: str) -> frozenset:
        if isinstance(one, str) or one[0] == "s":
            above = not isinstance(one, str)
            cls, receiver = (one[1], one[2] or f"@{one[1]}") if above else (one[1:], one)
            found = self.member(cls, name, skip=1 if above else 0)
            if found is None:
                return frozenset({one}) if not above and one[0] == "^" and self._runs(cls, name) else NOTHING
            kind, where = found
            if kind == "class":
                return frozenset({f"^{where}"})
            if kind == "field":
                return self._all(self.owner_facts(where)[name], receiver if receiver[0] == "@" else None)
            if receiver[0] == "@" and self.is_property(where):
                return self.returns(where, receiver)
            return frozenset({("f", where, receiver)})
        if one[0] == "m":
            return self._named(f"{one[1]}.{name}")
        if one[0] == "f" and self._runs(one[1], name):
            return frozenset({one})
        if one[0] == "{":
            # `ref.current` is what a reference holds; anything else a container's method.
            return one[1] if name in ("current", "value") else frozenset({("{.", one[1], name)})
        return NOTHING

    def _runs(self, fqn: str, name: str) -> bool:
        """Whether .name of a function is another way to call it: JavaScript's Base.call(this)."""
        return name in ("call", "apply") and self._is_script(fqn)

    def _is_script(self, fqn: str) -> bool:
        """Whether *fqn* is written in JavaScript or TypeScript."""
        if self._scripts is None:
            self._scripts = {module for path, module in self.module_of_file.items() if not path.endswith((".py", ".pyi", ".go"))}
        while fqn and fqn not in self.modules:
            fqn = fqn.rpartition(".")[0]
        return fqn in self._scripts

    # -- questions ---------------------------------------------------------------

    def called(self, values: Iterable[Value]) -> tuple[dict[str, Optional[str]], bool]:
        """({function or class a call of any of *values* runs: the class it was called on},
        whether every value is known to be somebody else's)."""
        targets: dict[str, Optional[str]] = {}
        seen, outside = False, True
        for value in values:
            types = self.of(value)
            seen = seen or bool(types)
            for one in types:
                if isinstance(one, tuple) and one[0] == "f":
                    targets.setdefault(one[1], one[2][1:] if one[2] else None)
                    outside = False
                elif isinstance(one, str) and one != "?":
                    outside = False
                    if one[0] == "^":
                        targets.setdefault(one[1:], None)
                    elif (found := self.member(one[1:], "__call__")) and found[0] == "function":
                        targets.setdefault(found[1], one[1:])
                elif isinstance(one, tuple) and one[0] == "m":
                    outside = False
        return targets, seen and outside

    def property_read(self, value: Value) -> set[str]:
        """The properties that reading *value* (it ends in `.name`) runs; the setters that
        assigning to it does (`.name`, then `=`)."""
        written, value = value[-1] == "=", value[:-1] if value[-1] == "=" else value
        name, found = value[-1][1:], set()
        for one in self.of(value[:-1]) if len(value) > 1 else ():
            above = isinstance(one, tuple) and one[0] == "s"
            if not above and not (isinstance(one, str) and one[:1] == "@"):
                continue
            member = self.member(one[1] if above else one[1:], name, skip=1 if above else 0)
            if member is None or member[0] != "function" or not self.is_property(member[1]):
                continue
            if not written:
                found.add(member[1])
            for setter in self.owner_facts(member[1]).get("@setter", ()) if written else ():
                found.add(setter[0][1:])
        return found

    def handed_on(self, value: Value) -> set[str]:
        """The functions and classes that *value* (it ends in `.name`, not called) names:
        `onClick={this.submit}`, `queryFn: api.list`, `import(…).then((m) => m.Page)`."""
        return {one[1] if isinstance(one, tuple) else one[1:] for one in self.of(value)
                if (isinstance(one, tuple) and one[0] == "f") or (isinstance(one, str) and one[0] == "^")}

    def place(self, fqn: str) -> Optional[str]:
        """The function or class a dotted name comes to, through whatever modules import it."""
        for one in self._named(fqn):
            if isinstance(one, tuple) and one[0] == "f":
                return one[1]
            if isinstance(one, str) and one[0] == "^":
                return one[1:]
        return None

    def take_uses(self) -> set[str]:
        """The names looked up since the last call: what a file's links rest on."""
        uses, self._uses[0] = self._uses[0], set()
        return uses
