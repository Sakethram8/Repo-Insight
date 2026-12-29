# languages/typed.py
"""C, C++, Java, C#, Rust, PHP, Ruby, Kotlin and Swift: what names mean across files.

The readers (parse/typed/) note what each value is made of; here every file's declarations
are known, so each call is followed to the function it runs:

    helper()            this file's, an imported one, one in a header this file includes …
    user.save()         the type of `user` → its save, its own or inherited
    repo.find(1).go()   what find returns → its go
    new Foo(1)          the type, and the constructor that takes one argument
    void Foo::bar()     belongs to Foo, wherever Foo is declared

Three outcomes. Followed: linked. Known to be someone else's (`std::move`, `list.add`): left
outside. Unknown receiver: linked only if one type in the repository has a method of that
name, and marked as a guess ("inferred" in answers).

Java and Kotlin share one resolver, as do C and C++: they call each other. No compiler or
build file is needed, so nothing is known of code generated at build time, of macros that
make functions, or of which `#if` branch is live (every branch is read).
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Optional

from ..model import CallEdge, FunctionDef, ParsedFile
from ..common_names import COMMON_METHODS, JS_COMMON_METHODS

EXTENSIONS = {
    "c": (".c", ".h"),
    "cpp": (".cc", ".cpp", ".cxx", ".c++", ".hh", ".hpp", ".hxx", ".h++", ".ipp", ".tpp", ".inl"),
    "java": (".java",), "csharp": (".cs",), "rust": (".rs",), "php": (".php",), "ruby": (".rb", ".rake"),
    "kotlin": (".kt", ".kts"), "swift": (".swift",),
}
FAMILY = {"c": "c", "cpp": "c", "java": "jvm", "kotlin": "jvm", "csharp": "csharp", "rust": "rust", "php": "php",
          "ruby": "ruby", "swift": "swift"}
TYPED = frozenset(FAMILY)
TYPED_EXTENSIONS = tuple(e for group in EXTENSIONS.values() for e in group)
OVERLOADS = frozenset({"cpp", "java", "csharp", "kotlin", "swift"})       # one name, several functions, by arguments
PARTIAL = frozenset({"csharp", "ruby"})                    # a type written in several places is one type
IMPLICIT = frozenset({"cpp", "java", "kotlin", "csharp", "swift", "ruby"})  # f() may be a method of the type around it
CALLS_TYPES = frozenset({"cpp", "kotlin", "swift"})        # Foo() makes a Foo
WIDE = frozenset({"c", "cpp", "csharp", "ruby", "swift"})  # names are found without an import of their own
_COMMON = COMMON_METHODS | JS_COMMON_METHODS | frozenset(
    "add addAll size length count isEmpty empty push_back emplace_back pop_back begin end front back data clear insert erase "
    "append remove contains containsKey equals hashCode toString to_s inspect clone copy close open read write get set put "
    "build start stop run init next hasNext iter len unwrap expect into from as_ref as_str to_string to_owned is_some is_none "
    "is_ok is_err map filter collect fold find first last sort reverse join split trim format print println log debug info warn error "
    "Add Remove Contains ToString Equals GetHashCode Dispose Count Where Select First Any All ToList ToArray Invoke Get Set "
    "reset swap str c_str at name value key type id update delete create save load process handle execute apply call test "
    "is_a? kind_of? instance_of? respond_to? public_send instance_variable_get instance_variable_set tap then method methods "
    "each present? blank? nil? empty? any? all? include? merge fetch dig freeze dup lock unlock send receive resume cancel".split())
_SMART = frozenset("Box Rc Arc Ref RefMut Cow Pin unique_ptr shared_ptr weak_ptr scoped_refptr RefPtr scoped_ptr intrusive_ptr "
                   "not_null raw_ptr observer_ptr reference_wrapper MutexGuard RwLockReadGuard RwLockWriteGuard Lazy LazyLock "
                   "OnceCell OnceLock NonNull".split())
_WRAPS = frozenset("Option Result Optional optional Task ValueTask Future CompletableFuture Promise expected StatusOr Mutex RwLock RefCell "
                   "Cell Provider Single Mono Maybe Deferred future atomic Weak WeakReference AtomicReference ThreadLocal Nullable "
                   "ObjectProvider Supplier Callable Func".split())
_PASSES = frozenset("unwrap expect unwrap_or unwrap_or_else unwrap_or_default get value as_ref as_mut lock read write borrow borrow_mut "
                    "try_lock orElse orElseThrow orElseGet Value Result await join clone cloned copied as_deref as_deref_mut ok or_else "
                    "map_err context with_context load upgrade block GetAwaiter ConfigureAwait take replace release getIfAvailable ok_or "
                    "ok_or_else getValue".split())
_ELEMENT = frozenset("get first last front back at top peek pop poll remove getFirst getLast First Last Single FirstOrDefault LastOrDefault "
                     "SingleOrDefault firstOrNull lastOrNull single find next nth element valueAt getOrNull getValue getOrDefault computeIfAbsent "
                     "get_mut last_mut first_mut GetValueOrDefault FirstAsync FirstOrDefaultAsync popLast removeFirst removeLast min max findFirst findAny "
                     "or_insert_with or_default entry".split())
_SAME = frozenset("iter iter_mut into_iter stream values filter sorted reversed begin end cbegin rbegin skip take limit toList ToList ToArray "
                  "Where OrderBy OrderByDescending Skip Take AsEnumerable AsReadOnly distinct peekable rev as_slice clone subList drop dropFirst "
                  "prefix suffix parallelStream Values collect toSet asSequence chunks to_vec sort_by lock read write iterator".split())
_RUBY_CORE = frozenset("File Dir String Array Hash Set Time Date Struct Class Module Object Integer Float Symbol Proc Method Process "
                       "Kernel IO Thread Mutex Queue Range Regexp Error Exception Logger URI JSON YAML ERB Comparable Enumerable".split())
# The C library's: a repository's own is meant only where its header is included.
_LIBC = frozenset("""free malloc calloc realloc strdup strndup open close read write fopen fclose fread fwrite fflush fputs fputc puts
    putchar getc fgetc fgets ungetc printf fprintf sprintf snprintf vprintf vfprintf vsnprintf vsprintf asprintf perror remove rename
    unlink stat fstat lstat mkdir rmdir access chdir getcwd dup dup2 pipe fork exec execv execvp wait waitpid kill signal sigaction raise
    exit abort atexit getenv setenv system select poll socket bind listen accept connect send recv sendto recvfrom shutdown setsockopt
    getsockopt getaddrinfo freeaddrinfo fcntl ioctl mmap munmap memcpy memmove memset memcmp memchr strcpy strncpy strcat strcmp strncmp
    strcasecmp strncasecmp strlen strchr strrchr strstr strtok strtol strtoul strtoll strtoull strtod atoi atol atof strerror isalpha
    isdigit isspace isalnum isprint ispunct isupper islower tolower toupper abs labs fabs floor ceil pow sqrt log exp fmod sin cos round
    rand srand random srandom time clock gettimeofday clock_gettime localtime localtime_r gmtime gmtime_r mktime strftime sleep usleep
    nanosleep qsort bsearch setjmp longjmp assert fseek ftell rewind ftruncate fsync lseek opendir readdir closedir isatty getpid
    pthread_create pthread_join pthread_mutex_lock pthread_mutex_unlock pthread_mutex_init dlopen dlsym dlclose basename dirname
    move swap forward min max begin end""".split())
_SELF = frozenset({"Self", "self", "static", "this"})
_CONSTRUCTORS = {"php": "__construct", "ruby": "initialize", "swift": "init"}
_QUALIFIERS = re.compile(r"\b(?:const|volatile|struct|class|enum|union|typename|mut|dyn|impl|out|in|ref|final|some|any|inout|"
                         r"register|static|inline|unsigned|signed|readonly|unowned|weak|borrowing|consuming|global)\b(?!\s*[.<:])|'\w+\b|@\w+")
_NAME = re.compile(r"[A-Za-z_][\w.]*")
_PARAMETER = re.compile(r"^[A-Z][0-9]?$|^T[A-Z]\w*$")
OUTSIDE = object()                                         # a value known not to be this repository's


def split_type(said: str) -> tuple[str, list[str]]:
    """`const std::vector<Foo*>&` → ("std.vector", ["Foo*"]); `[Foo]`, `Foo[]` → ("[]", ["Foo"])."""
    if said.strip("&*?! ") in _SELF:
        return said.strip("&*?! "), []
    said = _QUALIFIERS.sub(" ", said.replace("::", ".").replace("\\", ".")).strip().strip("&*?! ").strip().lstrip(".")
    if said.startswith("[") and said.endswith("]"):
        inner = said[1:-1]
        return "[]", [inner.rpartition(":")[2] if ":" in inner else inner.split(";")[0]]
    if said.endswith("[]"):
        return "[]", [said[:-2]]
    cut = said.find("<")
    if cut < 0:
        match = _NAME.match(said)
        return (match.group(0) if match else ""), []
    close, depth = cut, 0
    for close in range(cut, len(said)):
        depth += {"<": 1, ">": -1}.get(said[close], 0) if said[close - 1:close + 1] not in ("->", "=>") else 0
        if depth == 0:
            break
    if said[close + 1:close + 2] == ".":                               # SkipList<K>::Iterator
        return split_type(said[:cut] + said[close + 1:])
    name, inner, depth, parts, start = said[:cut].strip(), said[cut + 1:said.rfind(">")], 0, [], 0
    for i, ch in enumerate(inner):
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(inner[start:i].strip())
            start = i + 1
    parts.append(inner[start:].strip())
    return name.strip(". "), [p for p in parts if p]


MANY_HELD = 40                                             # functions one field may hold


@dataclass(eq=False)
class Fn:
    d: FunctionDef
    file: "File"
    cls: Optional["Cls"] = None
    space: str = ""
    low: int = 0
    high: int = 99
    id: str = ""

    @property
    def name(self) -> str:
        return self.d.name


@dataclass(eq=False)
class Cls:
    name: str
    qual: str
    space: str
    file: "File"
    kind: str
    id: str = ""
    methods: dict[str, list[Fn]] = field(default_factory=dict)
    fields: dict[str, tuple] = field(default_factory=dict)            # name → (chain, file)
    bases: list[tuple[str, "File"]] = field(default_factory=list)
    parts: list = field(default_factory=list)                         # its ClassDefs
    order: Optional[list["Cls"]] = None
    foreign: bool = False                                             # a base outside the repository


@dataclass(eq=False)
class File:
    pf: ParsedFile
    module: str
    test: bool = False
    seen: Optional[frozenset] = None                                  # C: the files it includes, and theirs

    @property
    def rel(self) -> str:
        return self.pf.file_path

    @property
    def lang(self) -> str:
        return self.pf.language


@dataclass(frozen=True)
class At:
    """Where a name is written: the file, the type around it."""
    file: File
    cls: Optional[Cls] = None


@dataclass(frozen=True)
class Raw:
    """A value of a type that is not the repository's own: `List<Foo>`."""
    name: str
    args: tuple[str, ...]
    at: At


@dataclass(frozen=True)
class Space:
    path: str


@dataclass(frozen=True)
class Above:
    """`super`: the type's bases."""
    cls: Cls


class Resolver:
    def __init__(self, repo_root: Path, files: list[ParsedFile], module_map: dict[str, str], family: str):
        self.root, self.family, self.module_map = Path(repo_root), family, module_map
        self.files: dict[str, File] = {pf.file_path: File(pf, module_map[pf.file_path]) for pf in files if pf.file_path in module_map}
        extensions = tuple(e for lang, group in EXTENSIONS.items() if FAMILY[lang] == family for e in group)
        for rel, module in module_map.items():                        # not read this run: their declarations
            if rel.endswith(extensions) and rel not in self.files and (pf := _declarations(self.root / rel, rel)) is not None:
                self.files[rel] = File(pf, module)
        from ..indexer import _is_test_path
        for file in self.files.values():
            file.test = _is_test_path(file.rel)
        self.files = dict(sorted(self.files.items()))                 # the same answer whichever files changed
        self.classes: dict[str, list[Cls]] = defaultdict(list)
        self.functions: dict[str, list[Fn]] = defaultdict(list)
        self.methods: dict[str, list[Fn]] = defaultdict(list)
        self.extensions: dict[str, list[tuple[str, Fn]]] = defaultdict(list)
        self.typedefs: dict[str, list[tuple[str, File]]] = defaultdict(list)
        self.renames: dict[str, set[str]] = defaultdict(set)          # C: #define zfree je_free
        self.fills: set[tuple[str, int]] = set()
        self.variables: dict[str, list[File]] = defaultdict(list)     # C: those other files can use
        self.globals: dict[str, list[tuple[tuple, File]]] = defaultdict(list)
        self.spaces: set[str] = set()
        self.runs: set[str] = set()
        self.crates: dict[str, str] = {}
        self._found: dict[tuple, object] = {}
        self._by_name: dict[str, list[str]] = defaultdict(list)       # C: file name → paths
        self._busy: set = set()
        self._below: Optional[dict[int, list[Cls]]] = None            # type → its subtypes
        if family == "rust":
            self._name_crates()
        elif family == "c":
            self._name_spaces()
        for file in self.files.values():
            self._by_name[file.rel.rpartition("/")[2]].append(file.rel)
        self._read_types()
        self._place_functions()
        self._give_ids()
        self._fill_fields()

    # -- what there is -------------------------------------------------------------------

    def _name_crates(self) -> None:
        """`@crates/core.a.b` → `mycore.a.b`, with the name crates/core/Cargo.toml gives."""
        for file in self.files.values():
            facts = file.pf.typed
            folder, _, rest = facts.space.partition(".")
            if folder not in self.crates:
                name = PurePosixPath(folder[1:]).name or "crate"
                try:
                    said = re.search(r'\[package\][^\[]*?^\s*name\s*=\s*"([^"]+)"', (self.root / folder[1:] / "Cargo.toml")
                                     .read_text(encoding="utf-8", errors="replace"), re.M | re.S)
                    name = said.group(1) if said else name
                except OSError:
                    pass
                self.crates[folder] = name.replace("-", "_")
            crate = self.crates[folder]
            swap = {folder: crate}
            facts.space = ".".join(p for p in (crate, rest) if p)
            facts.spaces = {k: ".".join([swap.get(v.partition(".")[0], v.partition(".")[0]), *filter(None, [v.partition(".")[2]])])
                            for k, v in facts.spaces.items()}

    def _name_spaces(self) -> None:
        """Namespaces opened by a macro (parse/typed/cfamily.py) get the name the macro gives."""
        known: dict[str, str] = {}
        for file in self.files.values():
            for name, said in list(file.pf.typed.typedefs.items()):
                if said.startswith("namespace "):
                    known[name] = max(known.get(name, ""), said[10:], key=len)
                    del file.pf.typed.typedefs[name]
        if known:
            def plain(path: str, depth: int = 0) -> str:
                return ".".join(p for part in path.split(".")
                                if (p := plain(known[part], depth + 1) if part in known and depth < 5 else part))

            for file in self.files.values():
                file.pf.typed.space = plain(file.pf.typed.space)
                file.pf.typed.spaces = {k: plain(v) for k, v in file.pf.typed.spaces.items()}

    def _space(self, file: File, qualname: str, at: int) -> str:
        return file.pf.typed.spaces.get((qualname, at), file.pf.typed.space)

    def _read_types(self) -> None:
        whole: dict[tuple, Cls] = {}
        for file in self.files.values():
            facts, own = file.pf.typed, {}
            if facts.space:
                self.spaces.add(facts.space)
            self.spaces.update(facts.spaces.values())
            for d in file.pf.classes:
                space = self._space(file, d.qualname, d.start_line)
                key = (file.lang, space, d.qualname)
                cls = whole.get(key) if file.lang in PARTIAL else None
                if cls is None:
                    cls = Cls(d.name, d.qualname, space, file, d.decorators[0] if d.decorators else "")
                    self.classes[d.name].append(cls)
                    whole[key] = cls
                cls.parts.append((d, file))
                cls.bases += [(b, file) for b in d.bases]
                own.setdefault(d.qualname, cls)
            file.own = own
            for name, said in facts.typedefs.items():
                self.typedefs[name].append((said, file))
        for path in self.spaces:                                      # a.b.c: a, a.b, b, b.c …, as code may name it
            words = path.split(".")
            self.runs.update(".".join(words[i:j]) for i in range(len(words)) for j in range(i + 1, len(words) + 1))
        for file in self.files.values():
            for owner, name, chain in file.pf.typed.fields:
                cls = file.own.get(owner) if owner else None
                if cls is not None:
                    cls.fields.setdefault(name, (chain, file))
                elif not owner:
                    self.globals[name].append((chain, file))
        for file in self.files.values():
            for owner, base in file.pf.typed.bases_added:
                cls = file.own.get(owner) or self.find_class(owner, At(file))
                if isinstance(cls, Cls):
                    cls.bases.append((base, file))

    def _place_functions(self) -> None:
        for file in self.files.values():
            facts, renamed, kept = file.pf.typed, {}, []
            for d in file.pf.functions:
                owner, at = d.class_name or "", d.start_line
                space, cls = self._space(file, d.qualname, at), None
                low, high = facts.arity.get((d.qualname, at), (0, 99))
                if owner:
                    cls = file.own.get(owner)
                    if cls is None:
                        found = self.find_class(owner, At(file), space)
                        cls = found if isinstance(found, Cls) else None
                    if cls is None and file.lang == "cpp" and self._is_space(owner, space):
                        full = ".".join(p for p in (space, owner) if p)               # void ns::run() {}
                        d, old = replace(d, qualname=d.name, class_name=None, is_method=False), d.qualname
                        renamed[(old, at)] = d.qualname
                        owner, space = "", full if full in self.spaces else owner
                    elif cls is not None and cls.qual != owner and file.lang == "cpp":
                        d, old = replace(d, qualname=f"{cls.qual}.{d.name}", class_name=cls.qual), d.qualname
                        renamed[(old, at)] = d.qualname
                fn = Fn(d, file, cls, space, low, high)
                kept.append(fn)
                extended = next((m[10:] for m in d.decorators if m.startswith("extension:")), None)
                if extended is not None:                                 # C#: static R F(this T x)
                    self.extensions[d.name].append((split_type(extended)[0], fn))
                if cls is not None:
                    cls.methods.setdefault(d.name, []).append(fn)
                    if "extension" in d.decorators:
                        self.extensions[d.name].append((cls.name, fn))
                elif owner:                                              # an extension of a type from elsewhere
                    self.extensions[d.name].append((split_type(owner)[0].rpartition(".")[2], fn))
                else:
                    self.functions[d.name].append(fn)
            file.fns = kept
            if renamed:
                for call in file.pf.calls:
                    call.caller_qualname = _renamed(call.caller_qualname, call.line, renamed)
                facts.refs = [(_renamed(w, ln, renamed), c, ln) for w, c, ln in facts.refs]
                facts.uses = [(_renamed(w, ln, renamed), t, ln) for w, t, ln in facts.uses]
                facts.accesses = [(_renamed(w, ln, renamed), c, ln, how) for w, c, ln, how in facts.accesses]
                facts.stored = [(_renamed(w, ln, renamed), c, n, ln) for w, c, n, ln in facts.stored]
        # A method declared in its class and written elsewhere is one function: the written one.
        for group in self.classes.values():
            for cls in group:
                for name, fns in cls.methods.items():
                    written = [f for f in fns if "declared" not in f.d.decorators]
                    if written and len(written) < len(fns):
                        for gone in [f for f in fns if f not in written]:
                            like = [f for f in written if f.high == gone.high] or written
                            for one in like:                             # defaults are given in the declaration
                                one.low = min(one.low, gone.low)
                            for mark in ("virtual", "static"):
                                if mark in gone.d.decorators and mark not in like[0].d.decorators:
                                    like[0].d = replace(like[0].d, decorators=[*like[0].d.decorators, mark])
                            gone.file.fns.remove(gone)
                        cls.methods[name] = written
                    for one in cls.methods[name]:
                        self.methods[name].append(one)

    def _is_space(self, owner: str, space: str) -> bool:
        full = ".".join(p for p in (space, owner) if p)
        return full in self.runs or owner in self.runs

    def _give_ids(self) -> None:
        from ..indexer import _definition_ids
        modules = set(self.module_map.values())
        for file in self.files.values():
            file.pf.functions = [fn.d for fn in file.fns]
            by = {id(fn.d): fn for fn in file.fns}
            for kind, item, node_id, _ in _definition_ids(file.module, file.pf.classes, file.pf.functions, modules):
                if kind == "function":
                    by[id(item)].id = node_id
                else:
                    cls = file.own[item.qualname]
                    if cls.parts[0][0] is item:
                        cls.id = node_id
        for group in self.classes.values():
            for cls in group:
                cls.id = cls.id or f"{cls.file.module}.{cls.qual}"

    # -- fields and global variables (C and C++) -----------------------------------------

    def _fill_fields(self) -> None:
        """Which functions are stored in which field or variable: what a call through it runs."""
        self.holders: dict[str, list[Cls]] = defaultdict(list)            # field name → the types that have it
        self.held: dict[tuple, dict[int, Fn]] = defaultdict(dict)
        if self.family != "c":
            return
        for group in self.classes.values():
            for cls in group:
                for name in cls.fields:
                    self.holders[name].append(cls)
        for file in self.files.values():
            self.fills.update(file.pf.typed.fills)
            for name, said in file.pf.typed.renames.items():
                self.renames[name].add(said)
            for name, kept in file.pf.typed.globals_.items():
                if not kept or (kept == "static" and file.rel.endswith((".h", ".hpp", ".hh", ".inc"))):
                    self.variables[name].append(file)
        for file in self.files.values():
            own = {fn.d.qualname: fn.cls for fn in file.fns} if file.lang == "cpp" else {}
            for where, chain, name, _ in file.pf.typed.stored:
                if name.rpartition(".")[2] not in self.functions and name not in self.renames:
                    continue
                here = At(file, own.get(where))
                found = [f for f in self.plain(name, here, -1)[:1] if isinstance(f, Fn) and "macro" not in f.d.decorators]
                place = self.place(chain, here) if found else None
                if place is not None and place[2]:
                    self.held[(place[0], place[1])][id(found[0])] = found[0]

    def place(self, chain: tuple, at: At) -> Optional[tuple[str, str, bool]]:
        """(owner id, field name, whether that is certain) of what a chain ends in. The owner is
        a type, or for a variable outside functions its file's module; "" when unknown."""
        name = chain[-1].lstrip(".")
        if len(chain) == 1:
            if at.cls is not None and at.file.lang == "cpp":
                for one in [at.cls, *self.above(at.cls)]:
                    if name in one.fields:
                        return one.id, name, True
            if name in at.file.pf.typed.globals_ and at.file.pf.typed.globals_[name] != "extern":
                return at.file.module, name, True
            homes = [f for f in self.variables.get(name, ()) if f is not at.file]
            if len(homes) > 1:
                homes = [f for f in homes if not f.test] or homes
                near = max(_shared(f.rel, at.file.rel) for f in homes)
                homes = [f for f in homes if _shared(f.rel, at.file.rel) == near]
            declared = homes and (name in at.file.pf.typed.globals_ or any(
                name in f.pf.typed.globals_ for rel in self._includes(at.file) if (f := self.files.get(rel)) is not None))
            return (homes[0].module, name, len(homes) == 1) if declared else None
        now = self.value(chain[:-1], at)
        if isinstance(now, Cls):
            if name.startswith("#"):
                names = list(now.fields)
                return (now.id, names[int(name[1:])], True) if int(name[1:]) < len(names) else None
            if name == "*":
                return now.id, "*", True
            for one in [now, *self.above(now)]:
                if name in one.fields:
                    return one.id, name, True
            return None
        if isinstance(now, Space) or name[:1] in "#*" or not name:
            return None
        owners = self.holders.get(name, ())
        if now is OUTSIDE or isinstance(now, Raw):                     # of a type that is not here
            return None if now is OUTSIDE or at.file.lang == "cpp" or not owners else ("", name, False)
        if len(owners) == 1 and len(name) > 3:
            return owners[0].id, name, False
        return ("", name, False) if owners else None

    def through(self, chain: tuple, at: At) -> list[Fn]:
        """The functions a call through a field or variable may run: `dev->ops->open(…)`."""
        if self.family != "c":
            return []
        found = self.place((*chain[:-1], chain[-1].removesuffix("()")), at)
        return sorted(self.held.get(found[:2], {}).values(), key=lambda f: (f.file.test, f.id)) if found and found[0] else []

    def _field_uses(self, file: File, at) -> None:
        facts, seen, known = file.pf.typed, {}, {}
        for where, chain, line_, how in facts.accesses:
            here = at(where)
            key = (chain, id(here.cls))
            if key not in known:
                known[key] = self.place(chain, here)
            if known[key] is not None:
                owner, name, sure = known[key]
                if " " in how:                                         # handed to a call: perhaps a macro that writes it
                    how, called, place = how.split()
                    how = "w" if (called, int(place)) in self.fills else how
                seen[(owner, name, where, line_, how, sure)] = None
        facts.field_uses = list(seen)
        kinds = {}
        for owner, name, chain in facts.fields:
            cls = file.own.get(owner) if owner else None
            if (owner, name) in facts.field_lines and (cls is not None or facts.globals_.get(name, "extern") != "extern"):
                kinds.setdefault((cls.id if cls is not None else file.module, name), (facts.field_lines[(owner, name)], chain[0].lstrip(":?")))
        facts.field_defs = [(owner, name, line_, kind) for (owner, name), (line_, kind) in kinds.items()]

    # -- names ---------------------------------------------------------------------------

    def _includes(self, file: File) -> frozenset:
        """Every file a C file sees through its includes."""
        if file.seen is None:
            seen, queue = {file.rel}, [file]
            while queue and len(seen) < 3000:
                one = queue.pop()
                for path in one.pf.typed.includes:
                    found = self.included(path, one.rel)
                    if found is not None and found not in seen:
                        seen.add(found)
                        queue.append(self.files[found])
            file.seen = frozenset(seen)
        return file.seen

    def included(self, path: str, importer: str) -> Optional[str]:
        """The repository's file an `#include` names: beside the includer, else by the end of its path."""
        near = _normal(str(PurePosixPath(importer).parent / path))
        if near in self.files:
            return near
        path = _normal(path)
        found = [rel for rel in self._by_name.get(path.rpartition("/")[2], ()) if rel == path or rel.endswith("/" + path)]
        return max(found, key=lambda rel: (_shared(rel, importer), -len(rel)), default=None)

    def _imported(self, name: str, file: File) -> Optional[str]:
        """The full path an import gives *name*, crate-relative words made absolute."""
        path = file.pf.typed.aliases.get(name)
        if path is not None and self.family == "jvm":
            path = path.replace(".Companion", "")
        return self._absolute(path, file) if path is not None else None

    def _absolute(self, path: str, file: File) -> str:
        if self.family != "rust":
            return path
        words, here = path.split("."), file.pf.typed.space.split(".")
        if words[0] == "crate":
            return ".".join([here[0], *words[1:]])
        if words[0] == "self":
            return ".".join([*here, *words[1:]])
        while words and words[0] == "super":
            words, here = words[1:], here[:-1]
            if not words or words[0] != "super":
                return ".".join([*here, *words])
        return path

    def _fits(self, full: str, wanted: str) -> bool:
        """Does the path *wanted* (as written) name the thing whose full path is *full*?"""
        if full == wanted or full.endswith("." + wanted):
            return True
        if self.family == "rust":                                      # `pub use`: a shorter path than where it is written
            a, b = full.split("."), wanted.split(".")
            return a[-1] == b[-1] and a[0] == b[0] and b[0] in self.crates.values()
        if self.family == "c":                                         # inline and nested namespaces left out
            words = iter(full.split("."))
            return all(word in words for word in wanted.split("."))
        return False

    def _pick(self, found: list, name: str, at: At, space: str, language: str) -> Optional[list]:
        """The best of *found* (types or functions called *name*) as seen from *at*; None: someone else's."""
        file = at.file
        head, _, last = name.rpartition(".")
        full = lambda one: ".".join(p for p in (one.space, one.qual if isinstance(one, Cls) else one.d.qualname) if p)
        if head:
            first, _, rest = name.partition(".")
            path = self._imported(first, file)
            wanted = f"{path}.{rest}" if path else self._absolute(name, file)
            fitting = [one for one in found if self._fits(full(one), wanted) or (path and self._fits(full(one), name))]
            if not fitting and self.family in ("csharp", "ruby", "jvm", "php"):
                fitting = [one for one in found if self._fits(full(one), name)]
            found = [one for one in fitting if full(one) == wanted] or fitting
            if len(found) <= 1:
                return found or None
        else:
            path = self._imported(name, file)
            if path is not None:
                fitting = [one for one in found if self._fits(full(one), path)]
                if fitting:
                    found = [one for one in fitting if full(one) == path] or fitting
                elif self.family in ("jvm", "php") or (self.family == "rust" and path.partition(".")[0] not in self.crates.values()):
                    return None
        here = space or file.pf.typed.space
        if not head and path is None and self.family != "ruby":         # a type in a type needs its owner named, or being in it
            around_ = f"{at.cls.qual}." if at.cls is not None else ""
            found = [one for one in found if not isinstance(one, Cls) or "." not in one.qual or one.file.lang == "c" or
                     around_.startswith(one.qual.rpartition(".")[0] + ".")]
        enclosing = at.cls.qual if at.cls is not None else ""

        if self.family == "c":                                         # struct { … } zset; in a struct: known only there
            around_ = f"{at.cls.qual}." if at.cls is not None else ""
            found = [one for one in found if not isinstance(one, Cls) or "unnamed" not in one.parts[0][0].decorators
                     or (one.file is file and ("." not in one.qual or around_.startswith(one.qual.rpartition(".")[0] + ".")))
                     or (at.cls is not None and one.file is at.cls.file and around_.startswith(one.qual.rpartition(".")[0] + "."))]

        def rank(one) -> int:
            same_file = one.file is file
            qual = one.qual if isinstance(one, Cls) else one.d.qualname
            around = qual.rpartition(".")[0]
            if around and enclosing and (enclosing == around or enclosing.startswith(around + ".")) and one.space == here:
                return 0
            if same_file:
                return 1 if not around or head else 2
            if not head and path is not None:
                return 2
            if self.family == "c":
                seen = self._includes(file)
                if one.file.rel in seen:
                    return 3
                if one.file.test and not file.test:                    # a mock header the tests are built with
                    return 9
                if isinstance(one, Fn):
                    stem = one.file.rel.rpartition(".")[0]
                    if any(f"{stem}{e}" in seen for e in (".h", ".hh", ".hpp", ".hxx")):
                        return 4
                    if name in _LIBC:
                        return 9
                elif one.file.rel.endswith((".c", ".cc", ".cpp", ".cxx")):
                    # A type another source file keeps to itself: only when no typedef says what the name is.
                    return 9 if any(split_type(said)[0] != name for said, _ in self.typedefs.get(name, ())) else 7
                return 6
            if self.family == "ruby" and not head and around and name in _RUBY_CORE:
                return 9
            if one.space == here and (self.family != "rust" or head):
                return 3
            if any(one.space == u or full(one).startswith(u + ".") for u in map(lambda u: self._absolute(u, file), file.pf.typed.usings)):
                return 4
            if here.startswith(one.space + ".") and self.family == "csharp":
                return 5
            # Found by name alone. What a test file defines for itself is not seen from elsewhere.
            if one.file.test and (not file.test or (self.family == "ruby" and isinstance(one, Fn))):
                return 9
            return 6 if file.lang in WIDE or head else 9
        ranked = sorted(((rank(one), one) for one in found), key=lambda pair: pair[0])
        if not ranked or ranked[0][0] == 9:
            return None
        best = [one for r, one in ranked if r == ranked[0][0]]
        if ranked[0][0] >= 3 and len(best) > 1:
            closest = max(_shared(one.file.rel, file.rel) for one in best)
            best = [one for one in best if _shared(one.file.rel, file.rel) == closest]
        return None if ranked[0][0] == 7 and len(best) > 1 else best

    def find_class(self, name: str, at: At, space: str = "", depth: int = 0) -> object:
        """The type *name* means at *at*: a Cls, OUTSIDE, or None when nothing says."""
        key = (name, at.file.rel, at.cls.qual if at.cls else "", space)
        if key in self._found:
            return self._found[key]
        last = name.rpartition(".")[2]
        path = at.file.pf.typed.aliases.get(name)
        if path is not None and path.rpartition(".")[2] != last:          # import Foo as F
            last, wanted = path.rpartition(".")[2], path
        else:
            wanted = name
        found = [c for c in self.classes.get(last, ()) if FAMILY[c.file.lang] == self.family]
        best = self._pick(found, wanted, at, space, at.file.lang) if found else None
        answer: object = best[0] if best else None
        if answer is None and at.cls is not None and "." not in name and depth < 4:      # a type inside a base
            for base in self.above(at.cls):
                nested = next((c for c in found if c.qual == f"{base.qual}.{name}" and c.file is base.file), None)
                if nested is not None:
                    answer = nested
                    break
        self._found[key] = answer
        return answer

    def above(self, cls: Cls) -> list[Cls]:
        """A type's bases, nearest first."""
        if cls.order is None:
            cls.order = []                                             # while working it out, and in a cycle
            out, queue, seen = [], [cls], {id(cls)}
            while queue:
                one = queue.pop(0)
                for said, file in one.bases:
                    base = self.type_of(said, At(file, one if one.qual.count(".") else None))
                    if isinstance(base, Cls):
                        if id(base) not in seen:
                            seen.add(id(base))
                            out.append(base)
                            queue.append(base)
                    else:
                        cls.foreign = True
            cls.order = out
        return cls.order

    def type_of(self, said: str, at: At, depth: int = 0) -> object:
        """A type as written → Cls, Raw (not ours), or None (a type parameter, or unreadable)."""
        name, args = split_type(said)
        if not name:
            return None
        if name in _SELF:
            return at.cls
        if name in _SMART or name.rpartition(".")[2] in _SMART:
            held = self.type_of(args[0], at, depth + 1) if args and depth < 6 else None
            if isinstance(held, (Cls, Raw)):
                return held
        own = at.file.pf.typed.typedefs.get(name)                      # typedef SkipList<…> Table; beside another Table
        found = self.find_class(name, at)
        if isinstance(found, Cls) and (own is None or found.file is at.file or depth > 5):
            return found
        if depth < 6 and name.rpartition(".")[2] in self.typedefs:
            known = self.typedefs[name.rpartition(".")[2]]
            mine = [one for one in known if one[1] is at.file] or (
                [one for one in known if one[1].rel in self._includes(at.file)] if self.family == "c" else []) or known
            if len({one[0] for one in mine}) == 1 and split_type(mine[0][0])[0] != name:
                return self.type_of(mine[0][0], At(mine[0][1], at.cls), depth + 1)
        if _PARAMETER.match(name):
            return None
        return Raw(name.rpartition(".")[2], tuple(args), at)

    # -- members -------------------------------------------------------------------------

    @staticmethod
    def _taking(fns: list[Fn], count: int) -> list[Fn]:
        """Those that can take *count* arguments (all, if none can or the count is not known)."""
        return [f for f in fns if f.low <= count <= f.high] or fns if count >= 0 and len(fns) > 1 else fns

    def method(self, cls: Cls, name: str, count: int = -1, own: bool = True) -> Optional[Fn]:
        for one in ([cls] if own else []) + self.above(cls):
            fns = one.methods.get(name)
            if fns:
                fitting = self._taking(fns, count)
                if len(fns) > 1 or count < 0 or not (one.file.lang in OVERLOADS and not fitting[0].low <= count <= fitting[0].high):
                    return fitting[0]
                later = next((f for up in self.above(one) for f in up.methods.get(name, ()) if f.low <= count <= f.high), None)
                return later or fitting[0]
        return self.extension(name, [cls, *self.above(cls)])

    def extension(self, name: str, of) -> Optional[Fn]:
        known = self.extensions.get(name)
        if not known or name == "init":
            return None
        names = {one.name for one in of}
        exact = [fn for kind, fn in known if kind in names]
        if not exact and any(one.foreign for one in of):               # an extension of an interface from elsewhere
            exact = [fn for kind, fn in known if kind not in self.classes]
        return (exact or [fn for kind, fn in known if _PARAMETER.match(kind)] or [None])[0]

    def member(self, cls: Cls, name: str) -> object:
        """The value of a field."""
        for one in [cls, *self.above(cls)]:
            if name in one.fields:
                chain, file = one.fields[name]
                return self.value(chain, At(file, one))
            nested = next((c for c in self.classes.get(name, ()) if c.qual == f"{one.qual}.{name}" and c.file is one.file), None)
            if nested is not None:
                return nested
        if cls.kind == "enum":
            return cls
        return OUTSIDE if cls.foreign else None

    def result(self, fn: Fn, on: Optional[Cls] = None) -> object:
        """What a call of *fn* gives."""
        d = fn.d
        itself = on is not None and d.return_annotation and split_type(d.return_annotation)[0] in _SELF
        at = At(fn.file, on if itself else fn.cls)
        if "constructor" in d.decorators:
            return fn.cls
        if d.return_annotation:
            return self.type_of(d.return_annotation, at)
        chain = fn.file.pf.typed.returns.get((d.qualname, d.start_line))
        if chain is None or id(fn) in self._busy:
            return None
        self._busy.add(id(fn))
        try:
            return self.value(chain, at)
        finally:
            self._busy.discard(id(fn))

    # -- values --------------------------------------------------------------------------

    def value(self, chain: tuple, at: At) -> object:
        """What a chain's value is: Cls, Raw, Space, Above, OUTSIDE, or None when unknown."""
        key = (chain, at.file.rel, id(at.cls))
        if key in self._busy or len(self._busy) > 60:
            return None
        self._busy.add(key)
        try:
            now = self.first(chain[0], at)
            for step in chain[1:]:
                if now is None or now is OUTSIDE:
                    return now
                now = self.step(now, step, at)
            return now
        finally:
            self._busy.discard(key)

    def first(self, word: str, at: At) -> object:
        if word == "?":
            return None
        if word == "!":
            return OUTSIDE
        if word.startswith(":"):
            return self.type_of(word[1:], at)
        if word == "this":
            return at.cls
        if word == "super":
            return Above(at.cls) if at.cls is not None else None
        if word.endswith("()"):
            targets = self.plain(word[:-2], at, -1)
            if not targets and word in ("apply()", "also()") and at.file.lang == "kotlin":
                return at.cls
            if not targets and word[:1].isupper() and self.family != "c":
                return OUTSIDE                                         # Buffer(): someone else's type
            if not targets and at.cls is not None and at.file.lang == "ruby":
                return self.member(at.cls, word[:-2])                  # attr_reader
            return self._given(targets, at.cls)
        lang = at.file.lang
        if at.cls is not None and lang in IMPLICIT:
            for around in self._around(at.cls):
                for one in [around, *self.above(around)]:
                    if word in one.fields:
                        return self.member(one, word)
        here = [chain for chain, file in self.globals.get(word, ()) if file is at.file]
        if here:
            return self.value(here[0], At(at.file))
        found = self.find_class(word, at)
        if isinstance(found, Cls):
            return found
        if self.family == "c" and word in self.globals:
            known = self.globals[word]
            said = {chain for chain, _ in known if chain[0] != "?"}
            if len(said) == 1:
                chain = said.pop()
                return self.value(chain, At(next(f for c, f in known if c == chain)))
        path = at.file.pf.typed.aliases.get(word)
        if path is not None:
            path = self._absolute(path, at.file)
            if path in self.runs:
                return Space(path)
            return OUTSIDE
        if word in ("crate", "self") and self.family == "rust":
            return Space(self._absolute(word, at.file))
        if word in self.runs:
            return Space(word)
        if word in self.typedefs:
            return self.type_of(word, at)
        # Types start with a capital: `Math.max()` is not this repository's. (C's names say nothing.)
        return OUTSIDE if word[:1].isupper() and self.family != "c" else \
            OUTSIDE if word in ("std", "core", "alloc", "java", "javax", "kotlin", "System") else None

    def _given(self, targets: list, on: Optional[Cls]) -> object:
        """What a call that reaches *targets* gives: a type that was made, or what the function returns."""
        return (self.result(targets[0], on) if isinstance(targets[0], Fn) else targets[0]) if targets else None

    def _around(self, cls: Cls) -> list[Cls]:
        """A type and those it is written in."""
        out, qual = [cls], cls.qual
        while "." in qual:
            qual = qual.rpartition(".")[0]
            out += [c for c in self.classes.get(qual.rpartition(".")[2], ()) if c.qual == qual and c.file is cls.file][:1]
        return out

    def step(self, now: object, step: str, at: At, count: int = -1) -> object:
        """One step on: `.field`, `.method()`, `[]`, `~`."""
        if isinstance(now, Raw):
            return self._raw_step(now, step)
        if step == "~":
            return now
        if step == "[]":
            if isinstance(now, Cls) and now.file.lang in ("cpp", "csharp", "rust", "kotlin", "swift"):
                fn = self.method(now, {"cpp": "operator[]", "rust": "index", "kotlin": "get"}.get(now.file.lang, "?"))
                return self.result(fn) if fn is not None else now if now.file.lang == "cpp" else None       # p[1]
            return now if isinstance(now, Cls) and self.family == "c" else None
        name = step[1:].removesuffix("()")
        if step.endswith("()"):
            targets = self.on(now, name, at, count)
            if targets and isinstance(targets[0], Fn):
                return self.result(targets[0], now if isinstance(now, Cls) else None)
            if targets:
                return targets[0]
            if at.file.lang == "kotlin" and name in ("apply", "also", "takeIf", "takeUnless"):
                return now
            if isinstance(now, Cls):
                held = self.member(now, name)                          # an accessor, a stored closure
                return now if held is None and name in _PASSES else held
            return None
        if isinstance(now, Cls):
            held = self.member(now, name)
            if held is None and now.file.lang in ("ruby", "kotlin", "swift", "csharp"):
                fn = self.method(now, name)
                return self.result(fn, now) if fn is not None else None
            if held is None and now.file.lang == "kotlin" or now.file.lang == "java":
                fn = self.method(now, "get" + name[:1].upper() + name[1:])
                return self.result(fn, now) if fn is not None else held
            return held
        if isinstance(now, Above):
            return self.member(now.cls, name)
        if isinstance(now, Space):
            full = f"{now.path}.{name}"
            found = self.find_class(full, At(at.file))
            if isinstance(found, Cls):
                return found
            return Space(full) if full in self.runs else None
        return None

    def _raw_step(self, now: Raw, step: str) -> object:
        name = step[1:].removesuffix("()")
        inner = lambda i: self.type_of(now.args[i], now.at) if now.args else None
        if step == "~":
            return inner(0) if now.name in _WRAPS else now
        if step == "[]":
            return inner(-1) if now.args and now.name not in _WRAPS else inner(0) if now.args else None
        fn = self.extension(name, ()) or next((f for kind, f in self.extensions.get(name, ()) if kind == now.name and name != "init"), None)
        if fn is not None:
            return self.result(fn)
        if now.name == "pair" and name in ("first", "second") and len(now.args) == 2:
            return inner(name == "second")
        if now.name in _WRAPS and now.args:
            return inner(0) if name in _PASSES else None if step.endswith("()") else OUTSIDE
        if now.args:
            if name in _SAME or (name in _PASSES and name not in _ELEMENT):
                return now
            if name in _ELEMENT:
                return inner(-1)
            return None                                                # list.map(…): what comes out is not known
        return OUTSIDE

    # -- calls ---------------------------------------------------------------------------

    def making(self, cls: Cls, count: int) -> list:
        """A type being made: the type, and the constructor that runs."""
        name = _CONSTRUCTORS.get(cls.file.lang, cls.name)
        fns = [f for f in cls.methods.get(name, ()) if "constructor" in f.d.decorators or cls.file.lang in ("cpp", "php", "ruby")]
        if not fns and cls.file.lang in ("php", "ruby", "swift"):
            fn = self.method(cls, name)
            fns = [fn] if fn is not None else []
        return [cls, *self._taking(fns, count)[:1]]

    def plain(self, name: str, at: At, count: int) -> list:
        """`f(…)`: a method of the type around it, a function, or a type being made."""
        lang, unfit = at.file.lang, None
        if name.startswith("::"):
            name = name[2:]
        elif at.cls is not None and lang in IMPLICIT:
            for around in self._around(at.cls):
                fn = self.method(around, name, count)
                if fn is not None and not (lang == "cpp" and name == around.name):
                    if lang not in OVERLOADS or count < 0 or fn.low <= count <= fn.high:
                        return [fn]
                    unfit = unfit or ([fn] if name not in _LIBC else None)
        found = [f for f in self.functions.get(name, ()) if "static" not in f.d.decorators or f.file is at.file or ".h" in f.file.rel[-4:]
                 or f.file.rel in (self._includes(at.file) if self.family == "c" else ())]
        alias = at.file.pf.typed.aliases.get(name)
        if alias is not None and alias.rpartition(".")[2] != name:
            found = self.functions.get(alias.rpartition(".")[2], [])
        if found:
            best = self._pick(found, name, at, at.cls.space if at.cls else "", lang)
            if best:
                best = self._taking(best, count)
                return best if self.family == "c" and len({f.file.rel for f in best}) == len(best) else best[:1]
        if alias is not None and self.family == "jvm":                 # import static a.Util.join
            owner, _, last = alias.replace(".Companion", "").rpartition(".")
            cls = self.find_class(owner, At(at.file))
            fn = self.method(cls, last, count) if isinstance(cls, Cls) else None
            if fn is not None:
                return [fn]
        if self.family == "jvm":
            for path in at.file.pf.typed.usings:
                cls = self.find_class(path, At(at.file)) if path.rpartition(".")[2][:1].isupper() else None
                fn = self.method(cls, name, count) if isinstance(cls, Cls) else None
                if fn is not None:
                    return [fn]
        if lang == "ruby" and name == "new" and at.cls is not None:
            return self.making(at.cls, count)
        if lang in CALLS_TYPES or lang == "rust":
            cls = self.type_of(name, at) if name not in _SELF else at.cls
            if isinstance(cls, Cls):
                return self.making(cls, count)
        said = self.renames.get(name) if self.family == "c" and not unfit else None
        if said and len(said) == 1 and next(iter(said)) not in self.renames:           # #define zfree je_free
            return self.plain(next(iter(said)), at, count)
        return unfit or []

    def on(self, now: object, name: str, at: At, count: int) -> list:
        """`x.name(…)`, *now* being what x is."""
        if isinstance(now, Cls):
            fn = self.method(now, name, count)
            if fn is None and name in ("new", "init") and now.file.lang in ("ruby", "swift"):
                return self.making(now, count)
            if fn is None:                                             # a nested type being made: Outer.Inner(…)
                nested = self.member(now, name) if name[:1].isupper() else None
                return self.making(nested, count) if isinstance(nested, Cls) else []
            return [fn]
        if isinstance(now, Above):
            fn = self.method(now.cls, name, count, own=False)
            return [fn] if fn is not None else []
        if isinstance(now, Raw):
            fn = self.extension(name, ()) or next((f for kind, f in self.extensions.get(name, ()) if kind == now.name), None)
            return [fn] if fn is not None else []
        if isinstance(now, Space):
            full = f"{now.path}.{name}"
            found = [f for f in self.functions.get(name, ()) if self._fits(".".join(p for p in (f.space, name) if p), full)]
            if found:
                return self._taking(sorted(found, key=lambda f: -_shared(f.file.rel, at.file.rel)), count)[:1]
            cls = self.find_class(full, At(at.file))
            return self.making(cls, count) if isinstance(cls, Cls) else []
        return []

    def only(self, name: str, count: int) -> Optional[Fn]:
        """The one type's method of that name (or the one all the others override)."""
        if name in _COMMON or len(name) < 4:
            return None
        found = [f for f in self.methods.get(name, ()) if count < 0 or f.low <= count <= f.high]
        owners = list({id(f.cls): f.cls for f in found}.values())
        if len(owners) == 1:
            return found[0]
        for owner in owners if 1 < len(owners) <= 40 else ():
            if all(one is owner or owner in self.above(one) for one in owners):
                return next(f for f in found if f.cls is owner)
        return None

    def called(self, chain: tuple, at: At, count: int) -> tuple[list, bool]:
        """(what a call reaches, whether that is a guess). Overloads taking as many arguments
        differ only by types, which are not compared: all of them, as guesses."""
        targets, guess = self._called(chain, at, count)
        if targets and isinstance(last := targets[-1], Fn) and last.file.lang in OVERLOADS and count >= 0:
            group = last.cls.methods.get(last.name, ()) if last.cls is not None else self.functions.get(last.name, ())
            alike = [f for f in group if f is not last and f.low <= count <= f.high and f.space == last.space]
            if alike and last.low <= count <= last.high:
                return [*targets, *alike[:3]], True
        return targets, guess

    def _called(self, chain: tuple, at: At, count: int) -> tuple[list, bool]:
        last = chain[-1]
        if len(chain) == 1:
            if last.startswith("new "):
                cls = self.type_of(last[4:], at)
                return (self.making(cls, count) if isinstance(cls, Cls) else []), False
            if last.startswith("="):                                   # C++: field(…) or Base(…) before the body
                name = last[1:-2]
                held = self.member(at.cls, name) if at.cls is not None and name in at.cls.fields else self.type_of(name, at)
                chain_ = at.cls.fields.get(name, ((":",),))[0][0] if at.cls is not None else ""
                if "*" in chain_ or "_ptr" in chain_ or "&" in chain_:
                    return [], False                                   # a pointer is stored, nothing is made
                return (self.making(held, count) if isinstance(held, Cls) else []), False
            if last in ("super()", "this()"):
                cls = at.cls if last == "this()" else next(iter(self.above(at.cls)), None) if at.cls is not None else None
                made = self.making(cls, count) if cls is not None else []
                return made[1:], False
            if self.family == "c" and (held := self.through(chain, at)):
                return held[:MANY_HELD], len(held) > 1
            if last.endswith("!()"):
                found = [f for f in self.functions.get(last[:-3], ()) if "macro" in f.d.decorators]
                return found[:1], False
            targets = self.plain(last[:-2], at, count)
            return targets, len(targets) > 1 and all(isinstance(t, Fn) for t in targets)
        now = self.value(chain[:-1], at)
        name = last[1:-2]
        if now is OUTSIDE:                                             # "x".shout(): only an extension can be ours
            found = [fn for kind, fn in self.extensions.get(name, ()) if kind not in self.classes and name != "init"]
            return found[:4], len(found) > 1
        targets = self.on(now, name, at, count)
        if not targets and self.family == "c" and (held := self.through(chain, at)):
            return held[:MANY_HELD], len(held) > 1
        if not targets and isinstance(now, Cls) and (fn := self.under(now, name, count)) is not None:
            return [fn], True
        if targets or isinstance(now, (Cls, Above, Raw, Space)):
            return targets, False
        fn = self.only(name, count)
        return ([fn], True) if fn is not None and (at.file.test or not fn.file.test) else ([], False)

    def under(self, cls: Cls, name: str, count: int) -> Optional[Fn]:
        """A method the type itself lacks: its one subtype's, or for a trait, its one user's."""
        if self._below is None:
            self._below = defaultdict(list)
            for group in self.classes.values():
                for one in group:
                    for base in self.above(one):
                        self._below[id(base)].append(one)
        found = {id(fn): fn for one in self._below[id(cls)][:200] if (fn := self.method(one, name, count)) is not None and fn.cls is not None}
        return next(iter(found.values())) if len(found) == 1 else None

    # -- writing it down -----------------------------------------------------------------

    def rewrite(self, file: File) -> None:
        pf, facts = file.pf, file.pf.typed
        owner_of = {fn.d.qualname: fn.cls or self._fixture(fn) for fn in file.fns}
        space_of = {fn.d.qualname: fn.space for fn in file.fns}
        where: dict[str, At] = {}

        def at(qualname: str) -> At:
            if qualname not in where:
                where[qualname] = At(file, owner_of.get(qualname) or file.own.get(qualname))
            return where[qualname]

        extra: list[CallEdge] = []
        for call in pf.calls:
            count = facts.arguments.get((call.line, call.column, call.callee_expr), -1)
            targets, guess = self.called(call.chain, at(call.caller_qualname), count) if call.chain else ([], False)
            targets = targets[:MANY_HELD if self.family == "c" else 5]
            if not targets:
                continue
            call.to, call.guess = targets[0].id, guess and isinstance(targets[0], Fn)      # the type made is certain
            extra += [replace(call, to=one.id, guess=guess) for one in targets[1:]]
        pf.calls = [call for call in pf.calls if call.chain and call.chain[0] != "=" or call.to] + extra
        links: dict[tuple, tuple] = {}

        def link(src: str, dst: str, kind: str, line_: int, detail: str = "") -> None:
            if dst and src != dst:
                links.setdefault((src, dst, kind, detail), (src, dst, kind, line_, detail))

        for qualname, chain, line_ in facts.refs:
            here = at(qualname)
            if len(chain) == 1:
                if here.cls is not None and any(chain[0] in one.fields for one in [here.cls, *self.above(here.cls)]):
                    continue
                found = self.plain(chain[0], here, -1)
                found = [f for f in found[:1] if isinstance(f, Fn) and "macro" not in f.d.decorators]
            else:
                now = self.value(chain[:-1], here)
                found = [f for f in self.on(now, chain[-1][1:], here, -1)[:1]] if isinstance(now, (Cls, Space)) else []
            for one in found:
                link(qualname, one.id, "REFERS", line_)
        for qualname, said, line_ in facts.uses:
            for cls in self.types_in(said, at(qualname)):
                link(qualname, cls.id, "REFERS", line_)
        for fn in file.fns:
            here = At(file, fn.cls)
            for name, said in fn.d.param_types.items():
                for cls in self.types_in(said, here):
                    link(f"{fn.d.qualname}\0{fn.d.start_line}", cls.id, "ACCEPTS", fn.d.start_line, name)
            for cls in self.types_in(fn.d.return_annotation or "", here):
                link(f"{fn.d.qualname}\0{fn.d.start_line}", cls.id, "RETURNS", fn.d.start_line)
            if fn.cls is not None and fn.id.rpartition(".")[0] != fn.cls.id:
                facts.owners[fn.id] = fn.cls.id
        facts.links = list(links.values())
        if self.family == "c":
            self._field_uses(file, at)
        for d in pf.classes:
            cls = file.own[d.qualname]
            bases = cls.bases if cls.parts[0][0] is d else [(b, file) for b in d.bases]
            said = []
            for text_, from_ in bases:
                found = self.type_of(text_, At(from_, cls if "." in cls.qual else None))
                said.append(found.id if isinstance(found, Cls) and found is not cls else split_type(text_)[0] or text_)
            d.bases = list(dict.fromkeys(said))
        self._imports(file)

    def _fixture(self, fn: Fn) -> Optional[Cls]:
        """TEST_F(DBTest, Reopens) is a method of a type made from DBTest."""
        if not {"TEST_F", "TEST_P", "TYPED_TEST"} & set(fn.d.decorators):
            return None
        words = fn.d.name.split("_")
        for n in range(1, len(words)):
            cls = self.find_class("_".join(words[:n]), At(fn.file), fn.space)
            if isinstance(cls, Cls):
                return cls
        return None

    def types_in(self, said: str, at: At) -> list[Cls]:
        out = []
        for name in _NAME.findall(_QUALIFIERS.sub(" ", said.replace("::", ".").replace("\\", ".")))[:8] if said else ():
            if name.rpartition(".")[2] in self.classes or name in at.file.pf.typed.aliases or name in self.typedefs:
                found = self.type_of(name, at)
                if isinstance(found, Cls) and found not in out:
                    out.append(found)
        return out

    def _imports(self, file: File) -> None:
        """Import targets that are the repository's own become module ids."""
        kept = []
        for one in file.pf.imports:
            if self.family == "c":
                found = self.included(one.module, file.rel)
                one.module = self.module_map[found] if found is not None else one.module
            elif self.family == "ruby":
                path = one.module if one.module.endswith(".rb") else one.module + ".rb"
                found = self.included(path, file.rel)
                one.module = self.module_map[found] if found is not None else one.module
            elif self.family != "swift":
                path = self._absolute(one.module, file)
                cls = self.find_class(path, At(file)) if "." in path else None
                if cls is None and self.family == "jvm" and path.count(".") > 1:     # import static a.Util.join
                    cls = self.find_class(path.rpartition(".")[0], At(file))
                if isinstance(cls, Cls):
                    one.module, one.imported_name = cls.file.module, cls.name
                else:
                    name = path.rpartition(".")[2]
                    fn = next((f for f in self.functions.get(name, ()) if "." in path and self._fits(
                        ".".join(p for p in (f.space, name) if p), path)), None)
                    module = next((f for f in self.files.values() if f.pf.typed.space == path), None) if self.family == "rust" else None
                    if fn is not None:
                        one.module, one.imported_name = fn.file.module, name
                    elif module is not None:
                        one.module = module.module
                    elif path in self.spaces:
                        continue                                       # a whole package: its types say which files
            if one.module != file.module:
                kept.append(one)
        file.pf.imports = kept


def _renamed(where: str, line_: int, renamed: dict[tuple[str, int], str]) -> str:
    for (old, start), new in renamed.items():
        if old == where and start <= line_:
            return new
    return where


def _normal(path: str) -> str:
    parts: list[str] = []
    for part in path.replace("\\", "/").split("/"):
        if part == ".." and parts:
            parts.pop()
        elif part not in ("", ".", ".."):
            parts.append(part)
    return "/".join(parts)


def _shared(a: str, b: str) -> int:
    """How many folders two paths have in common, from the top; tests are kept apart from code."""
    count = 0
    for x, y in zip(a.split("/")[:-1], b.split("/")[:-1]):
        if x != y:
            break
        count += 1
    return count


_kept: dict[str, tuple[tuple, bytes]] = {}                 # declarations of unchanged files, for the next update


def _declarations(path: Path, rel: str) -> Optional[ParsedFile]:
    """An unchanged file's declarations. Kept between updates in a long-running server."""
    import pickle

    from ..parse import read_declarations
    try:
        stat = os.stat(path)
        stamp, key = (stat.st_mtime_ns, stat.st_size), str(path)
        if key in _kept and _kept[key][0] == stamp:
            return pickle.loads(_kept[key][1])
        pf = read_declarations(path.read_bytes(), rel)
    except (OSError, ValueError):
        return None
    if len(_kept) > 30_000:
        _kept.clear()
    _kept[key] = (stamp, pickle.dumps(pf, protocol=pickle.HIGHEST_PROTOCOL))
    return pf


class TypedAdapter:
    supports_runtime_trace = False

    def __init__(self, name: str, module: str):
        self.name, self.extensions, self.family, self._module = name, EXTENSIONS[name], FAMILY[name], module
        self._cpp = None

    def grammar(self, extension: str):
        import importlib
        try:
            grammar = importlib.import_module(self._module)
        except ImportError:
            return None
        from tree_sitter import Language
        return Language(grammar.language_php() if self.name == "php" else grammar.language())

    def _reading(self, path: str, content: bytes, parser):
        """(language, parser): a .h file is C++ when it reads like it."""
        if self.name == "c" and str(path).endswith(".h"):
            from ..parse.typed import looks_like_cpp
            if looks_like_cpp(content):
                if self._cpp is None:
                    from tree_sitter import Parser
                    grammar = TypedAdapter("cpp", "tree_sitter_cpp").grammar(".cpp")
                    self._cpp = Parser(grammar) if grammar is not None else False
                if self._cpp:
                    return "cpp", self._cpp
        if parser is None:
            from tree_sitter import Parser
            parser = Parser(self.grammar(self.extensions[0]))
        return self.name, parser

    def parser_for(self, path, content: bytes, parser):
        return self._reading(path, content, parser)[1]

    def parse_file(self, path, content: bytes, parser=None, bodies: bool = True) -> ParsedFile:
        from ..parse.typed import parse_typed
        language, parser = self._reading(path, content, parser)
        return parse_typed(content, str(path), parser, language, bodies)

    def resolve_imports(self, files: list[ParsedFile], module_map: dict[str, str], repo_root: Path) -> None:
        for family in sorted({FAMILY[pf.language] for pf in files}):
            mine = [pf for pf in files if FAMILY[pf.language] == family and pf.typed is not None]
            resolver = Resolver(repo_root, mine, module_map, family)
            for pf in mine:
                if pf.file_path in resolver.files:
                    resolver.rewrite(resolver.files[pf.file_path])

    def recorder(self):
        return None

    def also_reread(self, store, parsed: list[ParsedFile], touched: set[str], current, module_map: dict[str, str]) -> set[str]:
        """Every file of the language again, when a touched one now declares something else.
        Which function a call reaches rests on declarations anywhere; a body edit changes none."""
        mine = sorted(rel for rel in touched if rel.endswith(self.extensions))
        if not mine:
            return set()
        before = {row["path"]: row["value"] for i in range(0, len(mine), 400) for row in store.conn.execute(
            f"SELECT path, value FROM value_facts WHERE name = '@digest' AND path IN ({','.join('?' * len(mine[i:i + 400]))})",
            mine[i:i + 400])}
        now = {pf.file_path: pf.typed.digest for pf in parsed if pf.typed is not None}
        if all(rel in now and now[rel] in (before.get(rel) or "") for rel in mine):
            return set()
        family = tuple(e for lang, group in EXTENSIONS.items() if FAMILY[lang] == self.family for e in group)
        return {rel for rel in current if rel.endswith(family)} - set(touched)


def typed_adapters() -> list[TypedAdapter]:
    return [TypedAdapter(name, f"tree_sitter_{module}") for name, module in (
        ("c", "c"), ("cpp", "cpp"), ("java", "java"), ("csharp", "c_sharp"), ("rust", "rust"), ("php", "php"), ("ruby", "ruby"),
        ("kotlin", "kotlin"), ("swift", "swift"))]
