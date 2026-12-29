"""C, C++, Java, C#, Rust, PHP, Ruby, Kotlin and Swift: what a call reaches, across files
(languages/typed.py), and that an update gives the map a fresh build gives."""
from __future__ import annotations

import pytest

from repo_insight.indexer import index_repository
from repo_insight.parse import first_syntax_error, language_of
from repo_insight.store import GraphStore


@pytest.fixture
def build(tmp_path):
    stores = []

    def make(files, name="r"):
        root = tmp_path / name
        for path, text in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text)
        store = GraphStore.open(root)
        stores.append(store)
        assert not index_repository(root, store).parse_errors
        return root, store
    yield make
    for store in stores:
        store.close()


def links(store, kind="CALLS", certain=None):
    return {(r["src"], r["dst"]) for r in store.conn.execute("SELECT * FROM edges WHERE kind = ? AND external = 0", (kind,))
            if certain is None or bool(r["resolved"]) == certain}


def outside(store):
    return {r["dst"] for r in store.conn.execute("SELECT dst FROM edges WHERE kind = 'CALLS' AND external = 1")}


def marked_tests(store):
    return {r["id"] for r in store.conn.execute("SELECT id FROM nodes WHERE kind = 'function' AND is_test = 1")}


def test_c_follows_includes_statics_macros_and_tables(build):
    _, store = build({
        "s.h": "typedef struct client { int fd; } client;\nvoid getCmd(client *c);\nstatic inline int inl(int x) { return x; }\n"
               "#define MIN(a,b) pick(a,b)\n",
        "get.c": '#include "s.h"\nstatic void helper(client *c) {}\n'
                 'void getCmd(client *c) { helper(c); inl(1); MIN(1,2); printf("x"); }\n',
        "set.c": '#include "s.h"\nstatic void helper(client *c) {}\nstatic UNUSED void setCmd(client *c) { helper(c); getCmd(c); }\n'
                 'struct cmd table[] = {{"get", getCmd}, {"set", setCmd}};\nint pick(int a, int b) { return a; }\n'
                 'void reg(void) { on_event(setCmd); }\n'})
    calls = links(store)
    assert {("get.getCmd", "get.helper"), ("get.getCmd", "s.inl"), ("get.getCmd", "s.MIN"), ("s.MIN", "set.pick"),
            ("set.setCmd", "set.helper"), ("set.setCmd", "get.getCmd")} <= calls
    assert ("set.setCmd", "get.helper") not in calls and "printf" in outside(store)
    assert {("set.reg", "set.setCmd"), ("set", "get.getCmd")} <= links(store, "REFERS")
    assert ("get", "s") in links(store, "IMPORTS")


def test_c_library_names_are_not_a_repositorys_own_copy(build):
    _, store = build({"deps/alloc.c": "void free(void *p) {}\n", "src/a.c": "#include <stdlib.h>\nvoid f(void *p) { free(p); }\n"})
    assert not links(store) and outside(store) == {"free"}


CPP = {
    "a/b.h": "#pragma once\nstruct Repo { int find(int); void go(); };\nint util(int a, int b = 2);\n",
    "a/b.cpp": '#include "b.h"\nint Repo::find(int x) { go(); return util(x); }\nvoid Repo::go() {}\nint util(int a, int b) { return a; }\n',
    "m/x.hpp": '#include "a/b.h"\nnamespace n {\nclass Base { public: virtual ~Base(); virtual int run(int) = 0; int stay() { return run(1); } };\n'
               "class EXPORT_API A : public Base {\n public:\n  explicit A(Repo* r);\n  int run(int) override;\n  static A* mk();\n"
               "  std::unique_ptr<Repo> q;\n  std::vector<Repo> v;\n  Repo* r_ GUARDED_BY(mu_);\n};\n}\n",
    "m/x.cc": '#include "x.hpp"\nnamespace n {\nA::A(Repo* r) : r_(r) {}\n'
              "int A::run(int k) {\n  r_->find(1);\n  q->go();\n  for (auto& e : v) e.go();\n  std::move(k);\n  return stay();\n}\n"
              "A* A::mk() { return new A(nullptr); }\nvoid boot() { auto z = A::mk(); z->run(3); }\n}\n",
    "t/x_test.cc": '#include "m/x.hpp"\nTEST(XTest, Runs) { n::A a(0); EXPECT_EQ(a.run(1), 2); }\n',
}


def test_cpp_ties_bodies_to_their_class_and_follows_values(build):
    _, store = build(CPP)
    calls = links(store)
    assert {("a.b.Repo.find", "a.b.Repo.go"), ("a.b.Repo.find", "a.b.util"), ("m.x.A.run", "a.b.Repo.find"), ("m.x.A.run", "a.b.Repo.go"),
            ("m.x.A.run", "m.x_hpp.Base.stay"), ("m.x.boot", "m.x.A.run"), ("m.x.A.mk", "m.x.A.A"),
            ("t.x_test.XTest_Runs", "m.x.A.run")} <= calls
    assert ("m.x_hpp.A", "m.x_hpp.Base") in links(store, "INHERITS")
    assert ("m.x_hpp.Base.run", "m.x.A.run") in links(store, "DISPATCHES")
    assert marked_tests(store) == {"t.x_test.XTest_Runs"} and "std.move" in outside(store)


def test_cpp_namespaces_opened_by_a_macro(build):
    _, store = build({"core.h": "#define LIB_BEGIN_NAMESPACE namespace lib { inline namespace v1 {\n#define LIB_END_NAMESPACE }}\n",
                      "fmt.h": '#include "core.h"\nLIB_BEGIN_NAMESPACE\ninline int show(int x) { return x; }\nLIB_END_NAMESPACE\n',
                      "main.cc": '#include "fmt.h"\nint main() { return lib::show(1); }\n'})
    assert ("main.main", "fmt.show") in links(store)


def test_a_header_is_read_as_the_language_it_is_in(build):
    assert language_of("a.h") == "c"
    assert first_syntax_error(b"class A {\n public:\n  int f();\n};\n", "a.h") is None


def test_overloads_with_as_many_arguments_are_all_linked_as_guesses(build):
    _, store = build({"A.java": "class A {\n  void put(int x) {}\n  void put(String s) {}\n  void put(int a, int b) {}\n"
                                "  void go() { put(1); }\n  void two() { put(1, 2); }\n}\n"})
    assert links(store, certain=False) == {("A.A.go", "A.A.put"), ("A.A.go", "A.A.put~2")}
    assert links(store, certain=True) == {("A.A.two", "A.A.put~3")}


def test_java_imports_fields_generics_and_nested_types(build):
    _, store = build({
        "a/b/A.java": "package a.b;\nimport a.c.Repo;\nimport static a.c.Util.join;\npublic class A extends Base implements Job {\n"
                      "  private final Repo r = new Repo();\n  private List<Repo> rs;\n  static A mk() { return new A(); }\n"
                      "  public void run() { r.find(1).go(); mk().run(); join(1); help(); for (Repo i : rs) i.find(3); Math.max(1, 2); }\n}\n",
        "a/b/Base.java": "package a.b;\npublic abstract class Base { protected void help() {} }\ninterface Job { void run(); }\n",
        "a/c/Repo.java": "package a.c;\npublic class Repo {\n  public Foo find(int x) { return null; }\n  public static class Foo { public void go() {} }\n}\n",
        "a/c/Util.java": "package a.c;\npublic class Util { public static int join(int x) { return x; } }\n",
        "z/Foo.java": "package z;\npublic class Foo { public void go() {} }\n",
        "a/b/ATest.java": "package a.b;\nclass ATest { @Test void works() { new A().run(); } }\n"})
    calls = links(store)
    assert {("a.b.A.A.run", d) for d in ("a.c.Repo.Repo.find", "a.c.Repo.Repo.Foo.go", "a.b.A.A.mk", "a.b.A.A.run", "a.c.Util.Util.join",
                                         "a.b.Base.Base.help")} - {("a.b.A.A.run", "a.b.A.A.run")} <= calls
    assert ("a.b.A.A.run", "z.Foo.Foo.go") not in calls and "Math.max" in outside(store)
    assert ("a.b.Base.Job.run", "a.b.A.A.run") in links(store, "DISPATCHES") and marked_tests(store) == {"a.b.ATest.ATest.works"}


def test_kotlin_and_java_call_each_other(build):
    _, store = build({
        "a/A.kt": "package a\n\nimport b.Repo\nimport b.shout\n\nclass A(private val r: Repo) : Base() {\n  val q by lazy { Repo() }\n"
                  "  companion object {\n    fun mk(): A = A(Repo())\n  }\n  fun run() {\n    val y = r.find(1)\n    y?.go()\n    q.find(2)\n"
                  '    help()\n    "x".shout()\n  }\n}\n\nfun top() {\n  A.mk().run()\n}\n',
        "a/Base.java": "package a;\npublic class Base { public void help() {} }\n",
        "b/R.kt": "package b\n\nclass Repo {\n  fun find(x: Int): Foo? = null\n}\n\nclass Foo {\n  fun go() {\n  }\n}\n\nfun String.shout(): String = this\n"})
    assert {("a.A.A.run", d) for d in ("b.R.Repo.find", "b.R.Foo.go", "a.Base.Base.help", "b.R.shout")} | {
        ("a.A.top", "a.A.A.run"), ("a.A.top", "a.A.A.mk")} <= {(s, d.replace("b.R.String.shout", "b.R.shout")) for s, d in links(store)}


def test_csharp_partial_types_tasks_and_extensions(build):
    _, store = build({
        "A.cs": "using N.Data;\nnamespace N.App;\npublic partial class A : Base, IJob {\n  private readonly Repo _r = new();\n  private List<Repo> all;\n"
                "  public async Task<Foo> Run(int x) { var y = await _r.Find(x); y?.Go(); foreach (var i in all) i.Find(2); Help(); More(); "
                '"x".Shout(); return y; }\n}\n',
        "A2.cs": "namespace N.App;\npublic partial class A { void More() { Help(); } }\npublic class Base { protected virtual void Help() {} }\n"
                 "public interface IJob { Task<Foo> Run(int x); }\n",
        "D.cs": "namespace N.Data { public class Repo { public async Task<Foo> Find(int x) { return null; } }\n"
                " public class Foo { public void Go() {} }\n public static class Ext { public static string Shout(this string s) => s; } }\n",
        "T.cs": "using N.App;\npublic class T { [Fact] public void Works() { IJob j = new A(); j.Run(1); } }\n"})
    assert {("A.A.Run", d) for d in ("D.Repo.Find", "D.Foo.Go", "A2.Base.Help", "A2.A.More", "D.Ext.Shout")} <= links(store)
    assert ("A2.IJob.Run", "A.A.Run") in links(store, "DISPATCHES") and marked_tests(store) == {"T.T.Works"}


def test_rust_crates_traits_options_and_macros(build):
    _, store = build({
        "Cargo.toml": '[package]\nname = "my-app"\n', "src/lib.rs": "pub mod store;\npub mod app;\n",
        "src/store.rs": "pub struct Foo;\nimpl Foo { pub fn go(&self) {} }\npub struct Repo;\nimpl Repo {\n  pub fn new() -> Self { Repo {} }\n"
                        "  pub fn find(&self, x: i32) -> Option<Foo> { None }\n}\npub fn open() -> Result<Repo, E> { Ok(Repo::new()) }\n",
        "src/app.rs": "use crate::store::{self, Repo};\npub trait Job { fn run(&self); }\npub struct A { r: Box<Repo> }\n"
                      "impl Job for A { fn run(&self) { let y = self.r.find(1).unwrap(); y.go(); let s = store::open()?; s.find(2); helper(); } }\n"
                      "impl A { fn mk() -> A { A { r: Box::new(Repo::new()) } } }\nfn helper() {}\n"
                      "#[cfg(test)]\nmod tests {\n  use super::*;\n  #[test]\n  fn works() { assert_eq!(A::mk().run(), helper()); }\n}\n"})
    calls = links(store)
    assert {("src.app.A.run", d) for d in ("src.store.Repo.find", "src.store.Foo.go", "src.store.open", "src.app.helper")} <= calls
    assert {("src.app.works", d) for d in ("src.app.A.mk", "src.app.A.run", "src.app.helper")} <= calls
    assert ("src.app.Job.run", "src.app.A.run") in links(store, "DISPATCHES") and marked_tests(store) == {"src.app.works"}


def test_php_namespaces_promoted_fields_and_traits(build):
    _, store = build({
        "src/A.php": "<?php\nnamespace App;\nuse App\\Data\\Repo;\nclass A extends Base {\n  use Logs;\n  public function __construct(private Repo $q) {}\n"
                     "  public static function mk(): static { return new static(new Repo()); }\n"
                     "  public function run(): void { $y = $this->q->find(1); $y?->go(); self::mk()->run2(); $this->help(); $this->log('x'); }\n"
                     "  function run2() {}\n}\n",
        "src/B.php": "<?php\nnamespace App;\nclass Base { function help() {} }\ntrait Logs { function log($m) {} }\n",
        "src/Repo.php": "<?php\nnamespace App\\Data;\nclass Repo { public function find(int $x): ?Foo { return null; } }\nclass Foo { function go() {} }\n"})
    assert {("src.A.A.run", d) for d in ("src.Repo.Repo.find", "src.Repo.Foo.go", "src.A.A.mk", "src.A.A.run2", "src.B.Base.help",
                                         "src.B.Logs.log")} <= links(store)


RUBY = {
    "lib/a.rb": "require_relative 'data'\nmodule App\n  class A < Base\n    include Logs\n    def initialize(r)\n      @repo = Repo.new\n    end\n"
                "    def self.mk\n      new(1)\n    end\n    def run\n      y = @repo.find(1)\n      y.go\n      help\n      log 'x'\n"
                "      File.join('a')\n      thing.unusual_name(1)\n    end\n  end\nend\n",
    "lib/data.rb": "module App\n  class Base\n    def help; end\n  end\n  module Logs\n    def log(m); end\n  end\n  class Repo\n    def find(x)\n"
                   "      Foo.new\n    end\n  end\n  class Foo\n    def go; end\n    def unusual_name(a); end\n  end\n"
                   "  class Render\n    class File\n      def self.join(x); end\n    end\n  end\nend\n",
}


def test_ruby_follows_what_methods_return_and_marks_guesses(build):
    _, store = build(RUBY)
    run, data = "lib.a.App.A.run", "lib.data.App."
    assert {(run, data + d) for d in ("Repo.find", "Foo.go", "Base.help", "Logs.log")} <= links(store, certain=True)
    assert links(store, certain=False) == {(run, data + "Foo.unusual_name")}           # the only method of that name
    assert (run, data + "Render.File.join") not in links(store)                         # Ruby's own File
    assert ("lib.a.App.A.mk", "lib.a.App.A.initialize") in links(store)


def test_swift_protocols_extensions_and_optionals(build):
    _, store = build({
        "Sources/A.swift": "final class A: Base, Job {\n  let r: Repo\n  init(r: Repo) { self.r = r }\n  static func mk() -> A { return A(r: Repo()) }\n"
                           "  func run() {\n    let y = r.find(1)\n    y?.go()\n    guard let m = r.find(3) else { return }\n    m.go()\n"
                           "    help()\n    extra()\n  }\n}\nextension A {\n  func extra() {}\n}\nfunc top() {\n  A.mk().run()\n}\n",
        "Sources/B.swift": "class Base {\n  func help() {}\n}\nprotocol Job {\n  func run()\n}\nstruct Foo {\n  func go() {}\n}\n"
                           "class Repo {\n  func find(_ x: Int) -> Foo? { return nil }\n}\n"})
    run = "Sources.A.A.run"
    assert {(run, "Sources.B.Repo.find"), (run, "Sources.B.Foo.go"), (run, "Sources.B.Base.help"), (run, "Sources.A.A.extra"),
            ("Sources.A.top", run)} <= links(store)
    assert ("Sources.B.Job.run", run) in links(store, "DISPATCHES")


@pytest.mark.parametrize("files, path, old, new", [
    (CPP, "a/b.h", "void go();", "void go(); int more();"), (CPP, "a/b.cpp", "Repo::go()", "Repo::gone()"),
    (CPP, "m/x.cc", "q->go();", ""), (RUBY, "lib/data.rb", "def find(x)", "def locate(x)")])
def test_an_update_gives_the_map_a_fresh_build_gives(build, files, path, old, new):
    def everything(store):
        return [{tuple(r) for r in store.conn.execute(q)} for q in (
            "SELECT id, kind, start_line, end_line, is_test FROM nodes",
            "SELECT src, dst, kind, file_path, line, resolved, external, detail FROM edges")]
    root, store = build(files)
    assert old in files[path]
    (root / path).write_text(files[path].replace(old, new))
    index_repository(root, store)
    _, fresh = build({**files, path: files[path].replace(old, new)}, "fresh")
    assert everything(store) == everything(fresh)


def test_windows_line_ends_change_nothing(build):
    files = {"core.h": "#define LIB_BEGIN_NAMESPACE namespace lib { \\\n  inline namespace v1 {\n#define LIB_END_NAMESPACE }}\n",
             "fmt.h": '#include "core.h"\nLIB_BEGIN_NAMESPACE\ninline int show(int x) { return x; }\nLIB_END_NAMESPACE\n',
             "main.cc": '#include "fmt.h"\nint main() { return lib::show(1); }\n'}
    root, store = build(files)
    assert ("main.main", "fmt.show") in links(store)
    for name, text in files.items():
        (root / name).write_bytes(text.replace("\n", "\r\n").encode())
    index_repository(root, store)
    assert ("main.main", "fmt.show") in links(store)
