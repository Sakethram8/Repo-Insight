"""Go calls through values: what a variable, field, result or closure parameter holds decides
whose method runs. Against gopls on four public projects the map had 16% of a method's callers
before it followed Go values; each case below is one it missed there."""
from __future__ import annotations

import textwrap

import pytest

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore

pytest.importorskip("tree_sitter_go", reason="needs tree-sitter-go: pip install '.[go]'")

BASE = {
    "go.mod": "module example.com/web\n\ngo 1.22\n",
    "router.go": """
        package web

        type Handler func(path string) error

        type Router struct {
        	Tree
        	routes []*Route
        	byName map[string]*Route
        }

        type Tree struct{ size int }

        func (t *Tree) Grow() int { return t.size }

        func NewRouter() *Router { return &Router{} }

        func Open(name string) (*Router, error) { return NewRouter(), nil }

        var shared = NewRouter()
        """,
    "route.go": """
        package web

        type Route struct{ name string }

        func (r *Route) Name(name string) *Route { r.name = name; return r }

        func (r *Route) Close() {}

        func (r *Router) Handle(path string) *Route { return &Route{} }

        func (r *Router) Group(fn func(sub *Router)) { fn(r) }
        """,
    "match.go": """
        package web

        type matcher interface{ Match(path string) bool }

        type methodMatcher []string

        func (m methodMatcher) Match(path string) bool { return len(m) > 0 }
        """,
    "generic.go": """
        package web

        func As[T any](value any) T { return value.(T) }
        """,
    "cmd/other.go": """
        package main

        type Route struct{}

        func (r *Route) Close() {}

        func (r *Route) Name(name string) *Route { return r }

        func main() {}
        """,
}


def _write(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip("\n"))


def _index(root, monkeypatch, data, **options):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(data))
    index_repository(root, **options)
    with GraphStore.open(root) as store:
        return {(row["src"], row["dst"], row["kind"], bool(row["resolved"])) for row in store.conn.execute(
            "SELECT src, dst, kind, resolved FROM edges WHERE external = 0 AND kind <> 'CONTAINS'")}


def _callees(edges, caller):
    return {dst for src, dst, kind, sure in edges if src.endswith(caller) and sure and kind in ("CALLS", "REFERS")}


@pytest.mark.parametrize("body, wanted", [
    ("r := NewRouter()\n\tr.Handle(\"/\")", "Router.Handle"),
    ("r, err := Open(\"x\")\n\t_ = err\n\tr.Handle(\"/\")", "Router.Handle"),
    ("NewRouter().Handle(\"/\").Name(\"home\")", "Route.Name"),
    ("var r Router\n\tr.Handle(\"/\")", "Router.Handle"),
    ("r := &Router{}\n\tfor _, one := range r.routes {\n\t\tone.Close()\n\t}", "Route.Close"),
    ("r := new(Router)\n\tr.byName[\"a\"].Close()", "Route.Close"),
    ("r := NewRouter()\n\tif one, ok := r.byName[\"a\"]; ok {\n\t\tone.Close()\n\t}", "Route.Close"),
    ("NewRouter().Group(func(sub *Router) {\n\t\tsub.Handle(\"/\")\n\t})", "Router.Handle"),
    ("shared.Handle(\"/\")", "Router.Handle"),
    ("r := NewRouter()\n\tr.Grow()", "Tree.Grow"),
    ("var any interface{} = NewRouter()\n\tif r, ok := any.(*Router); ok {\n\t\tr.Handle(\"/\")\n\t}", "Router.Handle"),
    ("ch := make(chan *Route)\n\tone := <-ch\n\tone.Close()", "Route.Close"),
    ("ch := make(chan *Route)\n\tfor one := range ch {\n\t\tone.Close()\n\t}", "Route.Close"),
    ("ch := make(chan *Route)\n\tselect {\n\tcase one := <-ch:\n\t\tone.Close()\n\t}", "Route.Close"),
    ("_ = As[*Route](nil)", "generic.As"),
])
def test_a_call_through_a_go_value_reaches_the_method(tmp_path, monkeypatch, body, wanted):
    root = tmp_path / "web"
    _write(root, {**BASE, "use.go": "package web\n\nfunc use() {\n\t" + body + "\n}\n"})
    found = _callees(_index(root, monkeypatch, tmp_path / "data"), "use.use")
    assert any(one.endswith(wanted) for one in found), found
    assert not any("cmd" in one for one in found), "the other package's type has the same method names"


def test_another_packages_result_is_followed(tmp_path, monkeypatch):
    root = tmp_path / "web"
    _write(root, {**BASE, "cmd/run/run.go": """
        package main

        import web "example.com/web"

        func run() {
        	r := web.NewRouter()
        	r.Handle("/").Name("home")
        }
        """})
    found = _callees(_index(root, monkeypatch, tmp_path / "data"), "run.run.run")
    assert {one.rsplit(".", 2)[-2] + "." + one.rsplit(".", 1)[-1] for one in found} >= {"Router.Handle", "Route.Name"}


def test_a_function_or_method_handed_on_is_a_use(tmp_path, monkeypatch):
    root = tmp_path / "web"
    _write(root, {**BASE, "use.go": """
        package web

        type command struct{ run Handler }

        func index(path string) error { return nil }

        func (c *command) serve(path string) error { return nil }

        func build() []command {
        	c := &command{run: index}
        	return []command{{run: c.serve}}
        }
        """})
    found = _callees(_index(root, monkeypatch, tmp_path / "data"), "use.build")
    assert any(one.endswith("use.index") for one in found), found
    assert any(one.endswith("command.serve") for one in found), found


def test_a_closures_parameter_does_not_change_the_name_outside_it(tmp_path, monkeypatch):
    root = tmp_path / "web"
    _write(root, {**BASE, "use.go": """
        package web

        func use(r *Route) {
        	NewRouter().Group(func(r *Router) { r.Grow() })
        	r.Close()
        }
        """})
    found = _callees(_index(root, monkeypatch, tmp_path / "data"), "use.use")
    assert any(one.endswith("Tree.Grow") for one in found) and any(one.endswith("Route.Close") for one in found), found


def test_a_named_type_that_is_not_a_struct_satisfies_an_interface(tmp_path, monkeypatch):
    root = tmp_path / "web"
    _write(root, BASE)
    edges = _index(root, monkeypatch, tmp_path / "data")
    assert any(src.endswith("matcher.Match") and dst.endswith("methodMatcher.Match")
               for src, dst, kind, _ in edges if kind == "DISPATCHES"), edges


def test_changing_one_file_gives_the_same_map_as_a_fresh_index(tmp_path, monkeypatch):
    root = tmp_path / "web"
    use = "package web\n\nfunc use() {\n\tr, _ := Open(\"x\")\n\tr.Handle(\"/\").Close()\n\tr.Grow()\n}\n"
    _write(root, {**BASE, "use.go": use})
    _index(root, monkeypatch, tmp_path / "data")
    # Only the calling file, then only the file with some of Router's methods.
    (root / "use.go").write_text(use.replace("r.Grow()", "r.Grow()\n\tr.Handle(\"/b\").Name(\"b\")"))
    changed = _index(root, monkeypatch, tmp_path / "data")
    assert changed == _index(root, monkeypatch, tmp_path / "fresh1")
    route = root / "route.go"
    route.write_text(route.read_text() + "\nfunc (r *Router) Walk() *Route { return r.Handle(\"/\") }\n")
    changed = _index(root, monkeypatch, tmp_path / "data")
    assert changed == _index(root, monkeypatch, tmp_path / "fresh2")


def test_a_method_on_what_a_generic_function_returns(tmp_path):
    """The grammar reads `NewIndex[string]()` as an element of a list being called."""
    from tests.test_hierarchy import write
    root = write(tmp_path / "g", {
        "go.mod": "module example.com/g\n\ngo 1.22\n",
        "data/index.go": "package data\n\ntype Index[T any] struct{ m map[int]T }\n\nfunc NewIndex[T any]() *Index[T] { return &Index[T]{} }\n\n"
                         "func (i *Index[T]) Has(k int) bool { return true }\n",
        "main.go": "package main\n\nimport \"example.com/g/data\"\n\nfunc run() bool {\n\tidx := data.NewIndex[string]()\n\treturn idx.Has(1)\n}\n"})
    with GraphStore.open(root) as store:
        index_repository(root, store)
        calls = {row["dst"] for row in store.conn.execute("SELECT dst FROM edges WHERE kind = 'CALLS' AND src = 'main.run'")}
    assert calls == {"data.index.NewIndex", "data.index.Index.Has"}
