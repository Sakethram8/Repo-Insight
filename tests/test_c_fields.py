"""Who reads and writes a struct field or global variable in C and C++, and what a call
through a function pointer kept in one runs."""
from __future__ import annotations

import subprocess

import pytest

from repo_insight.indexer import index_repository
from repo_insight.mcp import workflow
from repo_insight.mcp.fields import find_field
from repo_insight.mcp.service import RepoInsightService
from repo_insight.store import GraphStore

HEADER = """
struct dev_ops { int (*open)(int); void (*stop)(void); };
struct dev { int ready; const struct dev_ops *ops; struct { int depth; } queue; struct dev *next; unsigned long flags; void __iomem *bar; };
extern int g_count;
void probe(struct dev *d);
"""
MAIN = """
#include "dev.h"
#define atomicSet(var, value) atomic_store_explicit(&var, value, 1)
int g_count;
static int fast_open(int x) { return x; }
static void fast_stop(void) {}
static const struct dev_ops fast_ops = { .open = fast_open, .stop = fast_stop };
int is_ready(struct dev *d) { return d->ready; }
void probe(struct dev *d)
{
	int old = is_ready(d);
	d->ops = &fast_ops;
	d->ready = 1;
	d->queue.depth += old;
	set_bit(3, &d->flags);
	g_count++;
}
void clear(struct dev *d) { memset(d, 0, sizeof(*d)); }
void hand_out(struct dev **out, struct dev *d) { *out = d; atomicSet(d->ready, 0); }
"""
OTHER = """
#include "dev.h"
struct holder { struct dev inner; int ready; };
int run(struct list_head *h)
{
	struct dev *d = container_of(h, struct dev, next);
	if (d->ready && g_count)
		return d->ops->open(d->queue.depth);
	(*d->ops->stop)();
	return test_bit(3, &d->flags);
}
int other(struct holder *h) { return h->ready + h->inner.ready; }
"""


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    for name, text in {"dev.h": HEADER, "main.c": MAIN, "other.c": OTHER}.items():
        (root / name).write_text(text)
    with GraphStore.open(root) as store:
        assert not index_repository(root, store).parse_errors
        yield root, store


def uses(store, field):
    return {(r["src"].rpartition(".")[2], r["how"]) for r in store.conn.execute(
        "SELECT * FROM field_uses WHERE owner || '.' || name LIKE ? AND sure = 1", (f"%{field}",))}


def calls(store):
    return {(r["src"], r["dst"]) for r in store.conn.execute("SELECT src, dst FROM edges WHERE kind = 'CALLS' AND external = 0")}


def test_fields_are_read_written_and_filled_whole(repo):
    _, store = repo
    assert uses(store, ".dev.ready") == {("is_ready", "r"), ("probe", "w"), ("run", "r"), ("hand_out", "w"), ("other", "r")}
    assert uses(store, ".holder.ready") == {("other", "r")}
    assert uses(store, "queue.depth") == {("probe", "m"), ("run", "r")}
    assert uses(store, ".dev.flags") == {("probe", "w"), ("run", "r")}
    assert uses(store, ".dev.*") == {("clear", "w")}                # *out = d stores a pointer
    assert uses(store, "main.g_count") == {("probe", "m"), ("run", "r")}


def test_calls_through_a_table_of_functions(repo):
    _, store = repo
    assert {("other.run", "main.fast_open"), ("other.run", "main.fast_stop")} <= calls(store)


def test_several_functions_in_one_field_are_guesses(tmp_path):
    (tmp_path / "a.c").write_text("struct ops { int (*go)(void); };\nstatic int a(void) { return 1; }\nstatic int b(void) { return 2; }\n"
                                  "struct ops one = { a };\nvoid set(struct ops *o) { o->go = b; }\nint run(struct ops *o) { return o->go(); }\n")
    with GraphStore.open(tmp_path) as store:
        index_repository(tmp_path, store)
        found = {(r["dst"], r["resolved"]) for r in store.conn.execute("SELECT * FROM edges WHERE src = 'a.run' AND kind = 'CALLS'")}
    assert found == {("a.a", 0), ("a.b", 0)}


def test_a_struct_private_to_another_file_is_not_meant(tmp_path):
    (tmp_path / "n.h").write_text("struct _node { int flags; };\ntypedef struct _node node;\n")
    (tmp_path / "tool.c").write_text("typedef struct node { int flags; } node;\nint t(node *n) { return n->flags; }\n")
    (tmp_path / "main.c").write_text('#include "n.h"\nint m(node *n) { return n->flags; }\n')
    with GraphStore.open(tmp_path) as store:
        index_repository(tmp_path, store)
        assert {(r["src"], r["owner"]) for r in store.conn.execute("SELECT * FROM field_uses WHERE name = 'flags'")} == {
            ("main.m", "n._node"), ("tool.t", "tool.node")}


def test_macros_that_make_functions_and_mark_fields(tmp_path):
    (tmp_path / "s.c").write_text("struct u { sharedAtomic uint32_t flags; };\nSYSCALL_DEFINE2(foo, int, a, int, b)\n{\n\treturn helper(a);\n}\n"
                                  "int helper(int a) { return a; }\nint f(struct u *x) { return x->flags; }\n")
    (tmp_path / "s.c").write_text((tmp_path / "s.c").read_text().replace("{ sharedAtomic", "{\n\tsharedAtomic"))
    with GraphStore.open(tmp_path) as store:
        index_repository(tmp_path, store)
        assert ("s.foo", "s.helper") in calls(store)
        assert uses(store, "u.flags") == {("f", "r")}


def test_an_update_gives_the_fields_a_fresh_build_gives(repo, tmp_path):
    root, store = repo
    rows = lambda s: sorted(tuple(r) for r in s.conn.execute("SELECT * FROM field_uses UNION ALL SELECT path, owner, name, type, line, '', 0 FROM field_defs"))
    for path, old, new in (("main.c", "d->ready = 1;", "d->next->ready = 1;"), ("dev.h", "int ready;", "int more, ready;"),
                           ("main.c", ".open = fast_open, ", ""), ("other.c", "g_count", "1")):
        (root / path).write_text((root / path).read_text().replace(old, new))
        index_repository(root, store)
        fresh = tmp_path / f"fresh{path}{len(new)}"
        subprocess.run(["cp", "-r", str(root), str(fresh)], check=True)
        with GraphStore.open(fresh) as other:
            index_repository(fresh, other)
            assert rows(store) == rows(other)
            assert calls(store) == calls(other)


def test_the_tools_answer_about_a_field(repo):
    root, store = repo
    store.commit()
    service = RepoInsightService(root)
    try:
        assert find_field(service, "d->ready")[0] == ("dev_h.dev", "ready") or find_field(service, "dev.ready")[0][1] == "ready"
        said = workflow.blast_radius(service, "dev.ready")
        assert "written by" in said and "probe:" in said and "read by" in said and "is_ready:" in said
        assert "calls is_ready, which reads it" in said and "afterwards" in said
        assert "holder.ready" in workflow.blast_radius(service, "ready")
        assert "dev.ready: read by" in workflow.blast_radius(service, "probe")
        assert workflow.blast_radius(service, "is_ready").startswith("blast radius of")
        assert "g_count | variable" in workflow.read_symbol(service, "g_count")
        assert "error" in workflow.blast_radius(service, "dev.nothing_here")
    finally:
        service.close() if hasattr(service, "close") else None


def test_bit_operations_and_counters_that_give_their_value_also_read(tmp_path):
    (tmp_path / "a.c").write_text("struct d { unsigned long f; int n; int m; };\nint a(struct d *d) { return test_and_clear_bit(1, &d->f); }\n"
                                  "int b(struct d *d) { if (d->n++) return 1; d->m++; return 0; }\n")
    with GraphStore.open(tmp_path) as store:
        index_repository(tmp_path, store)
        assert uses(store, "d.f") == {("a", "m"), ("a", "r")}
        assert uses(store, "d.n") == {("b", "m"), ("b", "r")}
        assert uses(store, "d.m") == {("b", "m")}


def test_a_python_test_that_names_a_c_function_in_a_string_is_its_test(tmp_path):
    (tmp_path / "drv.c").write_text("static int dev_probe(int x) { return x; }\nstatic int dev_reset(int x) { return x; }\nint plain(void) { return 1; }\n")
    (tmp_path / "tests").mkdir()
    test = tmp_path / "tests" / "test_drv.py"
    test.write_text('FIXTURE = """\nstatic int dev_reset(int x) { return 0; }\n"""\n\n\ndef cut(text, name):\n    return text[text.index(name):]\n\n\n'
                    'def test_probe():\n    # not "dev_reset"\n    assert cut(open("drv.c").read(), "int dev_probe(")\n    assert "plain"\n')
    named = lambda s: {(r["src"], r["dst"]) for r in s.conn.execute("SELECT * FROM edges WHERE detail = 'named in a string'")}
    with GraphStore.open(tmp_path) as store:
        index_repository(tmp_path, store)
        assert named(store) == {("tests.test_drv.test_probe", "drv.dev_probe")}
        store.commit()
        assert "test_probe" in workflow.blast_radius(RepoInsightService(tmp_path), "dev_probe")
        (tmp_path / "drv.c").write_text("int other_thing(void) { return 1; }\n")         # the test file is not read again
        index_repository(tmp_path, store)
        assert named(store) == set()


def test_files_whose_grammar_is_missing_are_named_in_the_answers(tmp_path, monkeypatch):
    from repo_insight.languages import registry
    (tmp_path / "a.py").write_text("def alpha():\n    return 1\n")
    (tmp_path / "b.rs").write_text("fn beta() {}\n")
    monkeypatch.setitem(registry._grammars, ".rs", None)
    with GraphStore.open(tmp_path) as store:
        index_repository(tmp_path, store)
    said = workflow.blast_radius(RepoInsightService(tmp_path), "beta")
    assert "1 rust file(s)" in said and "warning" in workflow.codebase_search(RepoInsightService(tmp_path), "alpha")


@pytest.mark.parametrize("module", ["languages.typed", "languages", "value_types", "parse", "indexer", "mcp"])
def test_any_module_can_be_imported_first(module):
    import sys
    subprocess.run([sys.executable, "-c", f"import repo_insight.{module}"], check=True)


def test_a_capitalised_macro_after_return_keeps_its_name(tmp_path):
    (tmp_path / "a.c").write_text("struct d { int a; };\nint UNUSED_MARK f(struct d *d) PRINTF(1, 2);\nint g(struct d *d) { return READ_ONCE(d->a) || READ_ONCE(d->a); }\n"
                                  "int h(struct d *d) { return READ_ONCE(d->a); }\nEXPORT int BROKEN i(void) { return 1; }\n")
    with GraphStore.open(tmp_path) as store:
        index_repository(tmp_path, store)
        assert {(r["src"], r["dst"]) for r in store.conn.execute("SELECT src, dst FROM edges WHERE kind = 'CALLS'")} == {
            ("a.g", "READ_ONCE"), ("a.h", "READ_ONCE")}
        assert uses(store, "d.a") == {("g", "r"), ("h", "r")}


def test_a_changed_line_that_uses_a_field_too_early_is_said(repo):
    root, _ = repo
    git = lambda *a: subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
    old = MAIN.replace("int old = is_ready(d);", "int old = 0;")
    (root / "main.c").write_text(old)
    git("init", "-q"), git("add", "-A"), git("commit", "-qm", "a")
    (root / "main.c").write_text(MAIN)                               # only the call is new
    with GraphStore.open(root) as store:
        index_repository(root, store)
    said = workflow.check_changes(RepoInsightService(root))
    assert "calls is_ready, which reads it" in said


def test_a_test_naming_the_caller_is_not_the_callees(tmp_path):
    (tmp_path / "d.c").write_text("static int low_level(int x) { return x; }\nint top_level(int x) { return low_level(x); }\n")
    (tmp_path / "test_d.py").write_text("def test_top():\n    assert cut('int top_level(')\n")
    with GraphStore.open(tmp_path) as store:
        index_repository(tmp_path, store)
    service = RepoInsightService(tmp_path)
    assert "test_top" in workflow.blast_radius(service, "top_level") and "test_top" not in workflow.blast_radius(service, "low_level")
