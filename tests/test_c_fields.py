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
    assert uses(store, ".dev.flags") == {("probe", "w"), ("run", "a")}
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
