"""`repo-insight observe`: calls seen running, and how every link says where it came from.

Found measuring Django (9 Nov 2026): the map had 34% of the calls its test suite made,
a type checker 32%; operators, dispatch and registries are visible only at runtime.
"""
from __future__ import annotations

import sys
import textwrap

from repo_insight.graph import CodeGraph
from repo_insight.indexer import index_repository
from repo_insight.observe import observe
from repo_insight.store import GraphStore
from tests.test_hierarchy import write

APP = {
    "shop/__init__.py": "",
    "shop/orders.py": """
        class Money:
            def __init__(self, cents):
                self.cents = cents

            def __eq__(self, other):
                return self.cents == other.cents


        def handle_pay(order):
            return Money(order)


        def handle_refund(order):
            return Money(-order)


        def dispatch(action, order):
            return getattr(__import__("shop.orders", fromlist=["x"]), "handle_" + action)(order)


        def same(a, b):
            return Money(a) == Money(b)
    """,
    "run.py": """
        import multiprocessing
        from shop.orders import dispatch, same


        def work(_):
            return dispatch("refund", 3).cents


        if __name__ == "__main__":
            dispatch("pay", 5)
            same(1, 1)
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(1) as pool:
                pool.map(work, [0])
    """,
}


def _repo(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    repo = write(tmp_path / "obs", {k: textwrap.dedent(v) for k, v in APP.items()})
    store = GraphStore.open(repo)
    index_repository(repo, store)
    return repo, store


def test_observe_records_calls_the_code_does_not_show(tmp_path, monkeypatch):
    repo, store = _repo(tmp_path, monkeypatch)
    with store:
        report = observe(store, [sys.executable, "run.py"], cwd=repo)
        assert report.returncode == 0 and report.processes >= 2      # the forked worker too
        seen = {(src, dst) for src, dst, _ in store.observed_calls()}
        assert ("shop.orders.dispatch", "shop.orders.handle_pay") in seen        # getattr
        assert ("shop.orders.dispatch", "shop.orders.handle_refund") in seen     # in the worker
        assert ("shop.orders.same", "shop.orders.Money.__eq__") in seen          # an operator
        assert report.new_links >= 3


def test_traversals_use_observed_calls_and_say_so(tmp_path, monkeypatch):
    repo, store = _repo(tmp_path, monkeypatch)
    with store:
        before = {h.id for h in CodeGraph(store).blast_radius("shop.orders.handle_refund")}
        assert "shop.orders.dispatch" not in before                   # invisible in the text
        observe(store, [sys.executable, "run.py"], cwd=repo)
        hits = {h.id: h for h in CodeGraph(store).blast_radius("shop.orders.handle_refund")}
        assert hits["shop.orders.dispatch"].link == "observed"
        assert hits["shop.orders.dispatch"].to_dict()["link"] == "observed"


def test_observed_calls_survive_reindexing(tmp_path, monkeypatch):
    repo, store = _repo(tmp_path, monkeypatch)
    with store:
        observe(store, [sys.executable, "run.py"], cwd=repo)
        (repo / "shop/orders.py").write_text((repo / "shop/orders.py").read_text() + "\n\ndef extra():\n    pass\n")
        index_repository(repo, store)
        assert ("shop.orders.dispatch", "shop.orders.handle_pay") in {
            (s, d) for s, d, _ in store.observed_calls()}


def test_a_link_guessed_from_an_attribute_name_is_labelled_inferred(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    repo = write(tmp_path / "inf", {
        "app.py": textwrap.dedent("""
            class Engine:
                def render(self, name):
                    return name


            class View:
                def __init__(self):
                    self.engine = Engine()

                def show(self):
                    return self.engine.render("x")


            def page(view):
                return view.engine.render("y")
        """),
    })
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        edges = {(r["src"], r["dst"]): r["resolved"] for r in store.conn.execute(
            "SELECT src, dst, resolved FROM edges WHERE kind = 'CALLS' AND external = 0")}
        assert edges[("app.View.show", "app.Engine.render")] == 1     # self.engine: View holds it
        assert edges[("app.page", "app.Engine.render")] == 0          # view.engine: by name only
        callers = {h.id: h.link for h in CodeGraph(store).blast_radius("app.Engine.render", max_depth=1)}
        assert callers == {"app.View.show": "code", "app.page": "inferred"}
