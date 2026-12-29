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
        import multiprocessing, sys
        from shop.orders import dispatch, same


        def work(_):
            return dispatch("refund", 3).cents


        if __name__ == "__main__":
            dispatch("pay", 5)
            same(1, 1)
            if sys.platform == "win32":
                # No fork, and terminate() kills a worker before it can write its table:
                # a spawned worker that is let finish.
                pool = multiprocessing.get_context("spawn").Pool(1)
                pool.map(work, [0])
                pool.close()
                pool.join()
            else:
                ctx = multiprocessing.get_context("fork")
                with ctx.Pool(1) as pool:                # ends its worker with SIGTERM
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
        (repo / "shop/orders.py").write_text((repo / "shop/orders.py").read_text(encoding="utf-8") + "\n\ndef extra():\n    pass\n", encoding="utf-8")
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


THREADED = {
    "app/__init__.py": "",
    "app/work.py": """
        import threading
        from concurrent.futures import ThreadPoolExecutor

        def leaf(x):
            return x + 1

        def in_thread():
            return leaf(1)

        def in_pool(x):
            return leaf(x)

        def main():
            for _ in range(2):                    # thread idents get reused
                t = threading.Thread(target=in_thread)
                t.start()
                t.join()
            with ThreadPoolExecutor(2) as ex:
                list(ex.map(in_pool, [1, 2]))
    """,
    "run.py": "from app.work import main\nmain()\n",
}

# Before 3.12 a profiler sees only its own thread; set REPO_INSIGHT_TEST_PYTHONS to
# older interpreters (colon-separated) to check those too.
import os as _os
PYTHONS = [sys.executable] + [p for p in _os.environ.get("REPO_INSIGHT_TEST_PYTHONS", "").split(":") if p]


import pytest as _pytest


@_pytest.mark.parametrize("python", PYTHONS)
def test_calls_in_threads_are_seen(tmp_path, monkeypatch, python):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    repo = write(tmp_path / "thr", {k: textwrap.dedent(v) for k, v in THREADED.items()})
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        report = observe(store, [python, "run.py"], cwd=repo)
        seen = {(src, dst) for src, dst, _ in store.observed_calls()}
        assert report.returncode == 0 and report.processes == 1
        assert ("app.work.in_thread", "app.work.leaf") in seen
        assert ("app.work.in_pool", "app.work.leaf") in seen


NODE_APP = {
    "package.json": '{"name": "shopjs", "version": "1.0.0"}\n',
    "lib/pricing.js": """
        function slowSum(items) {
          let total = 0;
          for (let i = 0; i < 2000000; i++) { total += items[i % items.length]; }
          return total;
        }

        const handlers = { total: (items) => slowSum(items) };

        function dispatch(name, items) {
          return handlers[name](items);
        }

        class Basket {
          constructor(items) { this.items = items; }
          price() { return dispatch("total", this.items); }
        }

        module.exports = { Basket, dispatch, slowSum };
    """,
    "run.js": """
        const { Basket } = require("./lib/pricing");
        for (let n = 0; n < 20; n++) { new Basket([1, 2, 3]).price(); }
    """,
}


def _node():
    import shutil
    from pathlib import Path
    found = shutil.which("node")
    tool = Path.home() / ".cache/repo-insight/tools/node-v22.11.0-linux-x64/bin/node"
    return found or (str(tool) if tool.exists() else None)


@_pytest.mark.skipif(_node() is None, reason="node is not installed")
def test_observe_records_calls_in_node(tmp_path, monkeypatch):
    _pytest.importorskip("tree_sitter_javascript")
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    repo = write(tmp_path / "js", {k: textwrap.dedent(v) for k, v in NODE_APP.items()})
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        report = observe(store, [_node(), "run.js"], cwd=repo)
        assert report.returncode == 0 and report.processes == 1
        seen = {(src, dst) for src, dst, _ in store.observed_calls()}
        ids = {r["id"] for r in store.conn.execute("SELECT id FROM nodes WHERE kind = 'function'")}
        dispatch = next(i for i in ids if i.endswith(".dispatch"))
        slow = next(i for i in ids if i.endswith(".slowSum"))
        # handlers[name](items): a call through a table, invisible in the text; the
        # arrow function inside the table maps to the code around it.
        assert any(dst == slow for src, dst in seen), seen
        assert any(src.endswith("Basket.price") and dst == dispatch for src, dst in seen), seen


def test_a_frame_the_map_lacks_is_stepped_over(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    repo = write(tmp_path / "lam", {"app/__init__.py": "", "app/table.py": textwrap.dedent("""
        def save(x):
            return x

        HANDLERS = {"save": lambda x: save(x)}

        def handle(name, x):
            return HANDLERS[name](x)
    """), "run.py": "from app.table import handle\nhandle('save', 1)\n"})
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        observe(store, [sys.executable, "run.py"], cwd=repo)
        seen = {(src, dst) for src, dst, _ in store.observed_calls()}
        assert ("app.table.handle", "app.table.save") in seen, seen


def test_observe_merge_accumulates_calls_across_separate_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    repo = write(tmp_path / "mrg", {
        "app/__init__.py": "",
        "app/handlers.py": textwrap.dedent("""
            def pay(x):
                return x

            def refund(x):
                return -x

            def call_by_name(name, x):
                return globals()[name](x)
        """),
        "run_pay.py": "from app.handlers import call_by_name\ncall_by_name('pay', 1)\n",
        "run_refund.py": "from app.handlers import call_by_name\ncall_by_name('refund', 1)\n",
    })
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        observe(store, [sys.executable, "run_pay.py"], cwd=repo)
        first = {(s, d) for s, d, _ in store.observed_calls()}
        assert ("app.handlers.call_by_name", "app.handlers.pay") in first

        # Default (merge=False) replaces; merge=True accumulates both runs.
        report = observe(store, [sys.executable, "run_refund.py"], cwd=repo, merge=True)
        assert report.merged and report.total_stored >= 2
        both = {(s, d) for s, d, _ in store.observed_calls()}
        assert ("app.handlers.call_by_name", "app.handlers.pay") in both
        assert ("app.handlers.call_by_name", "app.handlers.refund") in both

        observe(store, [sys.executable, "run_refund.py"], cwd=repo, replace=True)
        only_second = {(s, d) for s, d, _ in store.observed_calls()}
        assert ("app.handlers.call_by_name", "app.handlers.pay") not in only_second
        assert ("app.handlers.call_by_name", "app.handlers.refund") in only_second
