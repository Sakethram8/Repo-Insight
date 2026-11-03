"""The reading tree: the call graph as a dominator tree hanging from the entry points."""

from __future__ import annotations

import textwrap

import pytest

from repo_insight.indexer import index_repository
from repo_insight.reading_tree import ROOT, SHARED, UNREACHED, children, place, walk
from repo_insight.store import GraphStore
from tests.test_hierarchy import write

FILES = {
    "pyproject.toml": """
        [project]
        name = "shop"
        [project.scripts]
        shop = "shop.cli:main"
    """,
    "shop/__init__.py": "",
    "shop/cli.py": """
        from shop.pricing import checkout

        def main():
            prices = load("prices.txt")
            return checkout(prices)

        def load(path):
            return read_file(path)

        def read_file(path):
            with open(path) as handle:
                return handle.read()
    """,
    "shop/web.py": """
        import json
        from flask import Flask
        from shop.pricing import checkout
        from shop.sessions import SessionStore, finish
        app = Flask(__name__)

        @app.route("/total")
        def total():
            finish(SessionStore(), {})
            return json.dumps(checkout([1, 2]))
    """,
    "shop/pricing.py": """
        from shop.notify import Notifier

        def checkout(prices):
            total = basket_total(prices)
            taxed = apply_tax(total)
            Notifier().send(taxed)
            return taxed

        def basket_total(prices):
            return _round(sum(prices))

        def apply_tax(total):
            return _round(total * 1.2)

        def _round(value):
            return round(value, 2)
    """,
    "shop/notify.py": """
        class Notifier:
            def __init__(self):
                self.sent = []

            def send(self, message):
                self.sent.append(message)

        class EmailNotifier(Notifier):
            def send(self, message):
                return message
    """,
    "shop/handlers.py": """
        class BaseHandler:
            def get_response(self, request):
                chain = self._middleware(self._get_response)
                return chain(request)

            def _middleware(self, handler):
                return handler

            def _get_response(self, request):
                return self.resolve(request)

            def resolve(self, request):
                return request

        class WSGIHandler(BaseHandler):
            def __call__(self, request):
                return self.get_response(request)
    """,
    "shop/serve.py": """
        from shop.handlers import WSGIHandler

        def application(request):
            return WSGIHandler()(request)

        if __name__ == "__main__":
            application(None)
    """,
    "shop/sessions.py": """
        class SessionStore:
            def save_session(self, data):
                return data

            def __repr__(self):
                return "SessionStore"

        def finish(store, data):
            return store.save_session(data)
    """,
    "shop/legacy.py": """
        from shop.handlers import BaseHandler

        def old_route():
            return BaseHandler.resolve(None, None)

        def old_report():
            return old_helper()

        def old_helper():
            return 1

        def only_tested():
            return 2
    """,
    "tests/test_legacy.py": """
        from shop.legacy import only_tested

        def test_only_tested():
            assert only_tested() == 2
    """,
}


@pytest.fixture
def tree_store(tmp_path):
    repo = write(tmp_path / "shop-repo", {rel: textwrap.dedent(text) for rel, text in FILES.items()})
    store = GraphStore.open(repo)
    index_repository(repo, store)
    yield store
    store.close()


def parent_of(store, node_id):
    row = store.conn.execute("SELECT parent FROM reading_tree WHERE node_id = ?", (node_id,)).fetchone()
    return row["parent"] if row else None


class TestShape:
    def test_entry_points_hang_from_the_root(self, tree_store):
        roots = {kid["node_id"]: kid["role"] for kid in children(tree_store, ROOT)}
        assert roots == {"shop.cli.main": "console", "shop.web.total": "route",
                         "shop.serve.application": "script"}

    def test_code_only_one_entry_point_reaches_sits_under_it(self, tree_store):
        assert parent_of(tree_store, "shop.cli.load") == "shop.cli.main"
        assert parent_of(tree_store, "shop.cli.read_file") == "shop.cli.load"

    def test_code_two_entry_points_share_goes_on_the_shared_shelf(self, tree_store):
        assert parent_of(tree_store, "shop.pricing.checkout") == SHARED

    def test_a_helper_sits_where_its_callers_paths_meet(self, tree_store):
        assert parent_of(tree_store, "shop.pricing._round") == "shop.pricing.checkout"

    def test_children_are_in_the_order_their_calls_appear(self, tree_store):
        kids = [kid["node_id"] for kid in children(tree_store, "shop.pricing.checkout")]
        assert kids.index("shop.pricing.basket_total") < kids.index("shop.pricing.apply_tax")

    def test_an_override_is_reached_through_the_method_it_overrides(self, tree_store):
        assert parent_of(tree_store, "shop.notify.EmailNotifier.send") == "shop.notify.Notifier.send"

    def test_calling_a_class_runs_its_constructor(self, tree_store):
        assert parent_of(tree_store, "shop.notify.Notifier.__init__") == "shop.notify.Notifier"


class TestInheritedCalls:
    def test_self_calls_reach_the_base_class_that_defines_the_method(self, tree_store):
        # WSGIHandler.__call__ → self.get_response(), defined on BaseHandler.
        edge = tree_store.conn.execute(
            "SELECT external FROM edges WHERE src = 'shop.handlers.WSGIHandler.__call__' "
            "AND dst = 'shop.handlers.BaseHandler.get_response'").fetchone()
        assert edge is not None and edge["external"] == 0
        assert place(tree_store, "shop.handlers.BaseHandler.resolve").reached

    def test_a_method_handed_on_as_a_callback_is_reached(self, tree_store):
        # get_response passes self._get_response to the middleware chain, never calls it.
        assert place(tree_store, "shop.handlers.BaseHandler._get_response").reached


class TestRoutes:
    def test_a_reached_function_is_routed_from_a_real_entry_point_however_long(self, tree_store):
        # legacy.old_route reaches BaseHandler.resolve in one step, but it is dead
        # code; the real route comes from serve.application, longer.
        where = place(tree_store, "shop.handlers.BaseHandler.resolve")
        assert where.reached and where.route[0] == "shop.serve.application"


class TestImpliedLinks:
    def test_an_untyped_method_call_reaches_the_method_of_that_name(self, tree_store):
        # finish(store, data) calls store.save_session(): store has no type to go on.
        where = place(tree_store, "shop.sessions.SessionStore.save_session")
        assert where.reached
        assert where.links[-1] == "by name"        # shown to the reader as a guess

    def test_a_builtin_method_name_is_not_matched(self, tmp_path):
        # `parts.append(x)` is a list's append, not the project's ListMixin.append.
        files = {"pkg/__init__.py": "",
                 "pkg/geo.py": "class ListMixin:\n    def append(self, x):\n        return x\n",
                 "pkg/version.py": ('def version_tuple(text):\n    parts = []\n'
                                    '    for p in text.split("."):\n        parts.append(int(p))\n'
                                    '    return parts\n\nif __name__ == "__main__":\n    version_tuple("1.2")\n')}
        repo = write(tmp_path / "r", files)
        with GraphStore.open(repo) as store:
            index_repository(repo, store)
            links = store.conn.execute("SELECT dst FROM tree_links WHERE src = 'pkg.version.version_tuple'").fetchall()
        assert "pkg.geo.ListMixin.append" not in {row[0] for row in links}

    def test_dunder_methods_belong_to_their_class(self, tree_store):
        assert parent_of(tree_store, "shop.sessions.SessionStore.__repr__") == "shop.sessions.SessionStore"


class TestUnreached:
    def test_dead_code_is_a_probable_entry_point_with_a_reason(self, tree_store):
        kids = {kid["node_id"]: kid for kid in children(tree_store, UNREACHED)}
        assert kids["shop.legacy.old_report"]["role"] == "probable"
        assert kids["shop.legacy.old_report"]["reason"] == "nothing in the code calls it"
        assert kids["shop.legacy.only_tested"]["reason"] == "only tests call it"
        assert parent_of(tree_store, "shop.legacy.old_helper") == "shop.legacy.old_report"

    def test_tests_are_not_in_the_tree(self, tree_store):
        assert parent_of(tree_store, "tests.test_legacy.test_only_tested") is None


class TestYouAreHere:
    def test_a_route_from_an_entry_point_and_what_every_path_goes_through(self, tree_store):
        where = place(tree_store, "shop.pricing._round")
        assert where.reached
        assert where.route == ["shop.cli.main", "shop.pricing.checkout",
                               "shop.pricing.basket_total", "shop.pricing._round"]
        assert where.dominators == [SHARED, "shop.pricing.checkout"]
        assert where.links == [None, None, None]   # every step is a call in the code

    def test_unreached_code_says_so(self, tree_store):
        where = place(tree_store, "shop.legacy.old_helper")
        assert not where.reached
        assert where.route == ["shop.legacy.old_report", "shop.legacy.old_helper"]

    def test_walk_reads_an_entry_point_as_a_story(self, tree_store):
        story = [(step.depth, step.node_id, step.seen) for step in walk(tree_store, "shop.cli.main")]
        # Calls in source order, depth first; _round told once, then marked.
        assert story[:7] == [
            (0, "shop.cli.main", False), (1, "shop.cli.load", False),
            (2, "shop.cli.read_file", False), (1, "shop.pricing.checkout", False),
            (2, "shop.pricing.basket_total", False), (3, "shop.pricing._round", False),
            (2, "shop.pricing.apply_tax", False)]
        assert (3, "shop.pricing._round", True) in story

    def test_a_walk_follows_implied_links_and_labels_them(self, tree_store):
        steps = {step.node_id: step for step in walk(tree_store, "shop.web.total", max_depth=6)}
        assert steps["shop.sessions.SessionStore.save_session"].how == "by name"
        assert steps["shop.pricing.checkout"].how is None

    def test_a_guessed_step_is_shown_but_not_followed(self, tree_store):
        steps = walk(tree_store, "shop.web.total", max_depth=6)
        guessed = [i for i, step in enumerate(steps) if step.how == "by name"]
        assert guessed
        for i in guessed:
            follower = steps[i + 1] if i + 1 < len(steps) else None
            assert follower is None or follower.depth <= steps[i].depth

    def test_constructing_a_class_on_the_way_does_not_tell_all_its_methods(self, tree_store):
        told = {step.node_id for step in walk(tree_store, "shop.pricing.checkout", max_depth=6)}
        assert "shop.notify.Notifier.__init__" in told          # its constructor runs
        assert "shop.notify.Notifier.send" in told              # called
        assert "shop.notify.EmailNotifier.send" in told         # an override it may land in


def test_properties_and_inherited_framework_methods_are_reached(tmp_path):
    files = {
        "api/__init__.py": "",
        "api/base.py": ("class Endpoint:\n    @classmethod\n    def as_view(cls):\n        return cls\n\n"
                        "    def dispatch(self, request):\n        return self.handle(request)\n\n"
                        "    def handle(self, request):\n        return request\n"),
        "api/issues.py": ("from api.base import Endpoint\n\nclass IssuesEndpoint(Endpoint):\n"
                          "    @property\n    def title(self):\n        return 'Issues'\n\n"
                          "    def get(self, request):\n        return 1\n"),
        "api/urls.py": "from api.issues import IssuesEndpoint\nurlpatterns = [IssuesEndpoint.as_view()]\n",
    }
    repo = write(tmp_path / "r", files)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        # The framework calls dispatch, defined on the base class, on the route's class.
        dispatch = place(store, "api.base.Endpoint.dispatch")
        assert dispatch.reached and dispatch.route[0] == "api.issues.IssuesEndpoint"
        assert place(store, "api.base.Endpoint.handle").reached
        # A property is read, not called.
        assert place(store, "api.issues.IssuesEndpoint.title").reached



def test_a_local_function_handed_on_as_a_value_is_reached(tmp_path):
    files = {"cli/__init__.py": "",
             "cli/main.py": ("import logging\nlogger = logging.getLogger(__name__)\n\n"
                             "def run_all():\n    return 1\n\n"
                             "def main():\n    func = run_all\n    logger.info('starting')\n    return func()\n\n"
                             "if __name__ == '__main__':\n    main()\n"),
             "cli/archive.py": "class Archive:\n    def info(self):\n        return 'x'\n"}
    repo = write(tmp_path / "r", files)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        assert place(store, "cli.main.run_all").reached          # through `func = run_all`
        told = {step.node_id for step in walk(store, "cli.main.main")}
        assert "cli.archive.Archive.info" not in told             # logger.info is not Archive.info
