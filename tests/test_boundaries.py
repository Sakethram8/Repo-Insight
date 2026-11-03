"""Entry points and exit points: where control arrives from outside, and where it leaves."""

from __future__ import annotations

import textwrap

import pytest

from repo_insight.boundaries import classify_exit, stored
from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from tests.test_hierarchy import write


@pytest.fixture
def app_store(tmp_path):
    files = {
        "pyproject.toml": """
            [project]
            name = "shop"
            [project.scripts]
            shop = "shop.cli:main"
        """,
        "shop/__init__.py": """
            from shop.pricing import basket_total, export
            __all__ = ["basket_total", "version"]
            def version():
                return "1"
            def _private():
                return 0
        """,
        "shop/money/__init__.py": """
            from shop.money.cents import to_cents
        """,
        "shop/money/cents.py": """
            def to_cents(value):
                return int(value * 100)
            def helper():
                return 0
        """,
        "shop/pricing.py": """
            import json
            import logging
            import subprocess
            import requests
            _LOGGER = logging.getLogger(__name__)

            def basket_total(prices):
                _LOGGER.debug("totalling")
                return round(sum(prices), 2)

            def export(path, data):
                with open(path, "w") as handle:
                    handle.write(json.dumps(data))
                subprocess.run(["sync"])
                return requests.post("https://example.com", json=data)
        """,
        "shop/cli.py": """
            import click
            from shop.pricing import basket_total

            @click.command()
            def main():
                print(basket_total([1, 2]))

            if __name__ == "__main__":
                main()
        """,
        "shop/web.py": """
            from flask import Flask
            app = Flask(__name__)
            cache = {}

            @app.route("/total")
            def total():
                return "0"

            @property
            def not_a_route(self):
                return 1
        """,
        "shop/tasks.py": """
            from celery import shared_task

            @shared_task
            def nightly():
                return 1
        """,
        "shop/management/commands/reprice.py": """
            from django.core.management.base import BaseCommand

            class Command(BaseCommand):
                def handle(self, *args, **options):
                    return None
        """,
        "shop/views.py": """
            def checkout(request):
                return None
            class Basket:
                @classmethod
                def as_view(cls):
                    return cls
            def prefixed(patterns):
                return patterns
        """,
        "shop/urls.py": """
            from django.urls import path
            from shop import views
            from shop.views import checkout, prefixed
            urlpatterns = prefixed([path("checkout/", checkout), path("basket/", views.Basket.as_view())])
        """,
        "shop/templatetags/shop_urls.py": """
            from shop.views import checkout
            HANDLERS = [checkout]
        """,
        "shop/player.py": """
            def command(func):
                return func
            class Player:
                @command
                def play(self):
                    return 1
        """,
        "tests/test_pricing.py": """
            import subprocess
            from shop.pricing import basket_total
            def test_total():
                subprocess.run(["true"])
                assert basket_total([1]) == 1
        """,
    }
    repo = write(tmp_path / "shop-repo", {rel: textwrap.dedent(text) for rel, text in files.items()})
    store = GraphStore.open(repo)
    index_repository(repo, store)
    yield store
    store.close()


def entries(store, kind):
    return {b.node_id: b for b in stored(store, "entry", [kind])}


def exits(store, node_id):
    return {(b.kind, b.target) for b in stored(store, "exit") if b.node_id == node_id}


class TestEntryPoints:
    def test_a_declared_console_script(self, app_store):
        found = entries(app_store, "console")
        assert set(found) == {"shop.cli.main"}
        assert "shop = shop.cli:main" in found["shop.cli.main"].evidence

    def test_the_main_guard_names_what_it_calls(self, app_store):
        assert set(entries(app_store, "script")) == {"shop.cli.main"}

    def test_command_line_commands(self, app_store):
        # Player.play's `@command` is the project's own decorator, not click's.
        assert set(entries(app_store, "cli")) == {
            "shop.cli.main", "shop.management.commands.reprice.Command.handle"}

    def test_web_routes_from_decorators_and_urlconfs(self, app_store):
        found = entries(app_store, "route")
        # Not prefixed(): called in the URLconf, it builds patterns. Not shop_urls.py.
        assert set(found) == {"shop.web.total", "shop.views.checkout", "shop.views.Basket"}
        assert found["shop.web.total"].evidence.startswith('@app.route("/total")')
        assert "shop/urls.py" in found["shop.views.checkout"].evidence

    def test_background_handlers(self, app_store):
        assert set(entries(app_store, "handler")) == {"shop.tasks.nightly"}

    def test_the_packages_public_surface(self, app_store):
        # Several names from one module share an import edge; each is an entry point.
        # Subpackages count too: shop.money re-exports to_cents (not helper).
        assert set(entries(app_store, "api")) == {
            "shop.pricing.basket_total", "shop.pricing.export", "shop.version",
            "shop.money.cents.to_cents"}

    def test_tests_are_their_own_kind(self, app_store):
        assert set(entries(app_store, "test")) == {"tests.test_pricing.test_total"}


class TestExitPoints:
    def test_effects_are_sorted_by_where_they_go(self, app_store):
        assert exits(app_store, "shop.pricing.export") == {
            ("filesystem", "open"), ("process", "subprocess.run"), ("network", "requests.post")}

    def test_a_modules_logger_is_output(self, app_store):
        assert exits(app_store, "shop.pricing.basket_total") == {("output", "_LOGGER.debug")}

    def test_tests_and_first_party_calls_are_not_exits(self, app_store):
        assert exits(app_store, "tests.test_pricing.test_total") == set()
        assert not [b for b in stored(app_store, "exit") if b.target.startswith("shop.")]

    @pytest.mark.parametrize("target,imported,kind", [
        ("socket.create_connection", set(), "network"),
        ("os.path.exists", set(), "filesystem"),
        ("os.path.join", set(), None),              # string arithmetic, not a file access
        ("json.dumps", {"json"}, None),             # pure standard library
        ("len", set(), None),
        ("conn.cursor", set(), None),               # an untyped object: maybe first-party
        ("yaml.safe_load", {"yaml"}, "library"),    # third-party, not one of the effect kinds
        ("sqlalchemy.orm.Session.execute", {"sqlalchemy"}, "database"),
    ])
    def test_classify(self, target, imported, kind):
        assert classify_exit(target, imported) == kind


def test_rebuilt_when_the_rules_change_even_if_no_file_did(app_store, tmp_path):
    repo = app_store.repo_root
    app_store.conn.execute("DELETE FROM boundaries")
    app_store.set_meta("boundaries_version", "0")
    app_store.commit()
    index_repository(repo, app_store)
    assert entries(app_store, "console")


def test_class_views_with_an_inherited_as_view_are_each_a_route(tmp_path):
    # Every endpoint's as_view() lands on the base class's method; each is still a route.
    files = {
        "api/__init__.py": "",
        "api/base.py": "class Endpoint:\n    @classmethod\n    def as_view(cls):\n        return cls\n",
        "api/endpoints.py": ("from api.base import Endpoint\n\n"
                             "class IssuesEndpoint(Endpoint):\n    def get(self):\n        return 1\n\n"
                             "class EventsEndpoint(Endpoint):\n    def get(self):\n        return 2\n"),
        "api/urls.py": ("from api.endpoints import EventsEndpoint, IssuesEndpoint\n"
                        "urlpatterns = [IssuesEndpoint.as_view(), EventsEndpoint.as_view()]\n"),
    }
    repo = write(tmp_path / "r", {rel: text for rel, text in files.items()})
    store = GraphStore.open(repo)
    index_repository(repo, store)
    assert {"api.endpoints.IssuesEndpoint", "api.endpoints.EventsEndpoint"} <= set(entries(store, "route"))
    assert "api.base.Endpoint" not in entries(store, "route")
    store.close()


def test_a_projects_own_task_wrapper_is_a_handler(tmp_path):
    files = {"jobs/__init__.py": "",
             "jobs/base.py": "def instrumented_task(**options):\n    return lambda f: f\n",
             "jobs/cleanup.py": ("from jobs.base import instrumented_task\n\n"
                                 "@instrumented_task(name='jobs.cleanup')\ndef cleanup():\n    return 1\n")}
    repo = write(tmp_path / "r", files)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        assert "jobs.cleanup.cleanup" in entries(store, "handler")


def test_a_workspace_packages_main_is_an_entry_point(tmp_path):
    import json as _json
    pytest.importorskip("tree_sitter_typescript")
    files = {"package.json": _json.dumps({"name": "root"}),
             "pnpm-workspace.yaml": "packages:\n  - static/app\n",
             "static/app/package.json": _json.dumps({"name": "@acme/app", "main": "./index.tsx"}),
             "static/app/index.tsx": "import {start} from './boot';\nstart();\n",
             "static/app/boot.ts": "export function start() { return 1; }\n"}
    repo = write(tmp_path / "r", files)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        found = entries(store, "api")
        # index.tsx is the package's module, as __init__.py is in Python.
        assert found["static.app"].evidence == "main in static/app/package.json"
