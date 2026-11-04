"""Links the map used to miss, found auditing Sentry's map (4 November 2026).

Each one cut whole parts of the code off the reading tree: calls made inside a
closure were dropped, so a React component's callbacks led nowhere; a default
import pointed at `module.default`, which is no node; `new X()` was not a call;
a lazy route (`import('./page')`) reached nothing.
"""
from __future__ import annotations

import textwrap

import pytest

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from tests.test_hierarchy import write

FILES = {
    "app/util.tsx": """
        export function helper(x: number) { return x + 1; }
        export class Player {
          constructor(a: number) { this.a = a; }
          play() { return helper(1); }
        }
        function Page() { return <div />; }
        export default withTheme(Page);
        function withTheme(c) { return c; }
    """,
    "app/main.tsx": """
        import Page, {Player} from './util';
        import {helper as h} from './util';
        import {lazy} from 'react';
        export function App() {
          const onClick = () => {
            const inner = () => h(2);
            return inner();
          };
          const p = new Player(3);
          const Lazy = lazy(() => import('./other'));
          return <Page onClick={onClick} />;
        }
    """,
    "app/other.tsx": """
        export default function Other() { return null; }
    """,
    "app/barrel.ts": """
        export {helper} from './util';
        export * from './other';
    """,
    "app/viaBarrel.ts": """
        import {helper} from './barrel';
        export function useIt() { return helper(3); }
    """,
    "pkg/__init__.py": "",
    "pkg/mod.py": """
        def outer():
            def _inner():
                def deepest():
                    return helper()
                return deepest()
            run(_inner)
            return _inner()

        def helper():
            return 1

        class C:
            def m(self):
                def cb():
                    return self.n()
                return cb()

            def n(self):
                return 2

        def make():
            class Local:
                def go(self):
                    return helper()
            return Local
    """,
}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    repo = write(tmp_path / "links", {rel: textwrap.dedent(text) for rel, text in FILES.items()})
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        yield store


def edges(store, kind: str) -> set[tuple[str, str]]:
    return {(row["src"], row["dst"]) for row in store.conn.execute(
        "SELECT src, dst FROM edges WHERE kind = ? AND resolved = 1", (kind,))}


class TestPython:
    def test_a_closure_is_named_as_python_names_it_at_any_depth(self, store):
        ids = {row["id"] for row in store.conn.execute("SELECT id FROM nodes WHERE kind = 'function'")}
        assert "pkg.mod.outer.<locals>._inner.<locals>.deepest" in ids
        assert "pkg.mod.make.<locals>.Local.go" in ids

    def test_calls_inside_closures_are_kept(self, store):
        calls = edges(store, "CALLS")
        assert ("pkg.mod.outer", "pkg.mod.outer.<locals>._inner") in calls
        assert ("pkg.mod.outer.<locals>._inner", "pkg.mod.outer.<locals>._inner.<locals>.deepest") in calls
        assert ("pkg.mod.outer.<locals>._inner.<locals>.deepest", "pkg.mod.helper") in calls
        assert ("pkg.mod.make.<locals>.Local.go", "pkg.mod.helper") in calls

    def test_self_inside_a_closure_is_the_methods_self(self, store):
        assert ("pkg.mod.C.m.<locals>.cb", "pkg.mod.C.n") in edges(store, "CALLS")

    def test_a_closure_handed_on_as_a_callback(self, store):
        assert ("pkg.mod.outer", "pkg.mod.outer.<locals>._inner") in edges(store, "REFERS")


class TestJavaScript:
    def test_calls_inside_nested_arrow_functions_are_kept(self, store):
        calls = edges(store, "CALLS")
        assert ("app.main.App.<locals>.onClick", "app.main.App.<locals>.onClick.<locals>.inner") in calls
        assert ("app.main.App.<locals>.onClick.<locals>.inner", "app.util.helper") in calls

    def test_new_is_a_call_that_runs_the_constructor(self, store):
        assert ("app.main.App", "app.util.Player") in edges(store, "CALLS")
        tree = dict(store.conn.execute("SELECT node_id, parent FROM reading_tree"))
        assert tree["app.util.Player.constructor"] == "app.util.Player"

    def test_a_default_import_is_the_node_it_names(self, store):
        refers = edges(store, "REFERS")
        assert ("app.main.App", "app.util.Page") in refers           # through withTheme(Page)
        assert ("app.main.App", "app.main.App.<locals>.onClick") in refers

    def test_a_lazy_import_reaches_the_default_export(self, store):
        assert ("app.main.App", "app.other.Other") in edges(store, "REFERS")

    def test_export_from_a_barrel_leads_to_the_definition(self, store):
        assert ("app.viaBarrel.useIt", "app.util.helper") in edges(store, "CALLS")


def test_a_map_made_by_an_older_parser_is_read_again(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    repo = write(tmp_path / "old", {rel: textwrap.dedent(text) for rel, text in FILES.items()})
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        store.set_meta("parse_version", "1")
        store.conn.execute("DELETE FROM edges WHERE kind = 'CALLS'")
        store.commit()
        report = index_repository(repo, store)
        assert report.files_unchanged == 0
        assert ("app.util.Player.play", "app.util.helper") in edges(store, "CALLS")


def test_every_nested_definition_hangs_from_a_real_node(store):
    dangling = store.conn.execute(
        "SELECT n.id, n.parent FROM nodes n LEFT JOIN nodes p ON p.id = n.parent "
        "WHERE n.kind IN ('function', 'class') AND p.id IS NULL").fetchall()
    assert [tuple(row) for row in dangling] == []
    parent = dict(store.conn.execute("SELECT id, parent FROM nodes"))
    assert parent["pkg.mod.outer.<locals>._inner.<locals>.deepest"] == "pkg.mod.outer.<locals>._inner"
    assert parent["pkg.mod.make.<locals>.Local"] == "pkg.mod.make"
