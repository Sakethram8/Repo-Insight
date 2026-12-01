"""Bare JS/TS imports that a project maps onto its own code (tsconfig paths, workspaces)."""

from __future__ import annotations

import json
import textwrap

import pytest

from repo_insight.parse.js_aliases import apply_alias, js_aliases, read_jsonc
from tests.test_hierarchy import write

pytest.importorskip("tree_sitter_typescript")


def test_tsconfig_with_comments_and_urls_is_read(tmp_path):
    (tmp_path / "tsconfig.json").write_text(textwrap.dedent('''
        {
          "$schema": "http://json.schemastore.org/tsconfig",  // a URL is not a comment
          /* block comment */
          "compilerOptions": {"paths": {"@ui/*": ["./src/ui/*",],},},
        }
    '''), encoding="utf-8")
    data = read_jsonc(tmp_path / "tsconfig.json")
    assert data["$schema"] == "http://json.schemastore.org/tsconfig"
    assert data["compilerOptions"]["paths"] == {"@ui/*": ["./src/ui/*"]}


def test_paths_extends_baseurl_and_workspace_packages(tmp_path):
    write(tmp_path, {
        "tsconfig.base.json": json.dumps({"compilerOptions": {"paths": {"@lib/*": ["./lib/*"]}}}),
        "tsconfig.json": json.dumps({"extends": "./tsconfig.base.json",
                                     "compilerOptions": {"baseUrl": "./src"}}),
        "pnpm-workspace.yaml": "packages:\n  - static/app\n  - 'tests/js'\n",
        "package.json": json.dumps({"name": "root", "dependencies": {
            "sentry": "workspace:@acme/app@*", "react": "18.2.0"}}),
        "static/app/package.json": json.dumps({"name": "@acme/app"}),
        "tests/js/package.json": json.dumps({"name": "sentry-test"}),
    })
    aliases = js_aliases(tmp_path)
    assert apply_alias("sentry/utils/format", aliases) == ["static/app/utils/format"]
    assert apply_alias("sentry", aliases) == ["static/app"]
    assert apply_alias("@acme/app/x", aliases) == ["static/app/x"]
    assert apply_alias("sentry-test/render", aliases) == ["tests/js/render"]
    assert apply_alias("@lib/date", aliases) == ["lib/date"]
    assert apply_alias("components/button", aliases) == ["src/components/button"]   # baseUrl


FILES = {
    "package.json": json.dumps({"name": "root", "dependencies": {"app": "workspace:@acme/app@*"}}),
    "pnpm-workspace.yaml": "packages:\n  - static/app\n",
    "static/app/package.json": json.dumps({"name": "@acme/app"}),
    "static/app/locale.ts": "export function t(text: string) { return text; }\n",
    # An index file: not re-read when something else changes.
    "static/app/views/index.ts": "export {Home} from './home';\n",
    "static/app/views/home.tsx": textwrap.dedent('''
        import {t} from 'app/locale';
        export function Home() { return t('hello'); }
    '''),
    "static/app/views/home.spec.tsx": textwrap.dedent('''
        import {Home} from 'app/views/home';
        it('renders', () => { Home(); });
    '''),
}


def test_an_aliased_import_is_a_call_into_the_project(tmp_path):
    from repo_insight.indexer import index_repository
    from repo_insight.store import GraphStore
    repo = write(tmp_path / "repo", FILES)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        edge = store.conn.execute(
            "SELECT external FROM edges WHERE kind = 'CALLS' AND src LIKE '%home.Home' "
            "AND dst LIKE '%locale.t'").fetchone()
        assert edge is not None and edge["external"] == 0
        assert not store.conn.execute(
            "SELECT 1 FROM boundaries WHERE kind = 'library' AND target LIKE 'app/%'").fetchone()

        # Edit only the importer: the unchanged target must still resolve.
        (repo / "static/app/views/home.tsx").write_text(FILES["static/app/views/home.tsx"] + "\n// edit\n", encoding="utf-8")
        report = index_repository(repo, store)
        assert report.files_parsed == 1
        edge = store.conn.execute(
            "SELECT external FROM edges WHERE kind = 'CALLS' AND src LIKE '%home.Home' "
            "AND dst LIKE '%locale.t'").fetchone()
        assert edge is not None and edge["external"] == 0


def test_react_spec_files_are_tests(tmp_path):
    from repo_insight.indexer import _is_test_path
    for path in ("static/app/a.spec.tsx", "x/b.test.jsx", "c.test.mjs", "d.spec.ts", "e_test.py"):
        assert _is_test_path(path), path
    assert not _is_test_path("static/app/inspector.tsx")
