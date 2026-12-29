"""Bare JS/TS imports that a project maps onto its own code (tsconfig paths, workspaces)."""

from __future__ import annotations

import json
import textwrap

import pytest

from repo_insight.parse.js_aliases import apply_alias, js_aliases, read_jsonc
from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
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
    assert apply_alias("@acme/app/x", aliases) == ["static/app/x", "static/app/src/x"]
    assert apply_alias("sentry-test/render", aliases) == ["tests/js/render", "tests/js/src/render"]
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


@pytest.mark.parametrize("pattern", [".", "./", "", "../outside", "/abs", "a**", "!packages/skip"])
def test_a_workspace_pattern_that_names_no_folder_does_not_stop_the_index(tmp_path, pattern):
    # honojs/hono lists "." among its pnpm packages; pathlib raises IndexError on it.
    (tmp_path / "packages/core").mkdir(parents=True)
    (tmp_path / "packages/core/package.json").write_text('{"name": "@acme/core"}')
    (tmp_path / "package.json").write_text('{"name": "acme", "dependencies": []}')
    (tmp_path / "pnpm-workspace.yaml").write_text(f"packages:\n  - '{pattern}'\n  - './packages/*'\n")
    assert ("@acme/core", ["packages/core", "packages/core/src"]) in js_aliases(tmp_path)


def test_a_name_re_exported_from_a_file_that_starts_with_it(tmp_path):
    # TanStack/query: index.ts re-exports createQueries from createQueries.svelte.ts, so the
    # full name starts with its own alias; replacing it again and again never ended.
    write(tmp_path, {
        "src/createQueries.svelte.ts": "export function createQueries() { return 1 }\n",
        "src/index.ts": "export { createQueries } from './createQueries.svelte.js'\n",
        "use.ts": "import { createQueries } from './src'\nexport function use() { return createQueries() }\n",
    })
    from repo_insight.indexer import index_repository
    from repo_insight.store import GraphStore
    with GraphStore.open(tmp_path) as store:
        index_repository(tmp_path, store)
        found = store.conn.execute("SELECT dst FROM edges WHERE kind = 'CALLS' AND src = 'use.use' "
                                   "AND external = 0").fetchall()
    assert [row["dst"] for row in found] == ["src.createQueries.svelte.createQueries"]


def test_a_package_of_the_workspace_opens_its_source_through_its_exports(tmp_path):
    # colinhacks/zod and TanStack/query import each other's packages by name; the files the
    # manifests name are built ones, which a checkout does not have.
    write(tmp_path, {
        "package.json": '{"name": "root", "workspaces": ["packages/*"]}',
        "packages/core/package.json": """{"name": "@acme/core", "exports": {
            ".": {"types": "./dist/index.d.ts", "import": "./dist/esm/index.js"},
            "./v4": {"import": "./dist/v4/index.js"}, "./parts/*": "./dist/parts/*.js"}}""",
        "packages/core/src/index.ts": "export function first() { return 1 }\n",
        "packages/core/src/v4/index.ts": "export function second() { return 2 }\n",
        "packages/core/src/parts/small.ts": "export function third() { return 3 }\n",
        "packages/old/package.json": '{"name": "old", "main": "lib/main.js"}',
        "packages/old/src/main.ts": "export function fourth() { return 4 }\n",
        "packages/app/package.json": '{"name": "app"}',
        "packages/app/src/use.ts": """
            import { first } from '@acme/core'
            import * as v4 from '@acme/core/v4'
            import { third } from '@acme/core/parts/small'
            import { fourth } from 'old'
            export function use() { return first() + v4.second() + third() + fourth() }
            """,
    })
    from repo_insight.indexer import index_repository
    from repo_insight.store import GraphStore
    with GraphStore.open(tmp_path) as store:
        index_repository(tmp_path, store)
        found = {row["dst"].rpartition(".")[2] for row in store.conn.execute(
            "SELECT dst FROM edges WHERE kind = 'CALLS' AND src LIKE '%.use' AND external = 0")}
    assert found == {"first", "second", "third", "fourth"}


LIBRARY = {
    "index.ts": 'export * from "./classic/index.js"\n',
    "classic/index.ts": 'import * as z from "./external.js"\nexport * from "./external.js"\nexport { z, z as default }\n',
    "classic/external.ts": 'export * as core from "../core/index.js"\nexport * from "./schemas.js"\n',
    "classic/schemas.ts": "export function text() { return 1 }\nexport function _email() { return 2 }\n",
    "core/index.ts": "export function deep() { return 1 }\n",
    "use.ts": """
        import * as z from "."
        import { text } from "./index.js"
        import { z as y } from "./classic/index.js"
        import whole from "./classic/index.js"
        export function one() { return z.text() }
        export function two() { return text() }
        export function three() { return y.text() }
        export function four() { return z.core.deep() }
        export function five() { return z._email() }
        export function six() { return whole.text() }
        """,
}


def _calls(root, **options):
    from repo_insight.indexer import index_repository
    from repo_insight.store import GraphStore
    with GraphStore.open(root) as store:
        index_repository(root, store, **options)
        return {(row["src"], row["dst"]) for row in store.conn.execute(
            "SELECT src, dst FROM edges WHERE kind = 'CALLS' AND external = 0")}


def test_a_chain_of_star_exports_reaches_the_function(tmp_path):
    # Every `z.string()` of colinhacks/zod goes through three `export *`.
    write(tmp_path, LIBRARY)
    text, deep = "classic.schemas.text", "core.deep"
    assert _calls(tmp_path) == {("use.one", text), ("use.two", text), ("use.three", text), ("use.four", deep),
                                ("use.five", "classic.schemas._email"), ("use.six", text)}


def test_a_name_added_at_the_end_of_a_chain_of_exports_arrives(tmp_path):
    write(tmp_path, {**LIBRARY, "use.ts": 'import * as z from "."\nexport function use() { return z.added() }\n'})
    assert not _calls(tmp_path)
    (tmp_path / "classic/schemas.ts").write_text(LIBRARY["classic/schemas.ts"] + "export function added() { return 3 }\n")
    (tmp_path / "use.ts").write_text('import * as z from "."\nexport function use() { return z.added() + 1 }\n')
    assert _calls(tmp_path) == {("use.use", "classic.schemas.added")} == _calls(tmp_path, rebuild=True)
    # Only the importer changes: the chain is read from the stored map.
    (tmp_path / "use.ts").write_text('import * as z from "."\nexport function use() { return z.text() }\n')
    assert _calls(tmp_path) == {("use.use", "classic.schemas.text")}


def test_an_index_file_at_the_top_of_the_repository_has_a_name(tmp_path):
    write(tmp_path, {"index.js": "export function main() { return helper() }\nfunction helper() { return 1 }\n",
                     "use.js": 'import { main } from "."\nexport function use() { return main() }\n'})
    assert _calls(tmp_path) == {("index.main", "index.helper"), ("use.use", "index.main")}


def test_an_export_under_another_name(tmp_path):
    # zod v3: const numberType = ZodNumber.create; export { numberType as number }
    write(tmp_path, {"types.ts": """
        export class Num { static create = (): Num => { return new Num() }; lt(n: number) { return n } }
        const numberType = Num.create
        function inner() { return 1 }
        export { numberType as number, inner as outer }
        """, "external.ts": 'export * from "./types"\n', "index.ts": 'import * as z from "./external"\nexport { z }\n',
        "use.ts": """
        import { z } from "."
        import { outer } from "./types"
        export function one() { return z.number().lt(5) }
        export function two() { return outer() }
        export function three() { return z.outer() }
        """})
    assert _calls(tmp_path) >= {("use.one", "types.Num.create"), ("use.one", "types.Num.lt"),
                                ("use.two", "types.inner"), ("use.three", "types.inner")}


@pytest.mark.parametrize("files, path, after, old, new", [
    ({"pkg/__init__.py": "from .a import run\n", "pkg/a.py": "def run(): return 1\n", "pkg/b.py": "def run(): return 2\n",
      "use.py": "from pkg import run\nimport pkg\ndef one(): return run()\ndef two(): return pkg.run()\n"},
     "pkg/__init__.py", "from .b import run\n", "pkg.a.run", "pkg.b.run"),
    ({"lib/index.ts": "export { run } from './a'\n", "lib/a.ts": "export function run() { return 1 }\n",
      "lib/b.ts": "export function run() { return 2 }\n", "top.ts": "export * from './lib'\n",
      "use.ts": "import { run } from './top'\nimport * as lib from './lib'\n"
                "export function one() { return run() }\nexport function two() { return lib.run() }\n"},
     "lib/index.ts", "export { run } from './b'\n", "lib.a.run", "lib.b.run"),
])
def test_an_export_that_now_means_something_else(tmp_path, files, path, after, old, new):
    # Only the package file changed: its importers kept their link to the old function.
    write(tmp_path, files)
    assert _calls(tmp_path) == {("use.one", old), ("use.two", old)}
    (tmp_path / path).write_text(after)
    assert _calls(tmp_path) == {("use.one", new), ("use.two", new)}


def test_a_packages_own_names_open_its_files(tmp_path):
    """package.json "imports": the source may stand under any condition, or be found from the built file."""
    from repo_insight.parse.js_aliases import ProjectAliases
    (tmp_path / "web").mkdir()
    (tmp_path / "package.json").write_text(json.dumps({"imports": {
        "#utils": {"own-ts": "./src/utils/index.ts", "default": "./dist/utils.js"}, "#dep": "left-pad"}}))
    (tmp_path / "web/package.json").write_text(json.dumps({"imports": {"#lib/*": "./src/lib/*.js", "#utils": "./own.js"}}))
    aliases = ProjectAliases(tmp_path, ["src/a.ts", "web/src/b.ts"])
    assert "src/utils/index.ts" in list(aliases.candidates("#utils", "src/a.ts"))
    assert next(iter(aliases.candidates("#utils", "web/src/b.ts"))) == "web/own.js"
    assert "web/src/lib/x" in list(aliases.candidates("#lib/x", "web/src/b.ts"))
    assert not list(aliases.candidates("#dep", "src/a.ts"))


def test_a_folder_named_like_an_exported_function_keeps_its_links(tmp_path):
    root = write(tmp_path / "r", {
        "src/index.ts": "export {compile} from './compile/compile.js';\n",
        "src/compile/compile.ts": "import {Node} from './data/node.js';\nexport function compile() { return Node.make(1); }\n",
        "src/compile/data/node.ts": "export class Node {\n  static make(x: number) { return new Node(); }\n}\n",
        "src/main.ts": "import {compile} from './index.js';\nexport function go() { return compile(); }\n"})
    with GraphStore.open(root) as store:
        index_repository(root, store)
        calls = {(e["src"], e["dst"]) for e in store.conn.execute("SELECT src, dst FROM edges WHERE kind = 'CALLS'")}
    assert ("src.compile.compile.compile", "src.compile.data.node.Node.make") in calls
    assert ("src.main.go", "src.compile.compile.compile") in calls
