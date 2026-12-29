"""Calls through values in TypeScript and JavaScript, and imports through a project's own
paths. Against the TypeScript compiler's references on six repositories the map had 71% of
callers before this; each case below is one it missed."""
from __future__ import annotations

import pytest

pytest.importorskip("tree_sitter_typescript")

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from tests.test_value_types import build, links

API = """
export interface Store { find(id: string): Item }
export type Item = { client: Client; onDone: () => void };
export type Either = Client | Sub;
export class Client {
  private cache: Map<string, Client[]> = new Map();
  constructor(private readonly parent: Client | null) {}
  get size() { return 1 }
  ping() { return this.cache.get("a")!.map((c) => c.pong()) }
  pong = () => { return this.parent?.size }
  static make(): Client { return new Client(null) }
  close() {}
}
export class Sub extends Client { close() { super.close() } }
export const client = new Client(null);
export const api = { list: async () => 1, get(id: string) { return id }, client };
export function useClient() { return client }
export async function load(): Promise<Client[]> { return [client] }
"""
IMPORTS = ('import { memo, forwardRef, useRef, useMemo } from "react";\n'
           'import { api, client, Client, Sub, useClient, load, type Store, type Either } from "@/lib/api";\n'
           'import * as lib from "@/lib/api.js";\n')
FILES = {"web/tsconfig.json": '{"files": [], "references": [{"path": "./tsconfig.app.json"}]}',
         "web/tsconfig.app.json": '{"compilerOptions": {"paths": {"@/*": ["./src/*"]}}}',
         "web/src/lib/api.ts": API,
         "web/src/dialog.tsx": "export function open() {}\nexport function Dialog() { return null }\n"}
A, PAGE = "web.src.lib.api.", "web.src.page"
BODIES = [
    ("client.ping();", "Client.ping", "CALLS"),
    ("lib.client.pong();", "Client.pong", "CALLS"),
    ("api.list();", "api.list", "CALLS"),
    ("register(api.get);", "api.get", "REFERS"),
    ("register(client.pong);", "Client.pong", "REFERS"),
    ("return Client.make().size;", "Client.size", "CALLS"),
    ("const mine = useClient(); mine.ping();", "Client.ping", "CALLS"),
    ("const x = useRef<Client>(null); x.current?.close();", "Client.close", "CALLS"),
    ("const x = useMemo(() => new Client(null), []); x.close();", "Client.close", "CALLS"),
    ("for (const one of await load()) one.ping();", "Client.ping", "CALLS"),
    ("(await load()).filter(Boolean).forEach((one) => one.ping());", "Client.ping", "CALLS"),
    ("load().then((all) => all[0].ping());", "Client.ping", "CALLS"),
    ("[1].map((n) => new Client(null)).forEach((c) => c.ping());", "Client.ping", "CALLS"),
    ("if (x instanceof Sub) x.close();", "Sub.close", "CALLS"),
    ("(x as Client).close();", "Client.close", "CALLS"),
    ("const { store } = x as { store: Store }; const s: Store = store; s.find('a').client.ping();",
     "Client.ping", "CALLS"),
]


@pytest.mark.parametrize("body,target,kind", BODIES, ids=[body[:45] for body, _, _ in BODIES])
def test_a_call_through_a_value_reaches_its_method(tmp_path, body, target, kind):
    build(tmp_path, {**FILES, "web/src/page.tsx": f"{IMPORTS}export async function run(x: unknown) {{ {body} }}\n"})
    assert links(tmp_path, kind).get((f"{PAGE}.run", A + target)) is True


def test_inside_a_class(tmp_path):
    build(tmp_path, FILES)
    found = links(tmp_path)
    assert (A + "Client.ping", A + "Client.pong") in found          # through Map<string, Client[]>
    assert (A + "Client.pong", A + "Client.size") in found          # a getter, through `private readonly parent`
    assert (A + "Sub.close", A + "Client.close") in found


def test_components_wrapped_and_destructured(tmp_path):
    build(tmp_path, {**FILES, "web/src/page.tsx": IMPORTS + """
type Props = { store: Store; client: Client };
export const Row = memo(forwardRef<HTMLDivElement, Props>(({ client }: Props, ref) => { client.ping(); return <p /> }));
export const Page = ({ store, client: c }: Props) => { c.close(); return <Row /> };
export const Card: React.FC<Props> = ({ client }) => { client.pong(); return null };
const routes = [{ element: <Page />, make: Card }];
"""})
    calls, uses = links(tmp_path), links(tmp_path, "REFERS")
    assert (f"{PAGE}.Row", A + "Client.ping") in calls
    assert (f"{PAGE}.Page", A + "Client.close") in calls
    assert (f"{PAGE}.Card", A + "Client.pong") in calls
    assert {(f"{PAGE}.Page", f"{PAGE}.Row"), (PAGE, f"{PAGE}.Page"), (PAGE, f"{PAGE}.Card")} <= set(uses)


def test_each_callback_has_names_of_its_own(tmp_path):
    # Sixty `m`s in one registry, a `made` in every test: each is another value.
    build(tmp_path, {**FILES, "web/src/page.tsx": IMPORTS + """
const registry = [
  { load: () => import("./dialog").then((m) => ({ default: m.Dialog })) },
  { load: () => import("@/lib/api").then((m) => ({ default: m.useClient })) },
];
it("a", () => { const made = new Client(null); made.ping(); });
it("b", async () => { const made = new Sub(null); made.close(); const { open } = await import("./dialog"); open(); });
"""})
    calls, uses = links(tmp_path), links(tmp_path, "REFERS")
    assert {(PAGE, "web.src.dialog.Dialog"), (PAGE, A + "useClient")} <= set(uses)
    assert calls[PAGE, A + "Client.ping"] is True and calls[PAGE, A + "Sub.close"] is True
    assert (PAGE, "web.src.dialog.open") in calls
    assert (PAGE, A + "Client.close") not in calls
    with GraphStore.open(tmp_path) as store:
        assert not store.conn.execute("SELECT 1 FROM value_facts WHERE name LIKE '%m@%'").fetchone()


def test_either_of_two_types_is_inferred(tmp_path):
    build(tmp_path, {**FILES, "web/src/page.tsx": IMPORTS + "export function run(x: Either) { x.close() }\n"})
    found = links(tmp_path)
    assert found[f"{PAGE}.run", A + "Client.close"] is False and found[f"{PAGE}.run", A + "Sub.close"] is False


def test_names_no_call_could_write_are_not_functions(tmp_path):
    build(tmp_path, {"a.js": "function hit() {}\nexport const on = { 'page.open'() { hit() }, [k]() { hit() }, go() { hit() } };\n"})
    with GraphStore.open(tmp_path) as store:
        assert {row["id"] for row in store.conn.execute("SELECT id FROM nodes WHERE kind = 'function'")} == {"a.hit", "a.on.go"}


def test_a_method_name_is_not_guessed_across_languages(tmp_path):
    build(tmp_path, {"m.py": "class Report:\n    def render_page(self): ...\n",
                     "a.js": "export function run(x) { x.render_page() }\n"})
    assert ("a.run", "m.Report.render_page") not in links(tmp_path)


@pytest.mark.parametrize("config,files,specifier", [
    ("apps/shop/tsconfig.json", {"apps/shop/src/db.ts": ""}, "@/db"),
    ("apps/shop/vite.config.ts", {"apps/shop/src/db.ts": ""}, "@/db"),            # alias declared in code
    ("tsconfig.json", {"apps/shop/src/db.ts": ""}, "./db.js"),                    # what db.ts compiles to
])
def test_imports_through_the_projects_paths(tmp_path, config, files, specifier):
    paths = '{"compilerOptions": {"paths": {"@/*": ["./src/*"]}}}' if config.startswith("apps") else "{}"
    build(tmp_path, {config: paths if config.endswith(".json") else "export default {}\n",
                     "apps/shop/src/db.ts": "export function connect() {}\n",
                     "apps/shop/src/main.ts": f'import {{ connect }} from "{specifier}";\nexport function go() {{ connect() }}\n'})
    assert ("apps.shop.src.main.go", "apps.shop.src.db.connect") in links(tmp_path)


@pytest.mark.parametrize("old,new", [
    ("return client }\nexport async", "return api }\nexport async"),
    ("close() {}\n}", "shut() {}\n}"),
    ("get size()", "size()"),
    ("client: Client;", "client: Store;"),
])
def test_an_update_ends_where_a_fresh_build_does(tmp_path, old, new):
    use = IMPORTS + ("export async function run(s: Store) { useClient().ping(); s.find('a').client.close();\n"
                     "  return Client.make().size }\n")
    build(tmp_path, {**FILES, "web/src/page.tsx": use})
    path = tmp_path / "web/src/lib/api.ts"
    for before, after in ((old, new), (new, old)):
        assert before in path.read_text()
        path.write_text(path.read_text().replace(before, after, 1))
        index_repository(tmp_path)
        updated = [links(tmp_path, kind) for kind in ("CALLS", "REFERS", "DISPATCHES")]
        index_repository(tmp_path, rebuild=True)
        assert updated == [links(tmp_path, kind) for kind in ("CALLS", "REFERS", "DISPATCHES")]


def test_overload_signatures_do_not_take_the_methods_place(tmp_path):
    # zod's Doc.write: the plain id, and so every caller, went to an empty signature.
    build(tmp_path, {"doc.ts": """
        export class Doc {
          write(fn: () => void): void;
          write(line: string): void;
          write(arg: any) { return arg }
        }
        export abstract class Shape { abstract area(): number }
        export function use(doc: Doc) { doc.write("x") }
        """})
    assert links(tmp_path)[("doc.use", "doc.Doc.write")] is True
    with GraphStore.open(tmp_path) as store:
        found = {row["id"]: row["start_line"] for row in store.conn.execute("SELECT id, start_line FROM nodes WHERE kind = 'function'")}
    assert found["doc.Doc.write"] == 4 and "doc.Doc.write~2" not in found and "doc.Shape.area" in found


LIB = """
export class Client { ping() { return 1 } }
export class Api { write(s: string) { return s } }
export function helper() { return 1 }
export const arrow = () => 2
export function stream(c: Client, cb: (stream: Api) => Promise<void>) { return cb(new Api()) }
export const both = (cb: (c: Client, api: Api) => void, onError?: (e: Error, api: Api) => void) => cb(new Client(), new Api())
"""


def test_a_callback_is_given_what_the_function_says(tmp_path):
    # hono: stream(c, async (stream) => { await stream.write('Hello') })
    build(tmp_path, {"lib.ts": LIB, "use.ts": """
        import { stream, both, Client } from "./lib"
        export function one(c: Client) { return stream(c, async (s) => { await s.write("x") }) }
        export function two() { both((c) => { c.ping() }) }
        export function three() { both(() => {}, (e, api) => { api.write("y") }) }
        export function four() { both((c: any) => { c.write() }) }
        """})
    found = links(tmp_path)
    assert found[("use.one", "lib.Api.write")] is True
    assert found[("use.two", "lib.Client.ping")] is True
    assert found[("use.three", "lib.Api.write")] is True
    assert ("use.four", "lib.Api.write") not in found and ("use.four", "lib.Client.ping") not in found


def test_names_taken_out_of_a_module_are_its_functions(tmp_path):
    # hono: const { defaultPlugin, redirectPlugin } = plugins
    build(tmp_path, {"lib.ts": LIB, "use.ts": """
        import * as lib from "./lib"
        const { helper: renamed, arrow } = lib
        const again = lib.helper
        export function one() { return renamed() }
        export function two() { return arrow() }
        export function three() { return again() }
        export function four(arrow: () => number) { return arrow() }
        """})
    found = links(tmp_path)
    assert found[("use.one", "lib.helper")] is found[("use.two", "lib.arrow")] is found[("use.three", "lib.helper")] is True
    assert ("use.four", "lib.arrow") not in found


def test_a_class_made_inside_a_function_keeps_its_methods(tmp_path):
    # nest: every interceptor is a class inside a mixin function.
    build(tmp_path, {"lib.ts": LIB, "mix.ts": """
        import { helper, Client } from "./lib"
        export function First(c: Client) {
          class Inner { run() { return this.other() } other() { return c.ping() } }
          return Inner
        }
        export function Second() { class Inner { run() { return helper() } } return Inner }
        """})
    found = links(tmp_path)
    assert found[("mix.First.<locals>.Inner.run", "mix.First.<locals>.Inner.other")] is True
    assert found[("mix.First.<locals>.Inner.other", "lib.Client.ping")] is True
    assert found[("mix.Second.<locals>.Inner.run", "lib.helper")] is True
