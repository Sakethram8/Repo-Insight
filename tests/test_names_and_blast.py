"""What a model writes for a name, and what depends on a symbol. Failing on a spelling, or
hiding a call the map is unsure of, sends the model back to grep."""
from __future__ import annotations

import textwrap

import pytest

from repo_insight.indexer import index_repository
from repo_insight.mcp import client_tool_definitions, dispatch
from repo_insight.mcp.service import RepoInsightService
from repo_insight.mcp.workflow import OLD_NAMES, blast_radius, read_symbol
from tests.test_hierarchy import write
from tests.test_value_types import build, links

FILES = {
    "shop/__init__.py": "",
    "shop/pricing.py": """
        def _render_total(items):
            return sum(items)


        def checkout(items):
            return _render_total(items)


        def receipt(items):
            return checkout(items)
        """,
    "shop/models.py": """
        class Item:
            def price_of(self):
                return 1

            def save(self):
                return self.price_of()


        class Book(Item):
            pass
        """,
    "shop/orders.py": """
        class Order:
            def save(self):
                return 2


        def export(thing):
            return thing.price_of()


        def store(thing):
            return thing.save()
        """,
    "tests/test_pricing.py": """
        from shop.pricing import checkout


        def make_items():
            return checkout([0])


        def test_checkout():
            assert checkout([1, 2]) == 3
        """,
}


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    root = tmp_path_factory.mktemp("names")
    write(root, {name: textwrap.dedent(text).lstrip() for name, text in FILES.items()})
    index_repository(root)
    return RepoInsightService(root)


@pytest.mark.parametrize("written", [
    "shop.pricing._render_total", "_render_total", "render_total", "_render_total()", "_render_total(items)",
    "`_render_total`", "renderTotal", "pricing.render_total", "src.shop.pricing._render_total",
    "shop/pricing.py::_render_total", "shop/pricing.py:_render_total", "shop/pricing.py#render_total",
    "pricing.py::_render_total", "./shop/pricing.py::_render_total", "/work/repo/shop/pricing.py::_render_total",
    "shop\\pricing.py::_render_total", "shop/pricing.py:2", "shop/pricing.py:1-2",
])
def test_a_name_is_found_however_it_is_written(service, written):
    assert read_symbol(service, written).startswith("shop.pricing._render_total | function"), written


@pytest.mark.parametrize("written, expected", [
    ("shop/models.py::Item.price_of", "shop.models.Item.price_of"), ("shop/models.py::Item::price_of", "shop.models.Item.price_of"),
    ("Item.priceOf", "shop.models.Item.price_of"), ("pricing.py", "shop.pricing"), ("shop/pricing.py", "shop.pricing"),
    ("shop/pricing.py:3", "shop.pricing"),
])
def test_methods_and_files(service, written, expected):
    assert read_symbol(service, written).startswith(f"{expected} | "), written


@pytest.mark.parametrize("written", ["nothing_like_this", "shop/none.py::checkout", "shop/pricing.py:zz_none", "x", "()", "::", "%", "_"])
def test_a_wrong_name_is_an_error_that_says_what_to_do(service, written):
    said = read_symbol(service, written)
    assert said.startswith("error: ") and ("did you mean" in said or "codebase_search" in said), said


def test_a_wrong_prefix_or_near_name_is_offered_not_assumed(service):
    assert "did you mean: shop.pricing._render_total" in read_symbol(service, "billing._render_total")
    assert "shop.pricing._render_total" in read_symbol(service, "_render_totals")


def test_a_shared_name_says_so(service):
    for tool in (read_symbol, blast_radius):
        said = tool(service, "save")
        assert "others with this name (" in said and said.count(".save") >= 2, said
        assert "others with this name" not in tool(service, "shop.orders.Order.save")


def test_blast_radius_has_direct_users_further_ones_and_a_run_command(service):
    said = blast_radius(service, "_render_total")
    assert "- shop.pricing.checkout (shop/pricing.py:6)" in said
    assert "# indirect: these do not use it themselves" in said and "receipt" in said
    assert "tests/test_pricing.py::test_checkout" in said.split("run: ")[1]
    assert "make_items" not in said.split("run: ")[1]                       # a helper is not a test


def test_blast_radius_lists_calls_it_cannot_be_sure_of(service):
    # save() is a common name, and two classes here have one: `thing.save()` could be either.
    possible = blast_radius(service, "shop.models.Item.save").split("# possible users:")[1]
    assert "shop/orders.py:11" in possible and "check them" in possible


def test_a_call_only_one_class_can_answer_is_linked_and_marked_as_inferred(service):
    said = blast_radius(service, "shop.models.Item.price_of")
    assert "- shop.orders.export (shop/orders.py:7) [inferred]" in said and "possible users" not in said


def test_blast_radius_of_a_class_has_its_subclasses(service):
    assert "# subclasses: shop.models.Book" in blast_radius(service, "Item")


def test_the_old_names_still_answer_but_are_not_offered(service):
    assert not set(OLD_NAMES) & {tool["name"] for tool in client_tool_definitions()}
    assert "shop.pricing.checkout" in str(dispatch("inspect_symbol", {"symbol_id": "checkout"}, service))
    assert "shop.pricing.checkout" in str(dispatch("debug_context", {"issue_text": "checkout is wrong"}, service))


def test_an_underscore_is_not_a_wildcard(service):
    assert service.store.find_nodes_by_name("check_ut") == []
    assert service.store.find_nodes_by_name("%") == []
    assert service.store.find_nodes_by_name("Item.price_of")[0].id == "shop.models.Item.price_of"


SAME_NAME = {
    "a.py": """
        import json


        def edges(G): return 1
        def takes(edges): return edges(), set(edges)
        def local(x):
            edges = x.get()
            return edges(), set(edges)
        def loop(x):
            for edges in x: edges(edges)
            with x as edges: edges(edges)
        def closure(edges):
            def inner(): return edges(), set(edges)
            return inner
        def small(x): return map(lambda edges: edges(edges), x), [edges(edges) for edges in x]
        def fine(): return edges(1), map(edges, [1])
        def declared():
            global edges
            edges(1)
        def imported():
            try:
                import json
            except ImportError:
                json = None
            return helper(json)
        def helper(x): return x
        """,
    "b.ts": """
        export function edges() { return 1 }
        export function takes(edges: any) { return edges() + foo(edges) }
        export function local(x: any) { const edges = x.get(); return edges() + foo(edges) }
        export function parts({ edges }: any, [other, ...rest]: any) { return edges() + foo(edges) }
        export function loop(x: any) { for (const edges of x) edges(edges) }
        export function promise() { return new Promise((edges) => { edges(edges) }) }
        export const arrow = (x: any) => x.map((edges: any) => edges(edges))
        export function fine() { return edges() + foo(edges) }
        """,
    "c.go": """
        package m

        func edges() int { return 1 }
        func takes(edges func()) { edges(); use(edges) }
        func local() { edges := func() {}; edges(); use(edges) }
        func inside() { use(func(edges func()) { edges() }) }
        func again() { edges := edges(); use(edges) }
        func use(x any) {}
        func fine() { edges(); use(edges) }
        """,
}


@pytest.mark.parametrize("path, grammar, users", [
    ("a.py", "tree_sitter_python", {"a.fine", "a.declared"}),
    ("b.ts", "tree_sitter_typescript", {"b.fine"}),
    ("c.go", "tree_sitter_go", {"c.fine", "c.again"}),
])
def test_a_parameter_is_not_the_function_of_the_same_name(tmp_path, path, grammar, users):
    # networkx: edge_subgraph(G, edges) was a certain caller of the file's function edges().
    pytest.importorskip(grammar)
    build(tmp_path, {path: SAME_NAME[path]})
    target = f"{path[0]}.edges"
    named = {src for kind in ("CALLS", "REFERS") for (src, dst) in links(tmp_path, kind) if dst == target}
    assert named == users


def test_a_long_chain_of_calls_is_followed_to_its_end(tmp_path):
    chain = "".join(f".step({n})" for n in range(20))
    build(tmp_path, {"b.py": f"""
        class Builder:
            def step(self, n) -> "Builder": return self
            def done(self): return 1


        def use(): return Builder(){chain}.done()
        """})
    assert links(tmp_path)[("b.use", "b.Builder.done")] is True


def test_a_wrapped_function_held_in_a_variable_is_still_the_function(tmp_path):
    # swr: `const getSnapshot = useCallback(() => …)` inside an unnamed function, handed on below it.
    pytest.importorskip("tree_sitter_typescript")
    build(tmp_path, {"a.ts": """
        export const wrap = (next: any) => (key: any) => {
          const snap = useCallback(() => key, [key])
          const other = key.other
          use(snap)
          use(other)
          return snap()
        }
        export function use(a: any) {}
        export function other() {}
        """})
    snap = "a.wrap.<locals>.snap"
    assert ("a.wrap", snap) in links(tmp_path, "REFERS") and ("a.wrap", snap) in links(tmp_path)
    assert not [src for src, dst in links(tmp_path, "REFERS") if dst == "a.other"]


def test_an_overload_signature_is_not_a_use_of_the_function(tmp_path):
    pytest.importorskip("tree_sitter_typescript")
    build(tmp_path, {"a.ts": """
        export function over(): number
        export function over(x: string): number
        export function over(x?: any) { return 1 }
        """, "b.ts": """
        import { over } from "./a"
        export const taken = [over]
        """})
    assert {src for src, dst in links(tmp_path, "REFERS") if dst == "a.over"} == {"b"}


def test_tests_that_use_it_themselves_are_told_apart(tmp_path):
    # Asked for every user of a function, a model left out both tests that call it: they
    # stood unmarked among eleven that only reach it through others.
    calls = "\n".join(f"        def test_{n}(): assert price({n})" for n in range(12))
    build(tmp_path, {"shop.py": """
        def price(x):
            return x


        def total(xs):
            first = price(xs[0])
            return first + price(xs[1])
        """, "tests/test_shop.py": f"""
        from shop import price, total
        def test_total(): assert total([1, 2])
{calls}
        """})
    service = RepoInsightService(tmp_path)
    answer = blast_radius(service, "shop.price")
    assert "13 direct user(s): 1 in the code and 12 in tests" in answer
    assert "- shop.total (shop.py:6,7)" in answer                      # every line, not the first
    direct = answer.partition("# direct users in tests (12): they call or name it themselves too:")[2].partition("# tests that reach it")
    assert "tests.test_shop.test_0 (tests/test_shop.py:3)" in direct[0] and "+2 more direct users in tests" in direct[0]
    assert "test_total" in direct[2] and "test_total" not in direct[0]
    callers = next(line for line in read_symbol(service, "shop.price", include_callers=True).splitlines()
                   if line.startswith("callers: "))
    assert callers.startswith("callers: 1 in the code: shop.total (shop.py:5) | 12 in tests: ") and "+2 more" in callers


def test_a_bare_name_means_the_function_not_the_file(tmp_path):
    # vue-router: `definePage` was answered for the file definePage.ts, whose id is shorter.
    build(tmp_path, {"shop/price.py": "def helper(): return 1\n", "tests/test_a.py": """
        def price(): return 0
        """, "shop/deep/rules/pricing.py": """
        def price(x): return x
        def total(x): return price(x)
        """, "shop/old.py": """
        def price(x): return -x
        """})
    said = blast_radius(RepoInsightService(tmp_path), "price")
    assert said.startswith("blast radius of shop.deep.rules.pricing.price | function")
    assert "others with this name (ask again with the one you mean): shop.old.price" in said


def test_the_method_it_overrides_is_not_a_user(tmp_path):
    # pgx: the interface's method stood among the direct users, and a model named it as one.
    build(tmp_path, {"a.py": """
        class Base:
            def scan(self): raise NotImplementedError


        class Fast(Base):
            def scan(self): return 1


        def anyone(b: Base): return b.scan()
        def exactly(): return Fast().scan()
        """})
    said = blast_radius(RepoInsightService(tmp_path), "a.Fast.scan")
    assert "1 direct user(s)" in said and "- a.exactly (a.py:10)" in said
    assert "# it overrides a.Base.scan (a.py:2); calls to that may run this one: a.anyone (a.py:9)" in said


def test_overload_stubs_are_not_others_with_the_name(tmp_path):
    build(tmp_path, {"a.py": """
        from typing import overload
        @overload
        def pick(x: int) -> int: ...
        @overload
        def pick(x: str) -> str: ...
        def pick(x): return x
        def use(): return pick(1)
        """})
    assert "others with this name" not in blast_radius(RepoInsightService(tmp_path), "pick")


def _long(tmp_path):
    body = "\n".join(f"    x = {i}" for i in range(30))
    build(tmp_path, {"shop.py": "from os import (\n    path,\n    sep,\n)\nRATE = 3\n\n\n" + "\n\n".join(
        f'def step_{n}(order, how):\n    """Work out part {n}."""\n{body}\n    return x' for n in range(5))
        + '\n\n\nclass Cart:\n    """A cart."""\n    limit = 9\n\n' + "\n\n".join(
            f'    def turn_{n}(self, by):\n        """Turn {n}."""\n' + "\n".join(f"        y = {i}" for i in range(30)) for n in range(5)) + "\n"})
    return RepoInsightService(tmp_path)


def test_a_long_file_is_outlined_not_printed(tmp_path):
    # 400 lines of source filled a small model's memory, and it forgot the task.
    said = read_symbol(_long(tmp_path), "shop.py")
    assert "step_3(order, how)" in said and "class Cart" in said
    assert "RATE = 3" in said and "x = 7" not in said and "path," not in said
    assert "Cart.turn_2(by)" in said


def test_a_long_file_asked_for_again_or_by_its_lines_is_printed(tmp_path):
    # A model given the outline asked five more times for the same file, then used cat.
    service = _long(tmp_path)
    assert "x = 7" not in read_symbol(service, "shop.py")
    again = read_symbol(service, "shop.py")
    assert "\n5: RATE = 3" in again and "x = 7" in again and 'shop.py:251-' in again
    lines = read_symbol(service, "shop.py:5-9")
    assert lines.splitlines()[1] == "5: RATE = 3" and "\n10: " not in lines and 'shop.py:10-' in lines
    assert "has " in read_symbol(service, "shop.py:9000-9001")


def test_a_file_of_ordinary_length_is_printed_and_found_without_its_extension(tmp_path):
    (tmp_path / "lib").mkdir()
    build(tmp_path, {"lib/tool.py": "\n\n".join(f"def f_{n}():\n    return {n}\n" for n in range(40))})
    service = RepoInsightService(tmp_path)
    assert "return 39" in read_symbol(service, "lib/tool.py")
    assert "return 39" in read_symbol(service, "lib/tool")


def test_a_long_class_is_outlined_and_its_method_printed(tmp_path):
    service = _long(tmp_path)
    said = read_symbol(service, "shop.Cart")
    assert "turn_4(by)" in said and "limit = 9" in said and "y = 7" not in said
    assert "y = 7" in read_symbol(service, "shop.Cart.turn_4")
