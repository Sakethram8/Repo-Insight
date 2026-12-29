"""Calls through values: what a variable, field or return holds decides whose method runs.

Against Pyright's references on 17 repositories the map had 27% of a method's callers before
it followed values. Each case below is one it missed there."""
from __future__ import annotations

import textwrap
import time

import pytest

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore

BASE = {
    "pkg/__init__.py": "",
    "pkg/parts.py": """
        class Control:
            def halt(self):
                return 1

            @property
            def size(self):
                return 2

            @size.setter
            def size(self, value):
                self._size = value


        class Entry:
            control: Control

            def __init__(self, control):
                self.other = control


        class Pool:
            def __init__(self, first: Entry):
                self.active: dict[str, Entry] = {}
                self.first = first

            def get(self, key) -> "Entry | None":
                return self.active.get(key)

            def make(self):
                return Control()

            def close(self):
                return 3

            def __enter__(self):
                return self


        class SubPool(Pool):
            def close(self):
                return super().close()


        shared = Pool(None)
        """,
}


def build(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip("\n"))
    index_repository(root)


def links(root, kind="CALLS"):
    with GraphStore.open(root) as store:
        return {(row["src"], row["dst"]): bool(row["resolved"]) for row in store.conn.execute(
            "SELECT src, dst, resolved FROM edges WHERE kind = ? AND external = 0", (kind,))}


HALT, CLOSE = "pkg.parts.Control.halt", "pkg.parts.Pool.close"
USES = [
    ("pool = Pool(None)\n    pool.close()", CLOSE),
    ("pool = None\n    pool = pool or Pool(None)\n    pool.close()", CLOSE),
    ("with Pool(None) as pool:\n        pool.close()", CLOSE),
    ("shared.close()", CLOSE),
    ("shared.make().halt()", HALT),
    ("shared.first.control.halt()", HALT),
    ("shared.get('a').control.halt()", HALT),
    ("entry = shared.active.get('a')\n    entry.control.halt()", HALT),
    ("for name, entry in shared.active.items():\n        entry.control.halt()", HALT),
    ("for entry in shared.active.values():\n        entry.control.halt()", HALT),
    ("for n, entry in enumerate([shared.first]):\n        entry.control.halt()", HALT),
    ("return [pool.close() for pool in [Pool(None)]]", CLOSE),
    ("if isinstance(x, Pool):\n        x.close()", CLOSE),
    ("one, two = Pool(None), Control()\n    two.halt()", HALT),
    ("run = shared.close\n    run()", CLOSE),
    ("return shared.make().size", "pkg.parts.Control.size"),
    ("shared.make().size = 4", "pkg.parts.Control.size~2"),
    ("SubPool(None).close()", "pkg.parts.SubPool.close"),
    ("SubPool(None).make()", "pkg.parts.Pool.make"),
]


@pytest.mark.parametrize("body,target", USES, ids=[body.replace("\n", "; ")[:50] for body, _ in USES])
def test_a_call_through_a_value_reaches_its_method(tmp_path, body, target):
    build(tmp_path, {**BASE, "pkg/use.py": "from pkg.parts import Control, Pool, SubPool, shared\n\n\n"
                                           f"def use(x):\n    {body}\n"})
    assert links(tmp_path).get(("pkg.use.use", target)) is True


def test_super_runs_the_base_class_method(tmp_path):
    build(tmp_path, BASE)
    assert links(tmp_path)["pkg.parts.SubPool.close", CLOSE] is True


def test_a_test_reaches_what_its_fixture_makes(tmp_path):
    build(tmp_path, {**BASE, "tests/conftest.py": """
        import pytest
        from pkg.parts import Pool

        @pytest.fixture
        def pool():
            made = Pool(None)
            yield made
        """, "tests/unit/test_pool.py": """
        def test_close(pool):
            assert pool.close() == 3
        """})
    assert links(tmp_path)["tests.unit.test_pool.test_close", CLOSE] is True


def test_either_of_two_classes_is_linked_to_both_as_inferred(tmp_path):
    build(tmp_path, {"m.py": """
        class Disk:
            def put(self): ...
        class Memory:
            def put(self): ...
        def use(fast):
            store = Memory() if fast else Disk()
            store.put()
        """})
    found = links(tmp_path)
    assert found["m.use", "m.Disk.put"] is False and found["m.use", "m.Memory.put"] is False


def test_a_name_strings_have_too_is_not_guessed(tmp_path):
    build(tmp_path, {"m.py": """
        class Report:
            def append(self, x): ...
            def render_page(self): ...
        def use(thing):
            thing.append(1)
            thing.render_page()
        def other():
            import os
            os.path.render_page()
        """})
    found = links(tmp_path)
    assert ("m.use", "m.Report.append") not in found
    assert found["m.use", "m.Report.render_page"] is False
    assert ("m.other", "m.Report.render_page") not in found


def test_a_function_named_like_its_module_is_what_a_call_runs(tmp_path):
    build(tmp_path, {
        "kit/__init__.py": "", "kit/ops/__init__.py": "from kit.ops.resize import resize\n",
        "kit/ops/resize.py": "def resize(x):\n    return x\n",
        "kit/use.py": "from kit.ops import resize\n\n\ndef use():\n    return resize(3)\n"})
    assert ("kit.use.use", "kit.ops.resize.resize") in links(tmp_path)


def test_names_reach_through_folders_stars_and_other_modules(tmp_path):
    build(tmp_path, {
        "src/app/tool.py": "def fix():\n    return 1\n",                    # app/ has no __init__.py
        "tests/test_tool.py": "from app import tool\n\n\ndef test_fix():\n    tool.fix()\n",
        "grids/__init__.py": "from .flat import Flat\n",
        "grids/flat.py": "class Flat:\n    def draw(self): ...\n",
        "kit/__init__.py": "from grids import *\n",
        "kit/queries.py": "from grids.flat import Flat as Plane\nfrom kit.deep import find\n",
        "kit/deep.py": "def find():\n    return 1\n",
        "use.py": "from kit import Flat\nfrom kit.queries import Plane, find\n\n\ndef one():\n    Flat().draw()\n\n\n"
                  "def two():\n    find()\n    Plane().draw()\n"})
    found = links(tmp_path)
    assert ("tests.test_tool.test_fix", "src.app.tool.fix") in found
    assert ("use.one", "grids.flat.Flat.draw") in found
    assert {("use.two", "kit.deep.find"), ("use.two", "grids.flat.Flat.draw")} <= set(found)


def test_callers_go_to_the_function_not_to_its_overload_stubs(tmp_path):
    build(tmp_path, {"m.py": """
        from typing import overload
        @overload
        def load(x: int) -> int: ...
        @overload
        def load(x: str) -> str: ...
        def load(x):
            return x
        def use():
            return load(1)
        """})
    with GraphStore.open(tmp_path) as store:
        assert store.get_node("m.load").start_line == 6
    assert ("m.use", "m.load") in links(tmp_path)


USE = {"pkg/use.py": """
    from pkg.parts import shared


    def one():
        shared.get("a").control.halt()


    def two():
        shared.make().halt()


    def three():
        return shared.make().size
    """}
EDITS = {
    "a field's class": ("pkg/parts.py", "control: Control", "control: Pool"),
    "a return type": ("pkg/parts.py", '-> "Entry | None"', "-> int"),
    "what a function returns": ("pkg/parts.py", "return Control()", "return Pool(None)"),
    "a shared object's class": ("pkg/parts.py", "shared = Pool(None)", "shared = Control()"),
    "a method gone": ("pkg/parts.py", "def halt(self)", "def pause(self)"),
    "a property made a method": ("pkg/parts.py", "@property\n    ", ""),
    "a new method in the way": ("pkg/parts.py", "def halt(self):\n        return 1",
                                "def halt(self):\n        return 1\n\n    def stop(self):\n        return 2"),
    "the user itself": ("pkg/use.py", "shared.make().halt()", "shared.get('b').other.halt()"),
}


@pytest.mark.parametrize("edit", EDITS)
def test_an_update_ends_where_a_fresh_build_does(tmp_path, edit):
    build(tmp_path, {**BASE, **USE})
    name, old, new = EDITS[edit]
    text = (tmp_path / name).read_text()
    assert old in text
    for before, after in ((old, new), (new, old)):            # the edit, and taking it back
        changed = (tmp_path / name).read_text().replace(before, after) if before else text
        (tmp_path / name).write_text(changed)
        index_repository(tmp_path)
        updated = [links(tmp_path, kind) for kind in ("CALLS", "INITS", "DISPATCHES")]
        index_repository(tmp_path, rebuild=True)
        assert updated == [links(tmp_path, kind) for kind in ("CALLS", "INITS", "DISPATCHES")]
        if not new:
            break


def test_an_object_that_is_its_own_iterator(tmp_path):
    # `__iter__` returning self sent the index into endless recursion (NVIDIA/kumo-engine).
    build(tmp_path, {**BASE, "pkg/loader.py": """
        from pkg.parts import Control


        class Loader:
            def __iter__(self):
                return self

            def __next__(self) -> Control:
                return Control()


        class Endless:
            def __iter__(self):
                return self


        def use():
            for one in Loader():
                one.halt()
            for other in Endless():
                other.halt()
        """})
    assert links(tmp_path).get(("pkg.loader.use", HALT)) is True


def test_classes_that_all_refer_to_each_other_are_followed_quickly(tmp_path):
    # Every method can return what any other one does: 12 names, each read in the others.
    # Working each out again at every turn took minutes on linkml.
    names = [f"part{n}" for n in range(12)]
    body = "\n".join(f"    def {name}(self):\n        return " + " or ".join(
        [f"self.{other}()" for other in names if other != name] + (["Control()"] if name == "part11" else []))
        for name in names)
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/knot.py").write_text("from pkg.parts import Control\n\n\nclass Knot:\n" + body +
                                          "\n\n\ndef use():\n    Knot().part0().halt()\n    Knot().part7().halt()\n")
    start = time.monotonic()
    build(tmp_path, BASE)
    assert time.monotonic() - start < 10
    assert links(tmp_path).get(("pkg.knot.use", HALT)) is True


def test_a_function_named_like_a_module_beside_it(tmp_path):
    # poetry/layouts/__init__.py defines layout() and has a layout.py: the call runs the function.
    build(tmp_path, {**BASE, "pkg/shapes/__init__.py": "def shapes_of():\n    return 1\n\n\ndef square(x):\n    return x\n",
                     "pkg/shapes/square.py": "SIDE = 1\n",
                     "pkg/use.py": "from pkg.shapes import square\n\n\ndef use():\n    return square(1)\n"})
    assert links(tmp_path).get(("pkg.use.use", "pkg.shapes.square~2")) is True


def test_a_method_handed_on_is_a_use(tmp_path):
    build(tmp_path, {**BASE, "pkg/use.py": "from pkg.parts import Pool\n\n\ndef use(run, pool: Pool):\n    run(pool.close)\n"})
    assert links(tmp_path, "REFERS").get(("pkg.use.use", CLOSE)) is True


def test_self_in_a_class_made_inside_a_function(tmp_path):
    build(tmp_path, {"use.py": """
        def mixin():
            class Inner:
                def go(self): return self.other()
                def other(self): return 1
            return Inner


        class Outer:
            def make(self):
                class Local:
                    def a(self): return self.done()
                    def done(self): return 2
                def back(): return self.done()
                return Local, back

            def done(self): return 3
        """})
    found = links(tmp_path)
    assert found[("use.mixin.<locals>.Inner.go", "use.mixin.<locals>.Inner.other")] is True
    assert found[("use.Outer.make.<locals>.Local.a", "use.Outer.make.<locals>.Local.done")] is True
    assert found[("use.Outer.make.<locals>.back", "use.Outer.done")] is True
    assert ("use.Outer.make.<locals>.Local.a", "use.Outer.done") not in found


GIVEN = {"a.py": """
    from typing import Generic, Optional, Type, TypeVar

    T = TypeVar("T")


    class Link:
        @property
        def is_wheel(self): return True
        def go(self): return 1


    class Adapter(Generic[T]):
        def __init__(self, kind): pass
        def validate(self, x): return x


    class Table:
        def get(self, key: str, kind: "type[T] | None" = None) -> "T | None": ...
        def find(self, kind: Type[T]) -> Optional[T]: ...
        def plain(self, kind): return self


    class Req:
        def __init__(self, link: Optional[Link]):
            self.link = self.original = link
        def first(self): return self.link.is_wheel
        def second(self): return self.original.go()


    def chained():
        a = b = Link()
        return a.go()
    def generic(): return Adapter[int](int).validate(1)
    def kept():
        adapter = Adapter[int](int)
        return adapter.validate(2)
    def by_class(t: Table): return t.get("x", Link).go()
    def by_keyword(t: Table): return t.get("x", kind=Link).go()
    def optional(t: Table):
        found = t.find(Link)
        return found.go()
    def unrelated(t: Table): return t.plain(Link).go()
    """}


def test_a_value_given_to_two_names_at_once_is_both(tmp_path):
    # pip: `self.link = self.original_link = link` left self.link without a type.
    build(tmp_path, GIVEN)
    found = links(tmp_path)
    assert {src for src, dst in found if dst == "a.Link.is_wheel"} == {"a.Req.first"}
    assert {"a.Req.second", "a.chained"} <= {src for src, dst in found if dst == "a.Link.go"}


def test_a_generic_class_made_with_its_type_written_out(tmp_path):
    # pydantic: TypeAdapter[str](…) was neither a use of TypeAdapter nor an object of it.
    build(tmp_path, GIVEN)
    found = links(tmp_path)
    assert {src for src, dst in found if dst == "a.Adapter.validate"} == {"a.generic", "a.kept"}
    assert {("a.generic", "a.Adapter"), ("a.kept", "a.Adapter")} <= set(found)


def test_a_function_that_gives_back_the_class_it_is_handed(tmp_path):
    # textual: app.query_one("HeaderTitle", Static).content
    build(tmp_path, GIVEN)
    certain = {src for (src, dst), sure in links(tmp_path).items() if dst == "a.Link.go" and sure}
    assert {"a.by_class", "a.by_keyword", "a.optional"} <= certain
    assert "a.unrelated" not in certain


def test_calling_something_picked_out_of_brackets(tmp_path):
    # celery, black and twisted: `{…}[key]()` stopped the whole map from being built.
    build(tmp_path, {"a.py": """
        def one(): return 1
        def pick(key, table): return {"a": one}[key](), [one, one][0](), table[key](), (one or None)[0]()
        """})
    assert all(dst != "a.pick" for _, dst in links(tmp_path))
