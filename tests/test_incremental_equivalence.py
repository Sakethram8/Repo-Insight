"""An incrementally updated map must equal a fresh build of the same files.

Each case applies a sequence of edits. After every step the map that was updated in
place is compared, node for node and edge for edge, with a map built from nothing.
These are the soundness checks that were one-off scripts on Django (mapcheck/drift.py):
links in files that did not change can depend on files that did.
"""
from __future__ import annotations

import shutil
import textwrap
from pathlib import Path

import pytest

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore


@pytest.fixture(autouse=True)
def _no_embeddings(monkeypatch, tmp_path):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))


def _apply(root: Path, files: dict[str, str | None]) -> None:
    for rel, text in files.items():
        path = root / rel
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(text), encoding="utf-8")


def _snapshot(root: Path) -> tuple[dict, set]:
    with GraphStore.open(root) as store:
        nodes = {r["id"]: (r["kind"], r["file_path"], r["start_line"], r["end_line"])
                 for r in store.conn.execute("SELECT id, kind, file_path, start_line, end_line FROM nodes")}
        edges = {(r["src"], r["dst"], r["kind"], r["external"], r["resolved"])
                 for r in store.conn.execute("SELECT src, dst, kind, external, resolved FROM edges")}
    return nodes, edges


def _replay(tmp_path: Path, steps: list[dict[str, str | None]]) -> None:
    live = tmp_path / "live" / "proj"
    _apply(live, steps[0])
    with GraphStore.open(live) as store:
        index_repository(live, store)
    for n, step in enumerate(steps[1:], 1):
        _apply(live, step)
        with GraphStore.open(live) as store:
            index_repository(live, store)
        fresh = tmp_path / f"fresh{n}" / "proj"
        shutil.copytree(live, fresh)
        with GraphStore.open(fresh) as store:
            index_repository(fresh, store)
        (live_nodes, live_edges), (fresh_nodes, fresh_edges) = _snapshot(live), _snapshot(fresh)
        assert live_nodes == fresh_nodes, f"step {n}: nodes differ"
        assert live_edges - fresh_edges == set() and fresh_edges - live_edges == set(), (
            f"step {n}: only incremental {sorted(live_edges - fresh_edges)}; "
            f"only fresh {sorted(fresh_edges - live_edges)}")


BASE = {
    "pkg/__init__.py": "",
    "pkg/engine.py": """
        class Engine:
            def start(self):
                return 1
    """,
    "pkg/holder.py": """
        from pkg.engine import Engine

        class Holder:
            def __init__(self):
                self.engine = Engine()
    """,
    "pkg/use.py": """
        def use(thing):
            thing.engine.start()
            thing.engine.stop()
    """,
}


def test_a_second_holder_of_the_attribute_unlinks_a_guess_in_an_unchanged_file(tmp_path):
    _replay(tmp_path, [
        BASE,
        {"pkg/other.py": """
            class Motor:
                def start(self):
                    return 2

            class Other:
                def __init__(self):
                    self.engine = Motor()
        """},
        {"pkg/other.py": None},                       # and the guess comes back
    ])


def test_a_method_added_to_the_held_class_links_an_unchanged_caller(tmp_path):
    _replay(tmp_path, [
        BASE,
        {"pkg/engine.py": """
            class Engine:
                def start(self):
                    return 1

                def stop(self):
                    return 0
        """},
        {"pkg/engine.py": BASE["pkg/engine.py"]},     # and removed again
    ])


def test_a_new_base_class_changes_what_is_inherited(tmp_path):
    _replay(tmp_path, [
        {**BASE, "pkg/base.py": """
            class Base:
                def stop(self):
                    return 0
        """},
        {"pkg/engine.py": """
            from pkg.base import Base

            class Engine(Base):
                def start(self):
                    return 1
        """},
        {"pkg/engine.py": BASE["pkg/engine.py"]},
    ])


def test_known_owner_attribute_calls_follow_a_changed_holder(tmp_path):
    _replay(tmp_path, [
        {**BASE, "pkg/user.py": """
            from pkg.holder import Holder

            class Car(Holder):
                def go(self):
                    self.engine.start()
        """},
        {"pkg/holder.py": """
            from pkg.other import Motor

            class Holder:
                def __init__(self):
                    self.engine = Motor()
        """, "pkg/other.py": """
            class Motor:
                def start(self):
                    return 2
        """},
    ])


def test_plain_body_edits_stay_equal(tmp_path):
    _replay(tmp_path, [
        BASE,
        {"pkg/engine.py": """
            class Engine:
                def start(self):
                    return 1 + 1
        """},
        {"pkg/use.py": """
            def use(thing):
                thing.engine.start()
        """},
    ])


def test_a_module_that_becomes_a_package_relinks_calls_written_through_it(tmp_path):
    _replay(tmp_path, [
        {"app/__init__.py": "",
         "app/models.py": """
            class Manager:
                def all(self):
                    return []

            class Tag:
                objects = Manager()
         """,
         "app/use.py": """
            from app import models

            def tags():
                return models.Tag.objects.all()
         """},
        {"app/models.py": None,
         "app/models/__init__.py": "from .data import *\n",
         "app/models/data.py": """
            class Manager:
                def all(self):
                    return []

            class Tag:
                objects = Manager()
         """},
    ])


def test_a_package_of_test_models_keeps_its_star_exports_when_one_module_changes(tmp_path):
    models = {
        "tests/__init__.py": "",
        "tests/shop/__init__.py": "",
        "tests/shop/models/__init__.py": "from .base import *\nfrom .data import *\n",
        "tests/shop/models/base.py": """
            class Manager:
                def all(self):
                    return []
        """,
        "tests/shop/models/data.py": """
            from .base import Manager

            class Tag:
                objects = Manager()

                def label(self):
                    return "t"
        """,
        "tests/shop/test_tags.py": """
            from tests.shop.models import Tag

            def test_tags():
                Tag().label()
        """,
    }
    _replay(tmp_path, [
        models,
        {"tests/shop/models/base.py": """
            class Manager:
                def all(self):
                    return []

            class Other:
                pass
        """,
         # Read again in the same run, while data.py is not: its re-exports come from the store.
         "tests/shop/test_tags.py": """
            from tests.shop.models import Tag

            def test_tags():
                Tag().label()
                Tag.objects.all()
        """},
    ])


def test_a_base_method_added_elsewhere_creates_the_override_link(tmp_path):
    _replay(tmp_path, [
        {"pkg/__init__.py": "",
         "pkg/base.py": "class Base:\n    pass\n",
         "pkg/child.py": "from pkg.base import Base\n\nclass Child(Base):\n    def run(self):\n        return 1\n"},
        {"pkg/base.py": "class Base:\n    def run(self):\n        return 0\n"},
        {"pkg/base.py": "class Base:\n    pass\n"},
    ])
