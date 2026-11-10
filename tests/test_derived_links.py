"""Links reading the code line by line misses: constructors, overrides, references."""
from __future__ import annotations

import textwrap

import pytest

from repo_insight.graph import CodeGraph
from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from tests.test_hierarchy import write

FILES = {
    "zoo/__init__.py": "",
    "zoo/animals.py": """
        class Animal:
            def __init__(self, name):
                self.name = name

            def speak(self):
                return "..."

        class Dog(Animal):
            def speak(self):
                return "woof"

        class Puppy(Dog):
            pass
    """,
    "zoo/keeper.py": """
        from zoo.animals import Animal, Puppy

        def adopt():
            return Puppy("rex")

        def chorus(animals: list[Animal]):
            return [a.speak() for a in animals]

        def call_speak(animal: Animal):
            return Animal.speak(animal)

        def handler():
            return 1

        def register(table):
            table["x"] = handler
    """,
}


@pytest.fixture
def graph(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
    root = write(tmp_path / "zoo-repo", {rel: textwrap.dedent(text) for rel, text in FILES.items()})
    store = GraphStore.open(root)
    index_repository(root, store)
    yield CodeGraph(store)
    store.close()


def _edges(graph, kind):
    return {(e.src, e.dst) for edges in graph.out.values() for e in edges if e.kind == kind}


def test_calling_a_class_reaches_the_init_it_runs_even_inherited(graph):
    assert ("zoo.keeper.adopt", "zoo.animals.Animal.__init__") in _edges(graph, "INITS")
    callers = {hit.id: hit.link for hit in graph.blast_radius("zoo.animals.Animal.__init__", max_depth=1)}
    assert callers.get("zoo.keeper.adopt") == "code"


def test_an_override_is_reached_through_the_base_method_as_inferred(graph):
    assert ("zoo.animals.Animal.speak", "zoo.animals.Dog.speak") in _edges(graph, "DISPATCHES")
    assert not any(dst.endswith(".__init__") for _, dst in _edges(graph, "DISPATCHES"))
    hits = {hit.id: hit.link for hit in graph.blast_radius("zoo.animals.Dog.speak", max_depth=2)}
    assert hits["zoo.animals.Animal.speak"] == "inferred"
    assert hits["zoo.keeper.call_speak"] == "inferred"          # weakest link on the path


def test_a_function_used_as_a_value_is_a_possible_caller(graph):
    hits = {hit.id: hit.link for hit in graph.blast_radius("zoo.keeper.handler", max_depth=1)}
    assert hits.get("zoo.keeper.register") == "inferred"


def test_walk_does_not_follow_derived_links(graph):
    reached = {hit.id for hit in graph.impact_radius("zoo.animals.Animal.speak", max_depth=2)}
    assert "zoo.animals.Dog.speak" not in reached
