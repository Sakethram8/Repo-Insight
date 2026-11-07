"""What gets embedded, and how locate uses the embedding.

Found measuring locate on 219 Django tasks (7 Nov 2026): embedding a function's
source after its summary put the function a fix changed in the top ten 155 times
instead of 141 (pure vector search); and fused with the keyword lists, functions
only the embedding found sank, so locate now alternates the two.
"""
from __future__ import annotations

from repo_insight.indexer import index_repository
from repo_insight.mcp.reading import _alternate
from repo_insight.search import Searcher
from repo_insight.store import GraphStore
from tests.test_hierarchy import write


class Recording:
    name, dim = "test:recording", 4

    def __init__(self):
        self.texts: list[str] = []

    def encode(self, texts):
        import numpy as np
        self.texts += texts
        return np.ones((len(texts), self.dim), dtype=np.float32) / 2


def test_function_source_is_embedded_but_test_source_is_not(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    repo = write(tmp_path / "emb", {
        "pkg/__init__.py": "",
        "pkg/orders.py": "def total(items):\n    discount_rate = 0.15\n    return sum(items) * (1 - discount_rate)\n",
        "tests/test_orders.py": "def test_total():\n    marker_in_test_body = 1\n    assert marker_in_test_body\n",
    })
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        backend = Recording()
        Searcher(store, backend=backend, load_vectors=False).embed_missing()
    by_start = {t.splitlines()[0]: t for t in backend.texts}
    assert "discount_rate = 0.15" in by_start["function total"]
    assert "marker_in_test_body" not in by_start["function test_total"]


def test_alternate_takes_turns_without_repeats():
    assert _alternate(["a", "b", "c"], ["x", "a", "y"]) == ["a", "x", "b", "c", "y"]
    assert _alternate([], ["x"]) == ["x"]
