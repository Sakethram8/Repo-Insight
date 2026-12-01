"""Hybrid retrieval: vector + BM25 fusion, and the offline fallback."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from repo_insight.search import Searcher
from repo_insight.search.embeddings import embedding_text


class BagOfWordsBackend:
    """A deterministic stand-in for a real embedding model.

    Hashed bag-of-words is weak semantically but exercises the identical code
    path — encode, store, matmul, rank — without a model download.
    """

    name = "test:bow"
    dim = 128

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in "".join(c if c.isalnum() else " " for c in text.lower()).split():
                out[i, int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


@pytest.fixture
def searcher(indexed):
    searcher = Searcher(indexed, backend=BagOfWordsBackend())
    searcher.embed_missing()
    return searcher


class TestEmbedding:
    def test_embeds_every_level_but_the_repo_root(self, searcher, indexed):
        assert len(searcher.ids) == indexed.stats()["nodes"] - 1
        assert {"dir:app", "app.auth", "app.auth.login"} <= set(searcher.ids)

    def test_unchanged_nodes_are_not_re_embedded(self, searcher):
        assert searcher.embed_missing() == 0

    def test_embedding_text_leads_with_the_summary(self, indexed):
        node = indexed.get_node("app.db.query")
        assert embedding_text(node).splitlines()[1] == "Run a statement and return its rows"


class TestSearch:
    def test_finds_by_meaning(self, searcher):
        hits = searcher.search("sign a user in", k=3)
        assert "app.auth.login" in {hit.node.id for hit in hits}

    def test_finds_by_identifier(self, searcher):
        assert searcher.search("connect", k=3)[0].node.id == "app.db.connect"

    def test_reports_which_signal_matched(self, searcher):
        hit = searcher.search("connect", k=1)[0]
        assert "keyword" in hit.why() or "semantic" in hit.why()

    def test_tests_are_excluded_by_default(self, searcher):
        assert all(not hit.node.is_test for hit in searcher.search("login", k=10))

    def test_tests_can_be_included(self, searcher):
        hits = searcher.search("login", k=10, include_tests=True)
        assert any(hit.node.is_test for hit in hits)

    def test_kind_filter_restricts_results(self, searcher):
        assert all(h.node.kind == "class" for h in searcher.search("user", k=5, kind="class"))

    def test_empty_query_returns_nothing_rather_than_everything(self, searcher):
        assert searcher.search("", k=5) == []


class TestWithoutVectors:
    def test_keyword_search_still_works_with_no_backend(self, indexed):
        searcher = Searcher(indexed, backend=None, load_vectors=False)
        hits = searcher.search("credentials", k=5)
        assert hits and searcher.matrix is None

    def test_dimension_mismatch_degrades_to_keyword_search(self, indexed):
        searcher = Searcher(indexed, backend=BagOfWordsBackend())
        searcher.embed_missing()

        class WiderBackend(BagOfWordsBackend):
            dim = 64

        searcher.backend = WiderBackend()
        hits = searcher.search("connect", k=3)          # must not raise
        assert all(hit.vector_rank is None for hit in hits)


class TestTestCodeDoesNotCrowdOutSource:
    """Found on Django, where tests outnumber source: 58 of the 60 best keyword
    matches were tests, they were dropped afterwards, and two results were left."""

    @pytest.fixture
    def crowded(self, tmp_path):
        from repo_insight.indexer import index_repository
        from repo_insight.store import GraphStore

        (tmp_path / "shop").mkdir()
        (tmp_path / "tests").mkdir()
        (tmp_path / "shop" / "router.py").write_text(
            'def allow_migrate(db):\n    """Whether the router lets this database migrate."""\n    return True\n', encoding="utf-8")
        (tmp_path / "tests" / "test_router.py").write_text("".join(
            f'def test_allow_migrate_{i}():\n    """allow_migrate allow_migrate router migrate."""\n    assert True\n\n\n'
            for i in range(150)), encoding="utf-8")
        store = GraphStore.open(tmp_path)
        index_repository(tmp_path, store)
        yield store
        store.close()

    def test_keyword_search_still_finds_the_source(self, crowded):
        hits = Searcher(crowded, backend=None).search("allow_migrate router", k=5)
        assert "shop.router.allow_migrate" in [hit.node.id for hit in hits][:3]

    def test_vector_search_still_finds_the_source(self, crowded):
        searcher = Searcher(crowded, backend=BagOfWordsBackend())
        searcher.embed_missing()
        vector_only = searcher._vector_search("allow_migrate router migrate", 60, include_tests=False)
        assert "shop.router.allow_migrate" in vector_only
        assert not any(node_id.startswith("tests.") for node_id in vector_only)

    def test_tests_are_still_there_when_asked_for(self, crowded):
        hits = Searcher(crowded, backend=None).search("allow_migrate router", k=5, include_tests=True)
        assert any(hit.node.is_test for hit in hits)
