# search/__init__.py
"""Hybrid retrieval: vectors + BM25 + graph context.

Three signals, fused with reciprocal rank fusion:

  vector   exact cosine over an in-memory float32 matrix. Exact, not
           approximate — at repo scale (tens of thousands of nodes) a matmul
           costs single-digit milliseconds and loses no recall to an index.
  lexical  SQLite FTS5 BM25 over names, docstrings and summaries. Catches the
           exact identifier a coding agent already knows.
  graph    a small boost for well-connected nodes, so a widely-called function
           outranks a private helper of the same relevance.

RRF is used rather than score averaging because the two scales are not
comparable — cosine sits in [-1, 1] while BM25 is unbounded.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

from ..model import Node
from ..store import GraphStore
from .embeddings import CODE_CHARS, EmbeddingBackend, embedding_text, get_backend, text_hash

logger = logging.getLogger(__name__)

RRF_K = 60          # standard reciprocal-rank-fusion damping constant
GRAPH_BOOST = 0.15  # weight of the centrality signal in the fused score


@dataclass
class SearchHit:
    node: Node
    score: float
    vector_rank: Optional[int] = None
    lexical_rank: Optional[int] = None

    def why(self) -> str:
        reasons = []
        if self.vector_rank is not None:
            reasons.append(f"semantic #{self.vector_rank + 1}")
        if self.lexical_rank is not None:
            reasons.append(f"keyword #{self.lexical_rank + 1}")
        return ", ".join(reasons) or "graph"

    def to_dict(self) -> dict:
        node = self.node
        data = {
            "fqn": node.id,
            "kind": node.kind,
            "signature": node.signature(),
            "file": f"{node.file_path}:{node.start_line}",
            "score": round(self.score, 4),
            "matched": self.why(),
        }
        if node.summary:
            data["summary"] = node.summary
        elif node.docstring:
            data["summary"] = node.docstring.strip().split("\n")[0][:200]
        if node.fan_in:
            data["callers"] = node.fan_in
        return data


class Searcher:
    """Query interface over one indexed repository."""

    def __init__(self, store: GraphStore, backend: Optional[EmbeddingBackend] = None,
                 load_vectors: bool = True):
        self.store = store
        self.backend = backend
        self.ids: list[str] = []
        self.matrix: Optional[np.ndarray] = None
        self._tests: Optional[np.ndarray] = None
        if load_vectors:
            self.ids, self.matrix = store.load_embedding_matrix()

    # -- indexing side ------------------------------------------------------

    def embed_missing(self, batch_size: int = 256,
                      progress: Optional[callable] = None) -> int:
        """Embed nodes whose text changed since last time. Returns count embedded."""
        if self.backend is None:
            self.backend = get_backend()
        if self.backend is None:
            logger.info("no embedding backend available — search will use BM25 only")
            return 0

        existing = self.store.embedding_hashes()
        pending: list[tuple[str, str, str]] = []
        source = _SourceReader(self.store.repo_root)
        for node in self.store.iter_nodes():
            if node.kind == "repo":
                continue
            code = source.of(node) if node.kind in ("function", "class") and not node.is_test else None
            text = embedding_text(node, code)
            digest = text_hash(text)
            if existing.get(node.id) != digest:
                pending.append((node.id, text, digest))

        if not pending:
            return 0
        # Batches are padded to their longest text: sorted by length, short summaries
        # no longer wait on long functions.
        pending.sort(key=lambda item: len(item[1]))

        embedded = 0
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            vectors = self.backend.encode([text for _, text, _ in batch])
            self.store.put_embeddings(
                (node_id, vectors[i], digest)
                for i, (node_id, _, digest) in enumerate(batch)
            )
            embedded += len(batch)
            if progress:
                progress(f"embedded {embedded}/{len(pending)}")

        self.store.set_meta("embed_model", self.backend.name)
        self.store.commit()
        self.ids, self.matrix = self.store.load_embedding_matrix()
        self._tests = None
        return embedded

    # -- query side ---------------------------------------------------------

    def search(self, query: str, k: int = 10, kind: Optional[str] = None,
               include_tests: bool = False, candidate_pool: int = 60,
               scope: Optional[str] = None) -> list[SearchHit]:
        """Hybrid search. Returns at most *k* hits, best first.

        *scope* limits results to nodes contained, at any depth, by that node.
        """
        if not query or not query.strip():
            return []
        started = time.perf_counter()
        if scope:
            candidate_pool = max(candidate_pool, 400)   # most candidates will be out of scope

        vector_ranked = self._vector_search(query, candidate_pool, include_tests)
        lexical_ranked = [node_id for node_id, _ in
                          self.store.search_lexical(query, candidate_pool, include_tests)]

        fused: dict[str, float] = {}
        vector_rank: dict[str, int] = {}
        lexical_rank: dict[str, int] = {}

        for rank, node_id in enumerate(vector_ranked):
            fused[node_id] = fused.get(node_id, 0.0) + 1.0 / (RRF_K + rank + 1)
            vector_rank[node_id] = rank
        for rank, node_id in enumerate(lexical_ranked):
            fused[node_id] = fused.get(node_id, 0.0) + 1.0 / (RRF_K + rank + 1)
            lexical_rank[node_id] = rank

        if not fused:
            return []

        nodes = self.store.get_nodes(fused.keys())
        max_fan_in = max((n.fan_in for n in nodes.values()), default=0) or 1

        hits: list[SearchHit] = []
        for node_id, score in fused.items():
            node = nodes.get(node_id)
            if node is None:
                continue
            if node.kind == "repo" or (kind and node.kind != kind):
                continue
            if not include_tests and node.is_test:
                continue
            if scope and not self._within(node, scope, nodes):
                continue
            centrality = (node.fan_in / max_fan_in) if max_fan_in else 0.0
            hits.append(SearchHit(
                node=node,
                score=score * (1 + GRAPH_BOOST * centrality),
                vector_rank=vector_rank.get(node_id),
                lexical_rank=lexical_rank.get(node_id),
            ))

        hits.sort(key=lambda h: -h.score)
        logger.debug("search %r took %.1f ms", query, (time.perf_counter() - started) * 1000)
        return hits[:k]

    def _within(self, node: Node, scope: str, known: dict[str, Node]) -> bool:
        """Whether *scope* is *node* or one of its containers."""
        seen = set()
        current: Optional[Node] = node
        while current is not None and current.id not in seen:
            if current.id == scope:
                return True
            seen.add(current.id)
            parent = current.parent
            if not parent:
                return False
            if parent not in known:
                known[parent] = self.store.get_node(parent)
            current = known[parent]
        return False

    def _vector_search(self, query: str, limit: int, include_tests: bool = True) -> list[str]:
        if self.matrix is None or not self.ids:
            return []
        if self.backend is None:
            self.backend = get_backend()
        if self.backend is None:
            return []
        try:
            query_vec = self.backend.encode([query])[0]
        except Exception as exc:
            logger.warning("query embedding failed: %s", exc)
            return []
        if query_vec.shape[0] != self.matrix.shape[1]:
            logger.warning(
                "embedding dim %d does not match index dim %d — re-index to fix",
                query_vec.shape[0], self.matrix.shape[1],
            )
            return []

        scores = self.matrix @ query_vec
        if not include_tests:
            scores = np.where(self._test_mask(), -np.inf, scores)   # out before the cut, not after
        limit = min(limit, len(self.ids))
        top = np.argpartition(-scores, limit - 1)[:limit]
        top = top[np.argsort(-scores[top])]
        return [self.ids[i] for i in top if np.isfinite(scores[i])]

    def _test_mask(self) -> np.ndarray:
        """Which rows of the matrix are test code. Rebuilt when the vectors change."""
        if self._tests is None or len(self._tests) != len(self.ids):
            tests = self.store.test_node_ids()
            self._tests = np.fromiter((node_id in tests for node_id in self.ids), dtype=bool, count=len(self.ids))
        return self._tests

    def stats(self) -> dict:
        return {
            "vectors": len(self.ids),
            "dim": int(self.matrix.shape[1]) if self.matrix is not None else 0,
            "backend": self.backend.name if self.backend else None,
        }


class _SourceReader:
    """Source of functions and classes for embedding, each file read once."""

    def __init__(self, repo_root):
        self.repo_root = repo_root
        self.lines: dict[str, Optional[list[str]]] = {}

    def of(self, node: Node) -> Optional[str]:
        from ..paths import inside

        if not node.file_path or not node.start_line:
            return None
        if node.file_path not in self.lines:
            path = inside(self.repo_root, node.file_path)
            try:
                self.lines[node.file_path] = (path.read_text(encoding="utf-8", errors="replace").splitlines()
                                              if path else None)
            except OSError:
                self.lines[node.file_path] = None
        lines = self.lines[node.file_path]
        if lines is None:
            return None
        end = node.end_line or node.start_line
        return "\n".join(lines[node.start_line - 1:end])[:CODE_CHARS]


_TRUE = {"1", "true", "yes", "on"}


def truthy(value) -> bool:
    return value is True or str(value).strip().lower() in _TRUE


def embeddings_wanted(store: GraphStore, root=None) -> bool:
    """Embeddings are opt-in (`--embed`, or embeddings.enabled = true). A map that has
    them already keeps them current, so search by meaning never goes stale."""
    if store.conn.execute("SELECT 1 FROM embeddings LIMIT 1").fetchone() is not None:
        return True
    from ..config import ConfigError, load_config
    try:
        return truthy(load_config(root or store.repo_root).get("embeddings.enabled", False))
    except ConfigError:
        return False


__all__ = ["Searcher", "SearchHit", "get_backend", "embedding_text", "embeddings_wanted", "truthy"]
