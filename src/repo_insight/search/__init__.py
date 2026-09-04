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
from .embeddings import EmbeddingBackend, embedding_text, get_backend, text_hash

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
        for node in self.store.iter_nodes():
            if node.kind == "module":
                continue
            text = embedding_text(node)
            digest = text_hash(text)
            if existing.get(node.id) != digest:
                pending.append((node.id, text, digest))

        if not pending:
            return 0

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
        return embedded

    # -- query side ---------------------------------------------------------

    def search(self, query: str, k: int = 10, kind: Optional[str] = None,
               include_tests: bool = False, candidate_pool: int = 60) -> list[SearchHit]:
        """Hybrid search. Returns at most *k* hits, best first."""
        if not query or not query.strip():
            return []
        started = time.perf_counter()

        vector_ranked = self._vector_search(query, candidate_pool)
        lexical_ranked = [node_id for node_id, _ in self.store.search_lexical(query, candidate_pool)]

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
            if kind and node.kind != kind:
                continue
            if not include_tests and node.is_test:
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

    def _vector_search(self, query: str, limit: int) -> list[str]:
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
        limit = min(limit, len(self.ids))
        top = np.argpartition(-scores, limit - 1)[:limit]
        top = top[np.argsort(-scores[top])]
        return [self.ids[i] for i in top]

    def stats(self) -> dict:
        return {
            "vectors": len(self.ids),
            "dim": int(self.matrix.shape[1]) if self.matrix is not None else 0,
            "backend": self.backend.name if self.backend else None,
        }


__all__ = ["Searcher", "SearchHit", "get_backend", "embedding_text"]
