# search/embeddings.py
"""Embedding backends, in preference order.

  1. fastembed  — ONNX bge-small-en-v1.5, ~150 MB installed, CPU, no torch.
  2. remote     — any OpenAI-compatible /v1/embeddings endpoint (Ollama,
                  LM Studio, llama.cpp, vLLM, OpenAI itself).
  3. none       — retrieval falls back to lexical BM25 only.

Selection is by environment, so a user who already runs a local model pays no
download at all:

    REPO_INSIGHT_EMBED_BACKEND = fastembed | remote | none
    REPO_INSIGHT_EMBED_MODEL   = model name for the chosen backend
    REPO_INSIGHT_EMBED_URL     = base URL for the remote backend
    REPO_INSIGHT_EMBED_KEY     = API key for the remote backend, if it needs one
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Optional, Protocol

import numpy as np

from ..model import Node

logger = logging.getLogger(__name__)

DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_REMOTE_MODEL = "nomic-embed-text"


class EmbeddingBackend(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalized vectors."""


def _normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class FastEmbedBackend:
    """ONNX embeddings — the default. No torch, no GPU, no server."""

    def __init__(self, model_name: str = DEFAULT_FASTEMBED_MODEL):
        from fastembed import TextEmbedding

        self.name = f"fastembed:{model_name}"
        self._model = TextEmbedding(model_name=model_name)
        self.dim = len(next(iter(self._model.embed(["probe"]))))

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.array(list(self._model.embed(texts)), dtype=np.float32))


class RemoteBackend:
    """Any OpenAI-compatible embeddings endpoint."""

    def __init__(self, base_url: str, model: str = DEFAULT_REMOTE_MODEL,
                 api_key: Optional[str] = None, batch_size: int = 64):
        self.name = f"remote:{model}"
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.batch_size = batch_size
        self.dim = len(self.encode(["probe"])[0])

    def encode(self, texts: list[str]) -> np.ndarray:
        import json
        import urllib.request

        if not texts:
            return np.zeros((0, getattr(self, "dim", 0)), dtype=np.float32)

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            payload = json.dumps({"model": self.model, "input": batch}).encode()
            request = urllib.request.Request(
                f"{self.base_url}/embeddings",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
                },
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.loads(response.read())
            rows = sorted(data["data"], key=lambda item: item.get("index", 0))
            vectors.extend(row["embedding"] for row in rows)

        return _normalize(np.array(vectors, dtype=np.float32))


def get_backend(prefer: Optional[str] = None) -> Optional[EmbeddingBackend]:
    """Return the best available backend, or None when embeddings are off."""
    choice = (prefer or os.getenv("REPO_INSIGHT_EMBED_BACKEND", "auto")).lower()
    model = os.getenv("REPO_INSIGHT_EMBED_MODEL")
    url = os.getenv("REPO_INSIGHT_EMBED_URL")
    key = os.getenv("REPO_INSIGHT_EMBED_KEY")

    if choice == "none":
        return None

    if choice in ("remote", "auto") and url:
        try:
            return RemoteBackend(url, model or DEFAULT_REMOTE_MODEL, key)
        except Exception as exc:
            logger.warning("remote embedding endpoint %s unavailable: %s", url, exc)
            if choice == "remote":
                return None

    if choice in ("fastembed", "auto"):
        try:
            return FastEmbedBackend(model or DEFAULT_FASTEMBED_MODEL)
        except ImportError:
            logger.info("fastembed not installed — install with: pip install 'repo-insight-mcp[embed]'")
        except Exception as exc:
            logger.warning("fastembed unavailable: %s", exc)

    return None


# ---------------------------------------------------------------------------
# What actually gets embedded
# ---------------------------------------------------------------------------


CODE_CHARS = 1500     # of a function's or class's source, after its summary


def embedding_text(node: Node, code: Optional[str] = None) -> str:
    """Build the text embedded for a node.

    Summary first: a one-line description of behaviour is the strongest signal
    for a natural-language query. Structure and identifiers follow, so that a
    node with no prose is still findable by what it touches. Then the start of
    its source: on 219 Django tasks, adding it put the function a real fix
    changed first 72 times instead of 59, and in the top ten 155 instead of 141.
    """
    parts = [f"{node.kind} {node.name}"]
    if node.summary:
        parts.append(node.summary)
    elif node.docstring:
        parts.append(node.docstring.strip().split("\n\n")[0][:300])
    if node.qualname and node.qualname != node.name:
        parts.append(node.qualname.replace(".", " ").replace("/", " "))
    if node.module:
        parts.append(node.module.replace(".", " "))
    if node.params:
        parts.append("params " + " ".join(node.params[:8]))
    if node.return_type:
        parts.append(f"returns {node.return_type}")
    if node.raises:
        parts.append("raises " + " ".join(node.raises[:4]))
    if code:
        parts.append(code[:CODE_CHARS])
    return "\n".join(p for p in parts if p)


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:16]


__all__ = [
    "EmbeddingBackend", "FastEmbedBackend", "RemoteBackend",
    "get_backend", "embedding_text", "text_hash",
]
