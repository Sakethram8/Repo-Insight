# search/embeddings.py
"""Embedding backends, in preference order.

  1. fastembed  — ONNX bge-small-en-v1.5, 67 MB model, CPU, no torch, no server.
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
import re
import threading
import time
from pathlib import Path
from typing import Optional, Protocol

import numpy as np

from ..model import Node

logger = logging.getLogger(__name__)

DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_REMOTE_MODEL = "nomic-embed-text"

# Some models are trained with a sentence in front of the question, none before the text.
_QUERY_PREFIX = {
    "bge-small-en": "Represent this sentence for searching relevant passages: ",
    "bge-base-en": "Represent this sentence for searching relevant passages: ",
    "bge-large-en": "Represent this sentence for searching relevant passages: ",
    "arctic-embed": "Represent this sentence for searching relevant passages: ",
    "coderankembed": "Represent this query for searching relevant code: ",
    "nomic-embed-code": "Represent this query for searching relevant code: ",
}


def query_text(model: str, query: str) -> str:
    """*query* as *model* expects a question to be written."""
    for name, prefix in _QUERY_PREFIX.items():
        if name in model.lower():
            return prefix + query
    return query


PIECE_CHARS, MAX_PIECES = 700, 8                # a piece fits the model's window
_CHECKBOX = re.compile(r"^\s*[-*] \[[ xX]\].*$", re.M)


def question_pieces(text: str) -> list[str]:
    """A long question in parts to embed one by one: its first line, then its paragraphs.

    The model reads 256 tokens, which in a 2026 issue is often a checklist and headings:
    embedded whole, vectors alone put the function a fix changed at a mean 1/rank of 0.291
    on new repositories, in pieces 0.316 (189 fixes: 0.348 and 0.372)."""
    text = _CHECKBOX.sub("", text).strip() or text.strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    pieces, current = [], ""
    for paragraph in re.split(r"\n\s*\n|\n(?=#)", text):
        for start in range(0, len(paragraph), PIECE_CHARS):
            part = paragraph[start:start + PIECE_CHARS]
            if current.strip() and len(current) + len(part) > PIECE_CHARS:
                pieces.append(current.strip())
                current = ""
            current += "\n" + part
    pieces.append(current.strip())
    first = lines[0][:PIECE_CHARS] if len(lines) > 1 else ""
    kept = [piece for piece in pieces if len(piece) > 25][:MAX_PIECES]
    return list(dict.fromkeys(piece for piece in (first, *kept) if piece)) or [text]


def closeness(vectors: np.ndarray, question: np.ndarray) -> np.ndarray:
    """How near each row of *vectors* is to a question of one or more pieces: the mean of
    its three best matches, so one stray paragraph neither hides nor makes a result."""
    scores = vectors @ question.T
    best = min(3, scores.shape[1])
    return np.sort(scores, axis=1)[:, -best:].mean(axis=1)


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


# Measured on 64 functions (24-core CPU): 256 tokens instead of 512 is a third faster and
# ranked no worse on 117 fixes (0.440 against 0.431, mean reciprocal rank); 128 did. Six
# threads are as fast as all, and leave the machine to its user.
MAX_TOKENS = 256
THREADS = min(6, max(1, (os.cpu_count() or 2) // 2))


class FastEmbedBackend:
    """ONNX embeddings — the default. No torch, no GPU, no server."""

    def __init__(self, model_name: str = DEFAULT_FASTEMBED_MODEL):
        from fastembed import TextEmbedding

        self.name = f"fastembed:{model_name}"
        folder = str(model_folder())
        try:                                  # it reports "not downloaded yet" as an ERROR
            from loguru import logger as loguru
            loguru.disable("fastembed")
        except ImportError:
            pass
        try:                                  # already here: no network request at all
            self._model = TextEmbedding(model_name=model_name, cache_dir=folder, threads=THREADS,
                                        local_files_only=True)
        except Exception:
            logger.info("downloading the search model %s", model_name)
            self._model = TextEmbedding(model_name=model_name, cache_dir=folder, threads=THREADS)
        try:
            self._model.model.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        except AttributeError:                # another fastembed: slower, not wrong
            logger.debug("fastembed's tokenizer is not where it was; texts keep its own limit")
        self.dim = len(next(iter(self._model.embed(["probe"]))))

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.array(list(self._model.embed(texts, batch_size=8)), dtype=np.float32))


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


def model_folder() -> Path:
    """Where downloaded models are kept. fastembed's own choice is the temporary folder,
    which a restart empties: the model would be downloaded again after each one."""
    chosen = os.getenv("FASTEMBED_CACHE_PATH")
    if chosen:
        return Path(chosen)
    if os.name == "nt":
        base = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "repo-insight" / "models"


def model_downloaded() -> bool:
    """Whether a search model is on this machine (or comes from a server of the user's)."""
    return bool(os.getenv("REPO_INSIGHT_EMBED_URL")) or next(model_folder().rglob("*.onnx"), None) is not None


class _Shared:
    """One backend per process, loaded on a thread of its own."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.key: Optional[tuple] = None
        self.done = threading.Event()
        self.backend: Optional[EmbeddingBackend] = None
        self.failed_at = 0.0


_shared = _Shared()
RETRY_AFTER = 300.0       # seconds before a backend that failed to load is tried again


def shared_backend(wait: float = 0.0) -> Optional[EmbeddingBackend]:
    """The process's backend, or None while it is loading (or there is none).

    The first use downloads the model; a question must not wait minutes for that, so
    loading runs in the background and the question waits at most *wait* seconds."""
    key = tuple(os.getenv(f"REPO_INSIGHT_EMBED_{name}") for name in ("BACKEND", "MODEL", "URL", "KEY"))
    if (key[0] or "").lower() == "none":
        return None
    with _shared.lock:
        stale = (_shared.done.is_set() and _shared.backend is None
                 and time.monotonic() - _shared.failed_at > RETRY_AFTER)
        if _shared.key != key or stale:
            _shared.key, _shared.backend, done = key, None, threading.Event()
            _shared.done = done

            def load() -> None:
                backend = get_backend()
                with _shared.lock:
                    if _shared.done is done:           # else the settings changed meanwhile
                        _shared.backend, _shared.failed_at = backend, time.monotonic()
                done.set()

            threading.Thread(target=load, daemon=True, name="repo-insight-search-model").start()
        done = _shared.done
    done.wait(wait)
    return _shared.backend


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
    "get_backend", "shared_backend", "model_downloaded", "query_text", "model_folder", "embedding_text", "text_hash",
]
