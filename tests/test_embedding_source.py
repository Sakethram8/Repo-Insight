"""What gets embedded, when, and how the ranking uses it.

Embedding a function's source after its summary put the function a fix changed in the
top ten 155 times instead of 141 (219 Django tasks, 7 Nov 2026). Embedding only what a
question's words, names and calls propose ranked as well as embedding everything (117
fixes in as many repositories, 23 Dec 2026), so that is the default.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from repo_insight.config import project_config_path, set_value
from repo_insight.indexer import index_repository
from repo_insight.mcp.reading import rank_issue
from repo_insight.mcp.service import RepoInsightService
from repo_insight.search import Searcher, embedding_mode, embeddings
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


class Meaning(Recording):
    """Knows that a refund is money going back, whatever the words."""

    def encode(self, texts):
        self.texts += texts
        near = [any(w in t for w in ("give_back", "refund")) for t in texts]
        return np.array([[1, 0, 0, 0] if n else [0, 1, 0, 0] for n in near], dtype=np.float32)


@pytest.fixture
def shop(tmp_path):
    repo = write(tmp_path / "shop", {
        "shop/__init__.py": "",
        "shop/pay.py": "def give_back(customer):\n    return customer.wallet\n\n\n"
                       "def customer_label(customer):\n    return customer.name\n\n\n"
                       "def customer_age(customer):\n    return customer.age\n",
        "tests/test_pay.py": "def test_customer():\n    assert True\n"})
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        yield repo, store


def test_a_question_embeds_only_its_candidates_and_each_once(shop):
    repo, store = shop
    backend = Meaning()
    searcher = Searcher(store, backend=backend)
    names = ["shop.pay.customer_age", "shop.pay.give_back"]
    assert searcher.nearest("refund the customer", names) == ["shop.pay.give_back", "shop.pay.customer_age"]
    assert len(backend.texts) == 3                                  # the question and two functions
    searcher.nearest("refund the customer", names)
    assert len(backend.texts) == 4                                  # only the question again
    assert Searcher(store, backend=backend).nearest("refund", names)[0] == "shop.pay.give_back"
    assert len(backend.texts) == 5                                  # kept in the map, not in the process
    assert store.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 0
    assert embedding_mode(store) == "auto"                          # so indexing still embeds nothing


def test_an_edited_function_is_embedded_again(shop):
    repo, store = shop
    backend = Meaning()
    Searcher(store, backend=backend).nearest("refund", ["shop.pay.customer_age"])
    path = repo / "shop/pay.py"
    path.write_text(path.read_text().replace("customer.age", "customer.birthday"), encoding="utf-8")
    index_repository(repo, store)
    Searcher(store, backend=backend).nearest("refund", ["shop.pay.customer_age"])
    assert "customer.birthday" in backend.texts[-1]


def test_meaning_lifts_a_function_its_words_do_not(shop):
    repo, store = shop
    service = RepoInsightService(repo, store=store)
    issue = "customer is not paid when we refund\n\n`give_back` or another customer function is wrong"
    service.searcher.backend = Meaning()
    ordered, sources, _ = rank_issue(service, issue)
    assert ordered[0] == "shop.pay.give_back" and "meaning" in sources["shop.pay.give_back"]
    assert rank_issue(service, issue)[0] == ordered                 # the same question, the same answer


def test_the_setting_turns_it_off(shop):
    repo, store = shop
    set_value(project_config_path(repo), "embeddings.enabled", False)
    backend = Meaning()
    searcher = Searcher(store, backend=backend)
    assert searcher.nearest("refund", ["shop.pay.give_back"]) == [] and backend.texts == []
    assert not searcher.by_meaning
    set_value(project_config_path(repo), "embeddings.enabled", True)
    assert embedding_mode(store) == "all"


def test_a_slow_model_answers_in_time_and_goes_on_next_time(shop, monkeypatch):
    repo, store = shop
    monkeypatch.setattr("repo_insight.search.EMBED_BUDGET", -1.0)
    searcher = Searcher(store, backend=Meaning())
    assert searcher.nearest("refund", ["shop.pay.give_back"]) == []       # no time at all: words only
    monkeypatch.setattr("repo_insight.search.EMBED_BUDGET", 6.0)
    assert searcher.nearest("refund", ["shop.pay.give_back"]) == ["shop.pay.give_back"]


def test_a_failing_backend_never_fails_the_question(shop):
    class Broken(Meaning):
        def encode(self, texts):
            raise ConnectionError("endpoint gone")
    repo, store = shop
    service = RepoInsightService(repo, store=store)
    service.searcher.backend = Broken()
    assert rank_issue(service, "customer label is wrong")[0]


def test_a_question_does_not_wait_for_the_model_to_download(monkeypatch):
    release, loads = threading.Event(), []

    def slow():
        loads.append(1)
        release.wait(5)
        return Meaning()

    monkeypatch.setattr(embeddings, "get_backend", slow)
    monkeypatch.setattr(embeddings, "_shared", embeddings._Shared())
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "fastembed")
    started = time.monotonic()
    assert embeddings.shared_backend(wait=0.05) is None and time.monotonic() - started < 2
    release.set()
    assert embeddings.shared_backend(wait=5) is not None and loads == [1]    # loaded once
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    assert embeddings.shared_backend(wait=5) is None


def test_models_are_kept_where_a_restart_does_not_remove_them(monkeypatch, tmp_path):
    monkeypatch.delenv("FASTEMBED_CACHE_PATH", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert embeddings.model_folder() == tmp_path / "repo-insight" / "models"
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "chosen"))
    assert embeddings.model_folder() == tmp_path / "chosen"


def test_a_question_is_written_as_the_model_expects():
    assert embeddings.query_text("fastembed:BAAI/bge-small-en-v1.5", "why").startswith("Represent this sentence")
    assert embeddings.query_text("remote:nomic-embed-text", "why") == "why"


def test_a_long_question_is_embedded_in_pieces():
    from repo_insight.search.embeddings import MAX_PIECES, PIECE_CHARS, closeness, question_pieces
    assert question_pieces("refund the customer") == ["refund the customer"]
    issue = ("Refund gives the wrong amount\n\n### Checks\n- [x] I searched the issues\n- [ ] I read the README\n\n"
             "### What happened\n" + "The customer is paid twice. " * 60 + "\n\n### Expected\nOne payment for each order, please.")
    pieces = question_pieces(issue)
    assert pieces[0] == "Refund gives the wrong amount" and "One payment" in pieces[-1]
    assert not any("I searched the issues" in piece for piece in pieces)
    assert 3 < len(pieces) <= MAX_PIECES + 1 and all(len(piece) <= PIECE_CHARS for piece in pieces)
    assert len(question_pieces("word " * 100_000)) <= MAX_PIECES + 1
    for odd in ("- [x] done", "\n\n\n#", "a\nb", "x"):                  # never nothing to embed
        assert question_pieces(odd) and all(question_pieces(odd)), odd
    # The mean of the best three pieces: a function near most of the issue beats one near a stray line.
    question = np.eye(5, dtype=np.float32)
    near_three, near_one = [.5, .5, .5, 0, 0], [0, 0, 0, 0, .9]
    scores = closeness(np.array([near_three, near_one], dtype=np.float32), question)
    assert scores[0] > scores[1]


def _init(root, monkeypatch, backend, downloaded, seconds=5.0):
    import repo_insight.init as init
    from repo_insight.search import embeddings
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "fastembed")
    monkeypatch.setattr(init.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(init, "model_downloaded", lambda: downloaded)
    monkeypatch.setattr(init, "MODEL_DOWNLOAD_WAIT", seconds)
    monkeypatch.setattr(embeddings, "get_backend", backend)
    monkeypatch.setattr(embeddings, "_shared", embeddings._Shared())
    said: list[str] = []
    assert init.run_init(root, yes=True, agents="", say=said.append) == 0
    return "\n".join(said), init._check_search(root)


def test_init_says_it_is_downloading_the_model_and_only_when_it_is(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    ready = type("Ready", (), {"name": "test-model", "dim": 2})()
    said, check = _init(tmp_path, monkeypatch, lambda: ready, downloaded=False)
    assert said.index("downloading the search model") < said.index("search by meaning ready (test-model)")
    said, check = _init(tmp_path, monkeypatch, lambda: ready, downloaded=True)
    assert "downloading" not in said and "ready" in said
    assert check.detail.startswith("by meaning and words")


def test_init_goes_on_when_the_download_stalls_or_fails(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    stalled, started = threading.Event(), time.monotonic()
    try:
        said, check = _init(tmp_path, monkeypatch, lambda: stalled.wait(30) and None, downloaded=False, seconds=0.2)
    finally:
        stalled.set()
    assert "search uses words for now" in said and time.monotonic() - started < 10
    assert "until the search model" in check.detail
    said, _ = _init(tmp_path, monkeypatch, lambda: None, downloaded=False)
    assert "search uses words for now" in said
