"""Search finds identifiers by their words and code by its module path.

Found auditing `locate` on Sentry: `SlackActionEndpoint` was one token, so the word
"slack" never matched it, and nothing searched the path sentry/integrations/slack/.
Most of the misses were in the TypeScript frontend, where every name is camelCase.
"""
from __future__ import annotations

import sqlite3
import textwrap

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore, _fts_query, identifier_words, store_path
from tests.test_hierarchy import write


def test_identifier_words():
    assert identifier_words("SlackActionEndpoint") == "SlackActionEndpoint slack action endpoint"
    assert identifier_words("HTTPServerError").split()[1:] == ["http", "server", "error"]
    assert identifier_words("get_replay") == "get replay"           # snake_case: its words


def test_a_query_is_searched_by_words_without_the_glue():
    terms = _fts_query("fix(slack): Check the project access before updating replayContext")
    assert '"slack"' in terms and '"replay"' in terms and '"context"' in terms
    assert '"the"' not in terms and '"fix"' not in terms


def _repo(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    return write(tmp_path / "words", {
        "pkg/__init__.py": "",
        "pkg/integrations/__init__.py": "",
        "pkg/integrations/slack/__init__.py": "",
        "pkg/integrations/slack/action.py": textwrap.dedent("""
            class SlackActionEndpoint:
                def post(self, request):
                    return request
        """),
        "pkg/other.py": "def unrelated():\n    return 1\n",
        "web/replayContext.tsx": "export function ReplayContextProvider() { return null; }\n",
    })


def test_a_word_inside_a_name_or_a_path_is_found(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
        assert "pkg.integrations.slack.action.SlackActionEndpoint" in dict(store.search_lexical("slack"))
        found = dict(store.search_lexical("slack post"))
        assert "pkg.integrations.slack.action.SlackActionEndpoint.post" in found     # by its module path
        assert "web.replayContext.ReplayContextProvider" in dict(store.search_lexical("replay context"))


def test_a_v13_map_gets_its_search_rows_refilled(tmp_path, monkeypatch):
    repo = _repo(tmp_path, monkeypatch)
    with GraphStore.open(repo) as store:
        index_repository(repo, store)
    conn = sqlite3.connect(store_path(repo))
    conn.execute("UPDATE nodes_fts SET name = 'x', qualname = 'x'")       # rows as v13 wrote them
    conn.execute("UPDATE meta SET value = '13' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    with GraphStore.open(repo) as store:
        assert "pkg.integrations.slack.action.SlackActionEndpoint" in dict(store.search_lexical("slack"))
