"""Phase 1 of 0.7: two workflow tools, a small tool list, embeddings and hooks opt-in."""
from __future__ import annotations

import json
import shlex
import sys
import textwrap

import anyio
import pytest

from repo_insight.cli import main
from repo_insight.indexer import index_repository
from repo_insight.init import run_init
from repo_insight.mcp import client_tool_definitions, dispatch
from repo_insight.mcp.service import RepoInsightService
from repo_insight.mcp.workspace import Workspace
from repo_insight.store import GraphStore
from tests.test_hierarchy import write
from tests.test_trace import APP, ISSUE, PYTEST

# -- the tool list ------------------------------------------------------------------


def test_the_tool_list_fits_its_token_budget():
    tools_list = client_tool_definitions()
    assert {tool["name"] for tool in tools_list} == {"debug_context", "inspect_symbol"}
    assert len(json.dumps(tools_list)) / 4 < 450


def test_the_legacy_tools_are_still_there_on_request():
    assert len(client_tool_definitions(legacy=True)) == 5


# -- debug_context and inspect_symbol -----------------------------------------------


@pytest.fixture
def shop(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
    root = write(tmp_path / "proj", {k: textwrap.dedent(v) for k, v in {**APP, **PYTEST}.items()})
    store = GraphStore.open(root)
    index_repository(root, store)
    store.close()
    service = RepoInsightService(root)
    yield root, service
    service.store.close()


def test_debug_context_traces_a_failing_test_command(shop, monkeypatch):
    root, service = shop
    import repo_insight.trace as trace_module
    calls = []
    real = trace_module.trace
    monkeypatch.setattr(trace_module, "trace", lambda *a, **k: calls.append(a[1]) or real(*a, **k))
    command = f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider tests"
    text = dispatch("debug_context", {"issue_text": ISSUE, "failing_test_cmd": command}, service)
    assert isinstance(text, str) and calls and calls[0][-1] == "tests"
    assert text.startswith("trace: 3 tests ran, 1 failed: tests/test_pricing.py::test_discount")
    first = next(line for line in text.splitlines() if line.startswith("1. "))
    assert first.startswith("1. [runtime-trace] | shop.pricing.discount | shop/pricing.py:")
    assert first.endswith("| tests/test_pricing.py::test_discount")
    assert "calls: shop.pricing.total" in text
    assert "{" not in text                                  # plain text, not JSON
    assert service.store.get_meta("trace_command")          # the after-edit hook can rerun it


def test_debug_context_without_a_command_only_locates(shop, monkeypatch):
    root, service = shop
    import repo_insight.trace as trace_module
    monkeypatch.setattr(trace_module, "trace", lambda *a, **k: pytest.fail("traced without a command"))
    text = dispatch("debug_context", {"issue_text": "pricing.discount applies the rate twice to the total",
                                      "max_results": 2}, service)
    suspects = [line for line in text.splitlines() if line[:3] in ("1. ", "2. ", "3. ")]
    assert 1 <= len(suspects) <= 2 and "[static-call] | shop.pricing.discount" in suspects[0]
    assert "[runtime-trace]" not in text and not text.startswith("trace:")
    vague = dispatch("debug_context", {"issue_text": "the discount is applied twice"}, service)
    assert "[inferred] | shop.pricing.discount" in vague      # only words in common: says so


def test_debug_context_shows_a_command_that_cannot_run(shop):
    _, service = shop
    text = dispatch("debug_context", {"issue_text": ISSUE, "failing_test_cmd": "no-such-runner-x1 t"},
                    service)
    assert "trace: 0 tests ran" in text and "could not run no-such-runner-x1" in text
    assert "shop.pricing.discount" in text                  # the issue still ranks


def test_inspect_symbol(shop):
    _, service = shop
    text = dispatch("inspect_symbol", {"symbol_id": "discount", "include_callers": True,
                                       "include_tests": True}, service)
    lines = text.splitlines()
    assert lines[0].startswith("shop.pricing.discount | function | shop/pricing.py:")
    assert "tests: tests/test_pricing.py::test_discount" in text
    assert any(line.startswith("def discount(") for line in lines)
    bare = dispatch("inspect_symbol", {"symbol_id": "shop.pricing.total", "include_source": False}, service)
    assert "def total" not in bare and "callers" not in bare
    assert "not in the map" in dispatch("inspect_symbol", {"symbol_id": "nothing_like_it"}, service)


def test_through_the_server_debug_context_runs_off_the_event_loop(shop):
    root, _ = shop
    workspace = Workspace(cwd=root, embed=False, stale_check_interval=0)
    command = f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider tests"
    text = anyio.run(workspace.call, "debug_context", {"issue_text": ISSUE, "failing_test_cmd": command})
    assert "[runtime-trace] | shop.pricing.discount" in text
    assert "unknown tool" in anyio.run(workspace.call, "search_code", {"query": "x"})["error"]


# -- embeddings and hooks are opt-in ------------------------------------------------


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "bin").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # Windows reads the home folder from here
    monkeypatch.setenv("APPDATA", f"{home}/AppData/Roaming")
    monkeypatch.setenv("PATH", str(home / "bin"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.delenv("REPO_INSIGHT_EMBED_BACKEND", raising=False)
    return home


def _count_embedding(monkeypatch) -> list:
    import repo_insight.search as search_module
    used = []
    monkeypatch.setattr(search_module.Searcher, "embed_missing",
                        lambda self, *a, **k: used.append(1) or 0)
    monkeypatch.setattr(search_module, "get_backend", lambda *a, **k: used.append("model") or None)
    return used


def test_init_makes_no_embeddings_unless_asked(sample_repo, home, monkeypatch):
    used = _count_embedding(monkeypatch)
    said = []
    assert run_init(sample_repo, yes=True, agents="", say=said.append) == 0
    assert used == [] and "--embed" in "\n".join(said)
    run_init(sample_repo, yes=True, agents="", embed=True, say=said.append)
    assert used == [1]


def test_index_embeds_only_when_asked_or_already_embedded(sample_repo, home, monkeypatch):
    used = _count_embedding(monkeypatch)
    assert main(["index", str(sample_repo)]) == 0
    assert used == []
    assert main(["index", str(sample_repo), "--embed"]) == 0
    assert used == [1]
    with GraphStore.open(sample_repo) as store:                # once a map has embeddings,
        store.conn.execute("INSERT INTO embeddings(node_id, dim, vec, text_hash) "
                           "VALUES('app.auth.login', 1, x'00000000', 'h')")
        store.conn.commit()
    assert main(["index", str(sample_repo)]) == 0              # they are kept current
    assert used == [1, 1]
    assert main(["index", str(sample_repo), "--no-embed"]) == 0
    assert used == [1, 1]


def test_init_adds_hooks_only_with_with_hooks(sample_repo, home):
    run_init(sample_repo, yes=True, agents="claude", say=lambda m: None)
    assert (sample_repo / ".mcp.json").exists()
    assert not (sample_repo / ".claude/settings.local.json").exists()
    run_init(sample_repo, yes=True, agents="claude", hooks=True, say=lambda m: None)
    settings = json.loads((sample_repo / ".claude/settings.local.json").read_text(encoding="utf-8"))
    assert "repo_insight.hooks checked" in json.dumps(settings)
    # the choice is remembered: a later connect keeps the hooks
    assert main(["-C", str(sample_repo), "connect", "--agent", "claude", "--scope", "project"]) == 0
    assert (sample_repo / ".claude/settings.local.json").exists()
