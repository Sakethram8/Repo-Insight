"""The workflow tools (0.7; split in 0.7.3 so running a command is a tool of its own), a
small tool list, embeddings and hooks opt-in."""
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
from repo_insight.mcp import (
    AGENT_GUIDE, INSTRUCTIONS, SLOW_TOOLS, TOOL_ANNOTATIONS, agent_tool_names, client_tool_definitions,
    dispatch, offered_prompts, offered_tools,
)
from repo_insight.paths import child_env
from repo_insight.mcp.service import RepoInsightService
from repo_insight.mcp.workspace import Workspace
from repo_insight.store import GraphStore
from tests.test_hierarchy import write
from tests.test_trace import APP, ISSUE, PYTEST

# -- the tool list ------------------------------------------------------------------


def test_the_tool_list_fits_its_token_budget():
    tools_list = client_tool_definitions()
    assert {tool["name"] for tool in tools_list} == {"debug_context", "trace_failing_test",
                                                    "inspect_symbol"}
    # ~475: the guidance on failing_test_cmd is most of it; 0.5's five tools were ~657
    assert len(json.dumps(tools_list)) / 4 < 500


def test_the_legacy_tools_are_still_there_on_request():
    assert len(client_tool_definitions(legacy=True)) == 5


def test_only_trace_failing_test_runs_a_command():
    tools = {tool["name"]: tool for tool in client_tool_definitions()}
    assert "failing_test_cmd" not in tools["debug_context"]["input_schema"]["properties"]
    trace = tools["trace_failing_test"]["input_schema"]
    assert set(trace["required"]) == {"issue_text", "failing_test_cmd"}
    cmd = trace["properties"]["failing_test_cmd"]["description"]
    assert "no shell" in cmd and "go test" in cmd and "::test" in cmd
    for name in ("debug_context", "trace_failing_test"):
        assert tools[name]["input_schema"]["properties"]["max_results"] == {
            "type": "integer", "minimum": 1, "maximum": 10, "default": 5}
    props = tools["inspect_symbol"]["input_schema"]["properties"]
    assert "debug_context" in props["symbol_id"]["description"]
    assert [props[k]["default"] for k in ("include_source", "include_callers", "include_tests")] \
        == [True, False, False]
    assert SLOW_TOOLS == {"trace_failing_test"}


def test_every_tool_carries_annotations():
    import mcp.types as types
    assert set(TOOL_ANNOTATIONS) == {t["name"] for t in offered_tools(True) + offered_tools(True, True)}
    for name, hints in TOOL_ANNOTATIONS.items():
        types.ToolAnnotations(**hints)                      # valid for the installed SDK
        assert hints["openWorldHint"] is False
    assert TOOL_ANNOTATIONS["trace_failing_test"]["destructiveHint"] is True
    assert TOOL_ANNOTATIONS["trace_failing_test"]["readOnlyHint"] is False
    for name in ("debug_context", "inspect_symbol", "summary_work", "search_code", "who_calls"):
        assert TOOL_ANNOTATIONS[name] == {"readOnlyHint": True, "destructiveHint": False,
                                          "openWorldHint": False}
    assert TOOL_ANNOTATIONS["submit_summaries"]["readOnlyHint"] is False
    assert TOOL_ANNOTATIONS["submit_summaries"]["destructiveHint"] is False


def test_prompts_and_guides_name_only_tools_the_agent_can_call():
    """Every tool named in an exposed prompt, INSTRUCTIONS or AGENT_GUIDE is offered."""
    import re
    from repo_insight import mcp
    known = set(mcp._HANDLERS)

    def named(text):            # backtick-quoted, or written as a call / a bare word
        words = set(re.findall(r"`([A-Za-z_]+)", text)) | set(re.findall(r"\b([a-z_]+)\b", text))
        return words & known

    for agent_mode in (False, True):
        for legacy in (False, True):
            allowed = agent_tool_names(agent_mode, legacy)
            for name, prompt in offered_prompts(agent_mode, legacy).items():
                assert named(mcp._prompt_text(prompt)) <= allowed, name
    allowed = agent_tool_names()
    for text in (INSTRUCTIONS, AGENT_GUIDE):
        assert named(text) <= allowed, named(text) - allowed
        assert "search_code" not in text and "::test_y" not in text
    assert {"debug_context", "trace_failing_test", "inspect_symbol"} <= named(AGENT_GUIDE)
    assert "onboard" not in offered_prompts()
    # a prompt naming an internal tool is never offered
    mcp.PROMPTS["tour"] = {"description": "", "arguments": [], "agent_mode": False,
                           "text": lambda: "Start with `browse`, then `get_node`."}
    try:
        assert "tour" not in offered_prompts() and "tour" not in offered_prompts(True, True)
    finally:
        del mcp.PROMPTS["tour"]


# -- debug_context, trace_failing_test and inspect_symbol ------------------------------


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


def test_trace_failing_test_traces_a_failing_test_command(shop, monkeypatch):
    root, service = shop
    import repo_insight.trace as trace_module
    calls = []
    real = trace_module.trace
    monkeypatch.setattr(trace_module, "trace", lambda *a, **k: calls.append((a[1], k)) or real(*a, **k))
    command = f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider tests"
    text = dispatch("trace_failing_test", {"issue_text": ISSUE, "failing_test_cmd": command}, service)
    assert isinstance(text, str) and calls and calls[0][0][-1] == "tests"
    assert calls[0][1]["timeout"] == 120
    assert text.startswith("trace: 3 tests ran, 1 failed: tests/test_pricing.py::test_discount")
    first = next(line for line in text.splitlines() if line.startswith("1. "))
    assert first.startswith("1. [runtime-trace] | shop.pricing.discount | shop/pricing.py:")
    assert first.endswith("| tests/test_pricing.py::test_discount")
    assert "calls: shop.pricing.total" in text
    assert "{" not in text                                  # plain text, not JSON
    assert service.store.get_meta("trace_command")          # the after-edit hook can rerun it


def test_debug_context_never_runs_anything(shop, monkeypatch):
    root, service = shop
    import repo_insight.trace as trace_module
    monkeypatch.setattr(trace_module, "trace", lambda *a, **k: pytest.fail("traced from debug_context"))
    text = dispatch("debug_context", {"issue_text": "pricing.discount applies the rate twice to the total",
                                      "max_results": 2}, service)
    suspects = [line for line in text.splitlines() if line[:3] in ("1. ", "2. ", "3. ")]
    assert 1 <= len(suspects) <= 2 and "[static-call] | shop.pricing.discount" in suspects[0]
    assert "[runtime-trace]" not in text and not text.startswith("trace:")
    vague = dispatch("debug_context", {"issue_text": "the discount is applied twice"}, service)
    assert "[inferred] | shop.pricing.discount" in vague      # only words in common: says so
    refused = dispatch("debug_context", {"issue_text": ISSUE, "failing_test_cmd": "pytest"}, service)
    assert "bad arguments" in refused["error"]               # the command goes nowhere


def test_trace_failing_test_shows_a_command_that_cannot_run(shop):
    _, service = shop
    text = dispatch("trace_failing_test", {"issue_text": ISSUE,
                                           "failing_test_cmd": "no-such-runner-x1 t"}, service)
    assert "trace: 0 tests ran" in text and "could not run no-such-runner-x1" in text
    assert "shop.pricing.discount" in text                  # the issue still ranks
    assert dispatch("trace_failing_test", {"issue_text": ISSUE, "failing_test_cmd": "  "},
                    service) == "error: failing_test_cmd is empty"


def test_inspect_symbol(shop):
    root, service = shop
    text = dispatch("inspect_symbol", {"symbol_id": "discount", "include_callers": True,
                                       "include_tests": True}, service)
    lines = text.splitlines()
    assert lines[0].startswith("shop.pricing.discount | function | shop/pricing.py:")
    assert "tests: tests/test_pricing.py::test_discount" in text
    bare = dispatch("inspect_symbol", {"symbol_id": "shop.pricing.total", "include_source": False}, service)
    assert "def total" not in bare and "callers" not in bare


def test_inspect_symbol_numbers_each_source_line(shop):
    root, service = shop
    text = dispatch("inspect_symbol", {"symbol_id": "shop.pricing.discount"}, service)
    start = int(text.splitlines()[0].split(":")[1].split("-")[0])
    numbered = [line for line in text.splitlines() if line.startswith(f"{start}: ")]
    assert numbered == [f"{start}: def discount(prices, rate):"] or numbered[0].startswith(f"{start}: def discount(")
    file_lines = (root / "shop/pricing.py").read_text(encoding="utf-8").splitlines()
    for line in text.splitlines()[1:]:
        number, sep, body = line.partition(": ")
        if sep and number.isdigit():
            assert file_lines[int(number) - 1] == body


def test_inspect_symbol_says_why_a_module_has_no_callers(shop):
    _, service = shop
    text = dispatch("inspect_symbol", {"symbol_id": "shop.pricing", "include_source": False,
                                       "include_callers": True, "include_tests": True}, service)
    assert "callers: only tracked for functions and classes (this is a module)" in text
    assert "tests: only tracked for functions and classes (this is a module)" in text


def test_a_missing_symbol_is_an_error(shop):
    _, service = shop
    text = dispatch("inspect_symbol", {"symbol_id": "nothing_like_it"}, service)
    assert text.startswith("error: 'nothing_like_it' is not in the map")
    assert "debug_context" in text and "search_code" not in text
    near = dispatch("inspect_symbol", {"symbol_id": "pkg.discount"}, service)
    assert near.startswith("error: ") and "did you mean: shop.pricing.discount" in near


def test_through_the_server_trace_runs_off_the_event_loop(shop):
    root, _ = shop
    workspace = Workspace(cwd=root, embed=False, stale_check_interval=0)
    command = f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider tests"
    text = anyio.run(workspace.call, "trace_failing_test", {"issue_text": ISSUE, "failing_test_cmd": command})
    assert "[runtime-trace] | shop.pricing.discount" in text
    assert "unknown tool" in anyio.run(workspace.call, "search_code", {"query": "x"})["error"]


# -- secrets never reach a test command ---------------------------------------------


def test_child_env_drops_credentials():
    env = child_env({"PATH": "/bin", "HOME": "/h", "OPENAI_API_KEY": "x", "github_token": "x",
                     "AWS_PROFILE": "x", "ANTHROPIC_BASE_URL": "x", "GH_HOST": "x", "DB_PASSWORD": "x",
                     "MY_SECRET": "x", "GOOGLE_API_KEY": "x", "GEMINI_API_KEY": "x",
                     "REPO_INSIGHT_SUMMARY_KEY": "x", "GOFLAGS": "-mod=mod", "PYTHONPATH": "p",
                     "TOKENIZERS_PARALLELISM": "false"})
    assert env == {"PATH": "/bin", "HOME": "/h", "GOFLAGS": "-mod=mod", "PYTHONPATH": "p",
                   "TOKENIZERS_PARALLELISM": "false"}


def test_a_traced_command_cannot_read_the_servers_keys(shop, monkeypatch, tmp_path):
    root, service = shop
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-leak")
    monkeypatch.setenv("SOME_SERVICE_TOKEN", "leak")
    monkeypatch.setenv("REPO_INSIGHT_HARMLESS", "kept")
    seen = tmp_path / "env.json"
    (root / "tests/test_env.py").write_text(textwrap.dedent(f"""
        import json, os
        def test_env():
            with open({str(seen)!r}, "w") as handle:
                json.dump(dict(os.environ), handle)
    """), encoding="utf-8")
    command = f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider tests/test_env.py"
    dispatch("trace_failing_test", {"issue_text": ISSUE, "failing_test_cmd": command}, service)
    env = json.loads(seen.read_text(encoding="utf-8"))
    assert "ANTHROPIC_API_KEY" not in env and "SOME_SERVICE_TOKEN" not in env
    assert env["REPO_INSIGHT_HARMLESS"] == "kept"


def test_commands_the_user_runs_keep_their_environment(shop, monkeypatch, tmp_path):
    """CLI observe and trace: the user's own suites may need their credentials."""
    from repo_insight.observe import observe
    from repo_insight.trace import trace
    root, service = shop
    monkeypatch.setenv("AWS_PROFILE", "sandbox")
    for name, run in (("observe", lambda cmd: observe(service.store, cmd, cwd=root)),
                      ("trace", lambda cmd: trace(service.store, cmd, cwd=root))):
        seen = tmp_path / f"{name}.json"
        script = f"import json, os; json.dump(sorted(os.environ), open({str(seen)!r}, 'w'))"
        run([sys.executable, "-c", script])
        assert "AWS_PROFILE" in json.loads(seen.read_text(encoding="utf-8")), name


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
