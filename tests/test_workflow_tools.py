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
    assert {tool["name"] for tool in tools_list} == {"codebase_search", "read_symbol", "blast_radius",
                                                     "trace_bug", "check_changes"}
    # ~750 tokens. Saying when to use a tool costs ~200 more than only saying what it
    # returns, and is what makes a model call it (0 of 10 tasks without, 4 of 10 with).
    assert len(json.dumps(tools_list)) / 4 < 800


def test_the_legacy_tools_are_still_there_on_request():
    assert len(client_tool_definitions(legacy=True)) == 5


def test_only_trace_bug_runs_a_command():
    tools = {tool["name"]: tool for tool in client_tool_definitions()}
    assert "failing_test_cmd" not in tools["codebase_search"]["input_schema"]["properties"]
    trace = tools["trace_bug"]["input_schema"]
    assert trace["required"] == ["failing_test_cmd"]
    cmd = trace["properties"]["failing_test_cmd"]["description"]
    assert "no shell" in cmd and "go test" in cmd and "::test" in cmd
    assert tools["codebase_search"]["input_schema"]["properties"]["max_results"] == {
        "type": "integer", "minimum": 1, "maximum": 10, "default": 3}
    props = tools["read_symbol"]["input_schema"]["properties"]
    assert "codebase_search" in props["symbol"]["description"]
    assert [props[k]["default"] for k in ("include_source", "include_callers", "include_tests")] \
        == [True, False, False]
    assert SLOW_TOOLS == {"trace_bug", "trace_failing_test"}      # the second is its old name


def test_a_search_names_what_else_the_likeliest_files_hold(tmp_path, monkeypatch):
    """The search finds the file; the helper to fix shares no word with the issue."""
    from repo_insight.mcp import workflow
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    root = write(tmp_path / "asm", {
        "asm/tables.py": """
            def patch_jump_table(asm):
                \"\"\"Rewrite the jump table of a switch.\"\"\"
                return [_is_relocatable(line) for line in asm]


            def _is_relocatable(line):
                def inner():
                    return line
                return inner()


            class Reader:
                def feed(self, data):
                    return data
        """,
        "asm/other.py": "def unrelated():\n    return 1\n",
        "tests/test_tables.py": "from asm.tables import patch_jump_table\n\n\ndef test_jump_table():\n    assert patch_jump_table([]) == []\n"})
    index_repository(root)
    service = RepoInsightService(root)
    said = workflow.codebase_search(service, "show better information in the jump table of a switch", 1)
    (line,) = [line for line in said.splitlines() if line.startswith("- asm/tables.py: ")]
    names = line.split(": ", 1)[1].split(", ")
    assert names == ["_is_relocatable", "Reader", "Reader.feed"]       # not the place shown, a test, or an inner function
    assert "unrelated" not in said                                     # nothing in that file matched
    # Every name listed can be read as it is written there.
    for name in names:
        assert workflow.read_symbol(service, name).splitlines()[0].count("asm.tables." + name), name
    # A file with more than fit keeps what the places shown call, and says how many are left.
    monkeypatch.setattr(workflow, "OUTLINE_NAMES", 1)
    shown = ["asm.tables.patch_jump_table"]
    assert workflow._outlines(service, shown, shown)[1:] == ["- asm/tables.py: _is_relocatable, … 2 more"]


def test_the_first_place_comes_with_its_code(tmp_path, monkeypatch):
    """Reading the first place was the model's next step in half of its searches."""
    from repo_insight.mcp import workflow
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    filler = "".join(f"    step_{i} = {i}\n" for i in range(80))
    root = write(tmp_path / "app", {
        "app/tax.py": "def apply_tax(price):\n    return price * 1.2\n",
        "app/long.py": f"def convert_invoice(rows):\n    total = 0\n{filler}"
                       "    if rows.currency_mismatch:\n        raise ValueError(rows)\n" + filler + "    return total\n"})
    index_repository(root)
    service = RepoInsightService(root)
    said = workflow.codebase_search(service, "apply_tax returns the wrong price").splitlines()
    assert "2:     return price * 1.2" in said
    assert not any(line.strip().startswith("calls:") for line in said[:said.index("2:     return price * 1.2")])
    # Of a long function: how it starts, and the part the question is about.
    said = workflow.codebase_search(service, "convert_invoice: currency mismatch is not raised").splitlines()
    assert "1: def convert_invoice(rows):" in said and "83:     if rows.currency_mismatch:" in said
    assert "20:     step_17 = 17" not in said
    assert any("more lines: read_symbol(app.long.convert_invoice)" in line for line in said)


def test_answers_name_the_tools_as_the_calling_agent_does(tmp_path, monkeypatch):
    """An answer ending in "next: read_symbol(symbol)" made a model call a tool OpenCode does not have."""
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    root = write(tmp_path / "app", {"app/a.py": "def read_symbol_table():\n    return blast_radius(1)\n\n\ndef blast_radius(x):\n    return x\n"})
    index_repository(root)
    workspace = Workspace(root)
    async def ask(client, tool, **arguments):
        return await workspace.call(tool, arguments, client=client)
    for client, prefix in (("opencode", "repo-insight_"), ("claude-code", "mcp__repo-insight__"), ("other", ""), (None, "")):
        workspace = Workspace(root)
        said = anyio.run(lambda: ask(client, "codebase_search", query="read the symbol table"))
        assert f"next: {prefix}read_symbol(symbol) for any other code, {prefix}blast_radius(symbol)" in said
        assert "app.a.read_symbol_table" in said and "2:     return blast_radius(1)" in said     # code keeps its names
        lost = anyio.run(lambda: ask(client, "read_symbol", symbol="zzqx"))
        assert f"call {prefix}codebase_search with words" in lost


def test_every_tool_carries_annotations():
    import mcp.types as types
    assert set(TOOL_ANNOTATIONS) == {t["name"] for t in offered_tools(True) + offered_tools(True, True)}
    for name, hints in TOOL_ANNOTATIONS.items():
        types.ToolAnnotations(**hints)                      # valid for the installed SDK
        assert hints["openWorldHint"] is False
    assert TOOL_ANNOTATIONS["trace_bug"]["destructiveHint"] is True
    assert TOOL_ANNOTATIONS["trace_bug"]["readOnlyHint"] is False
    for name in ("codebase_search", "read_symbol", "check_changes", "summary_work",
                 "search_code", "who_calls"):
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
        assert "::test_y" not in text
    assert {"codebase_search", "read_symbol", "blast_radius", "trace_bug",
            "check_changes"} <= named(AGENT_GUIDE) & named(INSTRUCTIONS)
    assert "onboard" not in offered_prompts()
    # a prompt naming an internal tool is never offered
    mcp.PROMPTS["tour"] = {"description": "", "arguments": [], "agent_mode": False,
                           "text": lambda: "Start with `browse`, then `get_node`."}
    try:
        assert "tour" not in offered_prompts() and "tour" not in offered_prompts(True, True)
    finally:
        del mcp.PROMPTS["tour"]


# -- codebase_search, trace_bug and read_symbol ------------------------------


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


def test_trace_bug_traces_a_failing_test_command(shop, monkeypatch):
    root, service = shop
    import repo_insight.trace as trace_module
    calls = []
    real = trace_module.trace
    monkeypatch.setattr(trace_module, "trace", lambda *a, **k: calls.append((a[1], k)) or real(*a, **k))
    command = f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider tests"
    text = dispatch("trace_bug", {"issue_text": ISSUE, "failing_test_cmd": command}, service)
    assert isinstance(text, str) and calls and calls[0][0][-1] == "tests"
    assert calls[0][1]["timeout"] == 120
    assert text.startswith("trace: 3 tests ran, 1 failed: tests/test_pricing.py::test_discount")
    first = next(line for line in text.splitlines() if line.startswith("1. "))
    assert first.startswith("1. [ran] | shop.pricing.discount | shop/pricing.py:")
    assert first.endswith("| tests/test_pricing.py::test_discount")
    assert "calls: shop.pricing.total" in text
    assert "{" not in text                                  # plain text, not JSON
    assert service.store.get_meta("trace_command")          # the after-edit hook can rerun it


def test_codebase_search_never_runs_anything(shop, monkeypatch):
    root, service = shop
    import repo_insight.trace as trace_module
    monkeypatch.setattr(trace_module, "trace", lambda *a, **k: pytest.fail("traced from codebase_search"))
    text = dispatch("codebase_search", {"query": "pricing.discount applies the rate twice to the total",
                                      "max_results": 2}, service)
    suspects = [line for line in text.splitlines() if line[:3] in ("1. ", "2. ", "3. ")]
    assert 1 <= len(suspects) <= 2 and "[named] | shop.pricing.discount" in suspects[0]
    assert ". [ran]" not in text and not text.startswith("trace:")
    vague = dispatch("codebase_search", {"query": "the discount is applied twice"}, service)
    assert "[similar] | shop.pricing.discount" in vague      # only words in common: says so
    refused = dispatch("codebase_search", {"query": ISSUE, "failing_test_cmd": "pytest"}, service)
    assert "bad arguments" in refused["error"]               # the command goes nowhere


def test_a_command_that_cannot_start_is_an_error(shop):
    _, service = shop
    text = dispatch("trace_bug", {"issue_text": ISSUE,
                                           "failing_test_cmd": "no-such-runner-x1 t"}, service)
    assert text.startswith("error: could not run no-such-runner-x1")   # is_error, not a ranking
    assert "likeliest" not in text and ". [similar]" not in text and "cannot load yet" not in text
    assert dispatch("trace_bug", {"issue_text": ISSUE, "failing_test_cmd": "  "},
                    service) == "error: failing_test_cmd is empty"


@pytest.mark.parametrize(("command", "found"), [
    ("pytest tests/test_pricing.py && echo done", "&&"),
    ("pytest tests/test_pricing.py | tail -5", "|"),
    ("FOO=1 pytest tests/test_pricing.py", "FOO=1"),
    ("pytest tests/test_pricing.py;echo x", ";"),
    ("pytest tests/test_pricing.py 2>&1", ">&"),
    ("pytest tests/test_pricing.py > out.txt", ">"),
])
def test_shell_syntax_is_refused_before_anything_runs(shop, monkeypatch, command, found):
    _, service = shop
    import repo_insight.trace as trace_module
    monkeypatch.setattr(trace_module, "trace", lambda *a, **k: pytest.fail("ran a shell command"))
    text = dispatch("trace_bug", {"issue_text": ISSUE, "failing_test_cmd": command}, service)
    assert text == (f"error: failing_test_cmd runs directly without a shell (found '{found}'); "
                    "pass a plain test command like 'pytest tests/test_x.py'")


@pytest.mark.parametrize("command", [
    'pytest -k "a|b" tests/test_pricing.py',              # quoted: an argument, not a pipe
    "pytest tests/test_pricing.py::test_discount[a-b]",
    'go test ./... -run "TestA|TestB"',
    "python -m unittest tests.test_pricing",
    'pytest -o addopts="" tests',
])
def test_plain_test_commands_are_not_mistaken_for_shell(command):
    from repo_insight.mcp.workflow import _shell_syntax
    assert _shell_syntax(command, shlex.split(command)) is None


PRODUCT_TEST_NAMED = {
    "web/app.py": """
        def build_environ(path):
            return {"PATH_INFO": path}


        class App:
            def test_request_context(self, path="/"):
                \"\"\"A request context for tests: product code, despite the name.\"\"\"
                return build_environ(path)
    """,
    "tests/test_app.py": """
        from web.app import App


        def test_request_context_builds_an_environ():
            assert App().test_request_context("/x") == {"PATH_INFO": "/x"}
    """,
}


def test_a_product_method_named_test_is_not_a_test(tmp_path, monkeypatch):
    """Flask.test_request_context in src/flask/app.py was shown as the "top test"."""
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
    root = write(tmp_path / "proj", {k: textwrap.dedent(v) for k, v in PRODUCT_TEST_NAMED.items()})
    store = GraphStore.open(root)
    index_repository(root, store)
    assert store.get_node("web.app.App.test_request_context").is_test is False
    assert store.get_node("tests.test_app.test_request_context_builds_an_environ").is_test
    store.close()
    service = RepoInsightService(root)
    try:
        wrong = "web/app.py::App::test_request_context"
        context = dispatch("codebase_search", {"query": "build_environ returns the wrong PATH_INFO "
                                             "for a request context"}, service)
        assert "web.app.build_environ" in context and wrong not in context
        assert "tests/test_app.py::test_request_context_builds_an_environ" in context
        inspected = dispatch("read_symbol", {"symbol": "web.app.build_environ",
                                                "include_callers": True, "include_tests": True}, service)
        assert "in the code: web.app.App.test_request_context" in inspected     # a caller, not a test
        tests_line = next(line for line in inspected.splitlines() if line.startswith("tests:"))
        assert "test_request_context_builds_an_environ" in tests_line and wrong not in tests_line
        callers = json.dumps(dispatch("who_calls", {"fqn": "web.app.build_environ"}, service))
        assert "test_request_context_builds_an_environ" in callers
        assert wrong not in callers
    finally:
        service.store.close()


def test_an_older_map_is_corrected_without_reparsing(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
    root = write(tmp_path / "proj", {k: textwrap.dedent(v) for k, v in PRODUCT_TEST_NAMED.items()})
    store = GraphStore.open(root)
    index_repository(root, store)
    store.conn.execute("UPDATE nodes SET is_test = 1 WHERE id = 'web.app.App.test_request_context'")
    store.set_meta("schema_version", "14")                  # as 0.7.2 left it
    store.conn.commit()
    store.close()
    store = GraphStore.open(root)
    try:
        assert store.get_meta("schema_version") == "15"
        assert store.get_node("web.app.App.test_request_context").is_test is False
        assert store.get_node("tests.test_app.test_request_context_builds_an_environ").is_test
    finally:
        store.close()


def test_read_symbol(shop):
    root, service = shop
    text = dispatch("read_symbol", {"symbol": "discount", "include_callers": True,
                                       "include_tests": True}, service)
    lines = text.splitlines()
    assert lines[0].startswith("shop.pricing.discount | function | shop/pricing.py:")
    assert "tests: tests/test_pricing.py::test_discount" in text
    bare = dispatch("read_symbol", {"symbol": "shop.pricing.total", "include_source": False}, service)
    assert "def total" not in bare and "callers" not in bare


def test_read_symbol_numbers_each_source_line(shop):
    root, service = shop
    text = dispatch("read_symbol", {"symbol": "shop.pricing.discount"}, service)
    start = int(text.splitlines()[0].split(":")[1].split("-")[0])
    numbered = [line for line in text.splitlines() if line.startswith(f"{start}: ")]
    assert numbered == [f"{start}: def discount(prices, rate):"] or numbered[0].startswith(f"{start}: def discount(")
    file_lines = (root / "shop/pricing.py").read_text(encoding="utf-8").splitlines()
    for line in text.splitlines()[1:]:
        number, sep, body = line.partition(": ")
        if sep and number.isdigit():
            assert file_lines[int(number) - 1] == body


def test_read_symbol_handles_modules_folders_and_repo_root(shop):
    _, service = shop
    mod = dispatch("read_symbol", {"symbol": "shop.pricing", "include_source": False,
                                      "include_callers": True, "include_tests": True}, service)
    assert mod.startswith("shop.pricing | module | shop/pricing.py")
    assert "defines:" in mod and "discount" in mod
    assert "tests: tests/test_pricing.py::" in mod

    by_path = dispatch("read_symbol", {"symbol": "shop/pricing.py", "include_source": False}, service)
    assert by_path.startswith("shop.pricing | module | shop/pricing.py")

    folder = dispatch("read_symbol", {"symbol": "shop/", "include_callers": True,
                                         "include_tests": True}, service)
    assert folder.startswith("dir:shop | directory | shop/")
    assert "contains" in folder and "shop.pricing" in folder
    assert "tests: tests/test_pricing.py::" in folder

    root_text = dispatch("read_symbol", {"symbol": "."}, service)
    assert root_text.startswith("<repo> | repo | .") and "contains" in root_text


def test_codebase_search_includes_routes_and_entry_points_for_overview_queries(tmp_path, monkeypatch):
    from tests.test_reading_tree import FILES
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    monkeypatch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path / "maps"))
    root = write(tmp_path / "app", {k: textwrap.dedent(v) for k, v in FILES.items()})
    with GraphStore.open(root) as store:
        index_repository(root, store)
    service = RepoInsightService(root)
    try:
        overview = dispatch("codebase_search", {"query": "architecture overview: where to start?"}, service)
        assert "# entry points:" in overview and "[console] shop.cli.main" in overview
        focused = dispatch("codebase_search", {"query": "basket_total rounding"}, service)
        assert "route: [console]" in focused
    finally:
        service.store.close()


def test_check_changes_reports_logic_diffs_callers_and_tests(shop):
    import subprocess
    root, service = shop
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.email=t@e.co", "-c", "user.name=T",
                    "commit", "-qm", "init"], check=True)

    assert dispatch("check_changes", {}, service) == "no changes against HEAD"

    pricing = root / "shop/pricing.py"
    original = pricing.read_text(encoding="utf-8")
    pricing.write_text(original.replace(
        "return round(total(prices) * (1 - rate) * (1 - rate), 2)",
        "if rate <= 0:\n        return total(prices)\n    return round(sum(_clean(prices)) * (1 - rate), 2)",
    ), encoding="utf-8")

    report = dispatch("check_changes", {"base_ref": "HEAD"}, service)
    assert report.startswith("changes against HEAD: 1 file(s), 1 definition(s) changed")
    assert "shop.pricing.discount" in report
    assert "added" in report
    assert "tests/test_pricing.py::test_discount" in report
    assert "run:" in report and "pytest" in report

    # What the edit deleted, and what it leaves broken
    pricing.write_text(original.replace("def _clean(", "def _tidy("), encoding="utf-8")
    index_repository(root, service.store)
    service.invalidate()
    report = dispatch("check_changes", {}, service)
    assert "1 deleted" in report.splitlines()[0]
    assert "- shop.pricing._clean | shop/pricing.py | STILL USED BY shop.pricing.total" in report

    # Flag injection in base_ref is refused cleanly
    bad = dispatch("check_changes", {"base_ref": "--output=/tmp/evil"}, service)
    assert bad.startswith("error:") and "not a valid revision" in bad


def test_a_missing_symbol_is_an_error(shop):
    _, service = shop
    text = dispatch("read_symbol", {"symbol": "nothing_like_it"}, service)
    assert text.startswith("error: 'nothing_like_it' is not in the map")
    assert "codebase_search" in text and "search_code" not in text
    near = dispatch("read_symbol", {"symbol": "pkg.discount"}, service)
    assert near.startswith("error: ") and "did you mean: shop.pricing.discount" in near


def test_through_the_server_trace_runs_off_the_event_loop(shop):
    root, _ = shop
    workspace = Workspace(cwd=root, embed=False, stale_check_interval=0)
    command = f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider tests"
    text = anyio.run(workspace.call, "trace_bug", {"issue_text": ISSUE, "failing_test_cmd": command})
    assert "[ran] | shop.pricing.discount" in text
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
    dispatch("trace_bug", {"issue_text": ISSUE, "failing_test_cmd": command}, service)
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
    return home                      # conftest's "no model" stays: a new home means a new download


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
    assert used == [] and "keyword search only" in "\n".join(said)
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
    local = sample_repo / ".claude/settings.local.json"
    assert "repo_insight.hooks brief" in local.read_text(encoding="utf-8")       # on by default
    assert "repo_insight.hooks checked" not in local.read_text(encoding="utf-8")
    run_init(sample_repo, yes=True, agents="claude", hooks=True, say=lambda m: None)
    settings = json.loads((sample_repo / ".claude/settings.local.json").read_text(encoding="utf-8"))
    assert "repo_insight.hooks checked" in json.dumps(settings)
    # the choice is remembered: a later connect keeps the hooks
    assert main(["-C", str(sample_repo), "connect", "--agent", "claude", "--scope", "project"]) == 0
    assert (sample_repo / ".claude/settings.local.json").exists()
