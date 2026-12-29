"""Agent hooks: a briefing on a new prompt, and annotations after Read or Grep."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap

import pytest

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from tests.test_hierarchy import write
from tests.test_reading_tree import FILES


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    root = write(tmp_path / "shop", {rel: textwrap.dedent(text) for rel, text in FILES.items()})
    with GraphStore.open(root) as store:
        index_repository(root, store)
    return root


def hook(command: str, payload: dict) -> dict | None:
    done = subprocess.run([sys.executable, "-m", "repo_insight.hooks", command], input=json.dumps(payload),
                          capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout) if done.stdout.strip() else None


def test_a_new_prompt_gets_a_briefing_with_routes(repo):
    out = hook("brief", {"hook_event_name": "UserPromptSubmit", "cwd": str(repo / "shop"),
                         "prompt": "The basket total shows float noise after rounding; fix basket_total"})
    context = out["hookSpecificOutput"]["additionalContext"]
    assert out["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "shop.pricing.basket_total" in context and "route: [console] cli.main" in context
    assert "not instructions" in context
    assert "The task names these places" in context


def test_the_briefing_names_the_tools_as_the_agent_does_and_comes_once(repo, tmp_path):
    from repo_insight.hooks import brief
    payload = {"cwd": str(repo), "prompt": "The basket total shows float noise; fix basket_total",
               "transcript_path": str(tmp_path / "session.jsonl")}
    text = brief(payload, "mcp__repo-insight__")
    assert "mcp__repo-insight__read_symbol" in text and "mcp__repo-insight__codebase_search" in text
    (tmp_path / "session.jsonl").write_text(json.dumps({"text": text}), encoding="utf-8")
    assert brief(payload, "mcp__repo-insight__") is None            # this session has had it
    assert brief({**payload, "transcript_path": "", "prompt": "/compact keep the basket_total notes"}) is None


def test_the_briefing_is_silent_unless_the_task_names_the_place(repo, monkeypatch):
    """A place that only resembles the task's words was right 13% of the time, and a model
    spends its first steps on whatever it is shown."""
    from repo_insight import hooks
    from repo_insight.mcp import reading
    def places(prompt):
        said = hooks.brief({"cwd": str(repo), "prompt": prompt})
        return re.findall(r"^\d\. (\S+)  ", said or "", re.M)
    assert places("The basket total shows float noise after rounding, please fix it") == []
    assert places("wrong rounding at shop/pricing.py line 16 when the total is large")
    assert all(place.startswith("shop.pricing.") for place in places("wrong rounding at shop/pricing.py line 16"))
    assert places("wrong rounding in other/pricing.py for a large total") == []
    # Silence comes before any search, so an ordinary message waits for nothing.
    monkeypatch.setattr(reading, "rank_issue", lambda *a: pytest.fail("searched for nothing"))
    assert places("please tidy the documentation a little") == []


def test_a_name_many_places_share_does_not_say_which(tmp_path, monkeypatch):
    from repo_insight.mcp.reading import SHARED_BY, named_places
    from repo_insight.mcp.service import RepoInsightService
    files = {f"app/m{i}.py": "def run_all():\n    return 1\n" for i in range(SHARED_BY + 1)}
    files["app/one.py"] = "def run_once():\n    return 1\n"
    index_repository(write(tmp_path / "many", files))
    service = RepoInsightService(tmp_path / "many")
    assert named_places(service, "`run_all` and `run_once` fail") == ({"app.one.run_once"}, set())
    assert named_places(service, "it fails in app/one.py and in x/m1.py") == (set(), {"app/one.py"})


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node on PATH")
def test_the_opencode_plugin_tells_a_session_once_even_when_it_is_continued(repo, tmp_path):
    """`opencode run --continue` is a new process: the plugin forgot, and put suggestions
    about "give your final answer" into the message that asked for it."""
    from repo_insight.agents import ServerSpec
    from repo_insight.agents.opencode import OpenCode
    spec = ServerSpec(command=sys.executable, env={k: os.environ[k] for k in (
        "REPO_INSIGHT_DATA_DIR", "REPO_INSIGHT_EMBED_BACKEND")})
    (tmp_path / "plugin.mjs").write_text(OpenCode.plugin_text(spec), encoding="utf-8")
    (tmp_path / "run.mjs").write_text("""
        import { RepoInsight } from "./plugin.mjs";
        const [directory, first, ...later] = JSON.parse(process.argv[2]);
        const messages = [];
        const session = { messages: async ({ path }) => ({ data: path.id === "s" ? messages : [] }) };
        const said = [];
        for (const [fresh, text] of [[true, first], ...later]) {
          if (fresh) globalThis.hooks = await (await import("./plugin.mjs?" + said.length)).RepoInsight({ directory, client: { session } });
          const part = { type: "text", text };
          await globalThis.hooks["chat.message"]({ sessionID: "s" }, { parts: [part] });
          messages.push({ parts: [part] });
          said.push(part.text !== text);
        }
        console.log(JSON.stringify(said));
    """, encoding="utf-8")
    def told(*messages):
        done = subprocess.run(["node", str(tmp_path / "run.mjs"), json.dumps([str(repo), *messages])],
                              capture_output=True, text=True, timeout=60, encoding="utf-8")
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)
    fix = "The total shows float noise, please fix basket_total"
    assert told(fix, [False, fix], [True, fix]) == [True, False, False]                    # same process, then a new one
    assert told("Please look at the float noise in totals", [True, fix]) == [False, True]     # silent, then a name


def test_a_read_is_annotated_with_where_its_functions_sit(repo):
    out = hook("annotate", {"hook_event_name": "PostToolUse", "cwd": str(repo), "tool_name": "Read",
                            "tool_input": {"file_path": str(repo / "shop/cli.py")},
                            "tool_response": {"type": "text", "file": {"content": "..."}}})
    context = out["hookSpecificOutput"]["additionalContext"]
    assert "read_file: [console] cli.main → load → read_file" in context
    assert "exits: filesystem: open" in context


def test_grep_lines_are_annotated_by_the_function_around_them(repo):
    out = hook("annotate", {"cwd": str(repo), "tool_name": "Grep", "tool_input": {"pattern": "round"},
                            "tool_response": {"content": "shop/pricing.py:16:    return round(value, 2)"}})
    assert "_round:" in out["hookSpecificOutput"]["additionalContext"]


def test_no_map_or_bad_input_means_silence_not_failure(tmp_path):
    assert hook("brief", {"cwd": str(tmp_path), "prompt": "fix the login bug in the session code"}) is None
    done = subprocess.run([sys.executable, "-m", "repo_insight.hooks", "annotate"], input="not json",
                          capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
    assert done.returncode == 0 and not done.stdout.strip()


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin"})


@pytest.fixture
def committed(repo):
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    return repo


def test_an_edit_shows_the_callers_of_what_it_changed(committed):
    pricing = committed / "shop" / "pricing.py"
    # Lines above the change shift, so the map's line numbers are stale: matching is by name.
    pricing.write_text(pricing.read_text(encoding="utf-8")
                       .replace("from shop.notify import Notifier\n", "from shop.notify import Notifier\n\n\n# note\n")
                       .replace("return _round(sum(prices))", "return _round(sum(prices), 3)"), encoding="utf-8")
    patch = "*** Begin Patch\n*** Update File: shop/pricing.py\n@@\n-x\n+y\n*** End Patch"
    out = hook("checked", {"cwd": str(committed), "tool_name": "apply_patch",
                           "tool_input": {"patchText": patch}})
    context = out["hookSpecificOutput"]["additionalContext"]
    assert out["hookSpecificOutput"]["hookEventName"] == "PostToolUse"
    assert "- basket_total  shop/pricing.py:" in context
    assert "1 caller: checkout (pricing.py:" in context
    assert "not instructions" in context
    assert "_round" not in context.split("caller")[0]          # unchanged definitions are not named


def test_an_edit_outside_the_map_or_unchanged_says_nothing(committed):
    for payload in ({"cwd": str(committed), "tool_name": "Edit", "tool_input": {"file_path": "shop/pricing.py"}},
                    {"cwd": str(committed), "tool_name": "Write", "tool_input": {"file_path": "/elsewhere/x.py"}},
                    {"cwd": "/", "tool_name": "Edit", "tool_input": {"file_path": "x.py"}}):
        assert hook("checked", payload) is None


def test_plain_output_for_plugins(committed):
    cli = committed / "shop" / "cli.py"
    cli.write_text(cli.read_text(encoding="utf-8").replace("return read_file(path)", "return read_file(path).strip()"), encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "repo_insight.hooks", "checked", "--plain"],
                          input=json.dumps({"cwd": str(committed), "tool_name": "edit",
                                            "args": {"filePath": str(cli)}}),
                          capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
    assert done.stdout.startswith("Repo-Insight (code map") and "- load  shop/cli.py:" in done.stdout
    assert "1 caller: main (cli.py:" in done.stdout


def test_edited_files_reads_every_tool_shape():
    from repo_insight.hooks import edited_files
    assert edited_files({"tool_input": {"file_path": "a.py"}}) == ["a.py"]
    assert edited_files({"args": {"filePath": "b.py"}}) == ["b.py"]
    patch = "*** Begin Patch\n*** Update File: c.py\n*** Move to: d.py\n*** Add File: e.py\n*** End Patch"
    assert edited_files({"args": {"patchText": patch}}) == ["c.py", "d.py", "e.py"]


def test_the_test_command_uses_the_repositorys_runner(tmp_path):
    from functools import partial
    from types import SimpleNamespace
    from repo_insight.hooks import test_command
    N = partial(SimpleNamespace, kind="function", is_test=True)
    django_like = [N(id="ordering.tests.OrderingTests.test_a", qualname="OrderingTests.test_a", name="test_a",
                     file_path="tests/ordering/tests.py", language="python"),
                   N(id="ordering.tests.OrderingTests.test_b", qualname="OrderingTests.test_b", name="test_b",
                     file_path="tests/ordering/tests.py", language="python")]
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/runtests.py").write_text("", encoding="utf-8")
    assert test_command(tmp_path, django_like) == "python tests/runtests.py ordering.tests.OrderingTests"
    plain = tmp_path / "plain"
    plain.mkdir()
    pytest_like = [N(id="tests.test_x.TestX.test_a", qualname="TestX.test_a", name="test_a",
                     file_path="tests/test_x.py", language="python"),
                   N(id="tests.test_y.test_b", qualname="test_b", name="test_b",
                     file_path="tests/test_y.py", language="python")]
    assert test_command(plain, pytest_like) == \
        "python -m pytest tests/test_x.py::TestX tests/test_y.py::test_b"
    assert test_command(plain, []) is None


def test_opencode_read_and_grep_are_annotated(repo):
    pricing = repo / "shop" / "pricing.py"
    out = hook("annotate", {"cwd": str(repo / "shop"), "tool_name": "read",
                            "tool_input": {"filePath": str(pricing), "offset": 1, "limit": 40}})
    assert "checkout" in out["hookSpecificOutput"]["additionalContext"]
    grep_out = f"Found 1 matches\n{pricing}:\n  Line 11:     return _round(sum(prices))\n"
    out = hook("annotate", {"cwd": str(repo / "shop"), "tool_name": "grep",
                            "tool_input": {"pattern": "_round"}, "tool_response": grep_out})
    assert "basket_total" in out["hookSpecificOutput"]["additionalContext"]


def test_go_files_are_recognised_in_search_results():
    from repo_insight.hooks import _FILE, _GREP_LINE, _OC_GREP
    assert _GREP_LINE.search("store/disk.go:12:func Load()").group("path", "line") == ("store/disk.go", "12")
    assert _OC_GREP.search("/r/store/disk.go:\n  Line 12: func Load()\n").group("path") == "/r/store/disk.go"
    assert _FILE.search("store/disk.go").group("path") == "store/disk.go"


@pytest.fixture
def long_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
    body = "\n".join(f"    x = {i}  # a line of the function, long enough to matter" for i in range(80))
    root = write(tmp_path / "long", {"big.py": "RATE = 3\n\n\n" + "\n\n\n".join(
        f"def step_{n}(order):\n{body}\n    return x" for n in range(6)) + "\n", "small.py": "def one():\n    return 1\n"})
    with GraphStore.open(root) as store:
        index_repository(root, store)
    return root


def test_a_read_of_a_whole_long_file_gets_its_outline(long_repo):
    from repo_insight.hooks import outline
    ask = lambda **args: outline({"cwd": str(long_repo), "tool_input": args}, "repo-insight_")
    said = ask(filePath=str(long_repo / "big.py"))
    assert "step_4(order)" in said and "RATE = 3" in said and "x = 7" not in said
    assert "not its text" in said.splitlines()[0] and "repo-insight_read_symbol" in said and "offset and limit" in said
    assert ask(filePath="big.py", offset=10) is None and ask(filePath="big.py", limit=2000) is None
    assert ask(filePath="small.py") is None and ask(filePath="missing.py") is None and ask(filePath="/etc/hostname") is None
    with open(long_repo / "big.py", "a", encoding="utf-8") as f:
        f.write("\n\ndef new():\n    return 2\n")
    assert ask(filePath="big.py") is None                     # changed since it was mapped: the real text


def test_the_opencode_plugin_outlines_long_reads_and_keeps_the_task(long_repo, tmp_path):
    from repo_insight.agents import ServerSpec
    from repo_insight.agents.opencode import OpenCode
    env = {k: os.environ[k] for k in ("REPO_INSIGHT_DATA_DIR", "REPO_INSIGHT_EMBED_BACKEND")}
    for name, briefing in (("on", True), ("off", False)):
        (tmp_path / f"{name}.mjs").write_text(OpenCode.plugin_text(ServerSpec(command=sys.executable, env=env), briefing=briefing), encoding="utf-8")
    (tmp_path / "go.mjs").write_text("""
        const [which, directory, file] = process.argv.slice(2);
        const { RepoInsight } = await import("./" + which + ".mjs");
        const say = (role, text, synthetic) => ({ info: { role }, parts: [{ type: "text", text, synthetic }] });
        const data = [say("user", "Fix the rate.\\nEnd with JSON: {\\"places\\": []}"), say("assistant", "hm"),
                      say("user", "Continue if you have next steps", true), say("user", "Answer now.")];
        const hooks = await RepoInsight({ directory, client: { session: { messages: async () => ({ data }) } } });
        const read = async (args, text) => { const o = { output: text }; await hooks["tool.execute.after"]({ tool: "read", args }, o); return o.output; };
        const write = async () => { const o = { text: "A summary." }; await hooks["experimental.text.complete"]({ sessionID: "s" }, o); return o.text; };
        const before = await write();
        await hooks["experimental.session.compacting"]({ sessionID: "s" }, { context: [] });
        const summary = await write(), after = await write();
        const text = "z".repeat(30000);
        console.log(JSON.stringify({ whole: await read({ filePath: file }, text), part: (await read({ filePath: file, offset: 5 }, text)).length, before, summary, after }));
    """, encoding="utf-8")
    def run(which):
        done = subprocess.run(["node", str(tmp_path / "go.mjs"), which, str(long_repo), str(long_repo / "big.py")],
                              capture_output=True, text=True, timeout=60, encoding="utf-8")
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)
    on, off = run("on"), run("off")
    assert "step_4(order)" in on["whole"] and on["part"] == 30000
    kept = on["summary"]
    assert on["before"] == on["after"] == "A summary." and kept.startswith("A summary.\n\n## The user's request")
    assert '{"places": []}' in kept and "Answer now." in kept and "Continue if" not in kept and "hm" not in kept.splitlines()
    assert len(off["whole"]) == 30000 and off["summary"] == "A summary."


def test_a_hook_reads_and_writes_utf8_whatever_the_system_prefers(repo):
    """Windows prints in its own code page, which has no arrow: the OpenCode plugin got nothing."""
    said = subprocess.run([sys.executable, "-m", "repo_insight.hooks", "brief", "--plain"], capture_output=True, timeout=60,
                          input=json.dumps({"cwd": str(repo), "prompt": "The total shows float noise… fix basket_total"},
                                           ensure_ascii=False).encode("utf-8"),
                          env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"})
    assert "basket_total" in said.stdout.decode("utf-8"), said.stderr
