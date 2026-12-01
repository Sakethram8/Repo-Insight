# tests/test_agent_benchmark.py
"""The agent-benchmark harness, proved without a model, a network or a cent."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from benchmarks.agent import report
from benchmarks.agent.__main__ import Budget, main
from benchmarks.agent.ladder import arms
from benchmarks.agent.runner import ClaudeCode, RunRecord, parse_answer, read_transcript
from benchmarks.agent.score import paired_difference, per_task, score_run
from benchmarks.agent.tasks import (changed_lines, functions_in, gold_files, issue_names_a_file,
                                    select, to_task)

PATCH = textwrap.dedent("""\
    diff --git a/shop/pricing.py b/shop/pricing.py
    index 111..222 100644
    --- a/shop/pricing.py
    +++ b/shop/pricing.py
    @@ -9,3 +9,3 @@ class Basket:
         def total(self):
    -        return sum(self.prices)
    +        return round(sum(self.prices), 2)
    diff --git a/shop/new_module.py b/shop/new_module.py
    new file mode 100644
    index 000..333
    --- /dev/null
    +++ b/shop/new_module.py
    @@ -0,0 +1,2 @@
    +def helper():
    +    return 1
    diff --git a/tests/test_pricing.py b/tests/test_pricing.py
    index 444..555 100644
    --- a/tests/test_pricing.py
    +++ b/tests/test_pricing.py
    @@ -1,2 +1,3 @@
     def test_total():
    +    assert True
    """)


# -- ground truth ----------------------------------------------------------------

def test_gold_files_leave_out_files_the_fix_created():
    assert gold_files(PATCH) == ["shop/pricing.py", "tests/test_pricing.py"]


def test_a_task_keeps_source_files_only_and_notes_when_the_issue_gives_the_answer_away():
    row = {"instance_id": "shop-1", "repo": "x/shop", "base_commit": "abc", "patch": PATCH,
           "problem_statement": "Totals have float noise, see pricing.py"}
    task = to_task(row)
    assert task.gold_files == ["shop/pricing.py"]
    assert task.names_a_gold_file
    assert not issue_names_a_file("Totals have float noise", task.gold_files)


def test_a_fix_that_only_adds_files_or_tests_is_not_a_localisation_task():
    only_tests = PATCH[PATCH.index("diff --git a/tests/"):]
    assert to_task({"instance_id": "t", "repo": "x/y", "base_commit": "c", "patch": only_tests,
                    "problem_statement": "p"}) is None


def test_changed_lines_map_to_the_innermost_function():
    source = textwrap.dedent("""\
        import math


        def untouched():
            return 1


        class Basket:
            def total(self):
                return sum(self.prices)

            def other(self):
                return 2
        """)
    spans = changed_lines(PATCH)["shop/pricing.py"]
    assert spans == [(9, 11)]
    assert functions_in(source, spans) == ["Basket.total"]
    assert functions_in("def broken(:", spans) == []


def test_selection_is_seeded_spread_over_projects_and_stable():
    rows = [{"instance_id": f"{repo}-{i}", "repo": repo, "base_commit": "c", "patch": PATCH,
             "problem_statement": "p"} for repo, count in (("big/one", 30), ("small/two", 6)) for i in range(count)]
    first, again = select(rows, 12, seed=3), select(rows, 12, seed=3)
    assert [t.instance_id for t in first] == [t.instance_id for t in again]
    assert {t.repo for t in first} == {"big/one", "small/two"}
    assert [t.instance_id for t in select(rows, 12, seed=4)] != [t.instance_id for t in first]
    assert len(select(rows, 500)) == 36


# -- the arms ---------------------------------------------------------------------

def test_every_rung_has_a_control_that_differs_only_in_the_map():
    ladder = arms([0, 2, 4, 6], max_budget_usd=1.5)
    assert [a.name for a in ladder] == ["r0-plain", "r0-map", "r2-plain", "r2-map",
                                        "r4-plain", "r4-map", "r6-plain", "r6-map"]
    for plain, mapped in zip(ladder[::2], ladder[1::2]):
        a, b = plain.to_dict(), mapped.to_dict()
        assert (a.pop("with_map"), b.pop("with_map")) == (False, True)
        a.pop("name"), b.pop("name")
        assert a == b
    by_name = {a.name: a for a in ladder}
    assert by_name["r2-map"].max_turns < by_name["r0-map"].max_turns
    assert by_name["r4-map"].effort == "low"
    assert by_name["r6-map"].effort == ""            # Haiku 4.5 rejects the effort setting


def test_the_two_arms_get_the_same_command_and_only_the_map_config_differs(tmp_path):
    agent = ClaudeCode()
    plain, mapped = arms([1])
    config = tmp_path / "c.json"
    assert agent.command(plain, config) == agent.command(mapped, config)
    command = agent.command(mapped, config)
    assert command[command.index("--max-turns") + 1] == str(mapped.max_turns)
    assert command[command.index("--tools") + 1] == "Read,Grep,Glob"      # no shell, edits or web
    assert "--strict-mcp-config" in command and "--restricted" in command
    assert not any("issue" in part for part in command)                  # the prompt goes in on stdin

    assert agent.mcp_config(tmp_path, with_map=False) == {"mcpServers": {}}
    server = agent.mcp_config(tmp_path, with_map=True)["mcpServers"]["repo-insight"]
    assert server["args"][-2:] == ["--repo", str(tmp_path)]
    assert server["env"]["REPO_INSIGHT_EMBED_BACKEND"] == "none"


def test_a_run_does_not_inherit_the_session_it_was_started_from():
    from benchmarks.agent.runner import agent_environment

    inherited = {"PATH": "/usr/bin", "HOME": "/home/x", "CLAUDECODE": "1", "CLAUDE_EFFORT": "xhigh",
                 "CLAUDE_CODE_SESSION_ID": "abc", "CLAUDE_CODE_MESSAGING_TOKEN": "secret",
                 "CLAUDE_CODE_OAUTH_TOKEN": "sign-in", "ANTHROPIC_API_KEY": "key"}
    assert agent_environment(inherited) == {"PATH": "/usr/bin", "HOME": "/home/x",
                                            "CLAUDE_CODE_OAUTH_TOKEN": "sign-in", "ANTHROPIC_API_KEY": "key"}


# -- answers and transcripts -------------------------------------------------------

def test_answers_are_read_from_the_last_json_block(tmp_path):
    text = ('First guess:\n```json\n{"files": ["a.py"]}\n```\nOn reflection:\n```json\n'
            '{"files": ["./shop/pricing.py", "%s/shop/b.py", "shop/pricing.py"], '
            '"functions": ["./shop/pricing.py::Basket.total"]}\n```' % tmp_path.as_posix())
    files, functions, answered = parse_answer(text, tmp_path)
    assert files == ["shop/pricing.py", "shop/b.py"]
    assert functions == ["shop/pricing.py::Basket.total"]
    assert answered


@pytest.mark.parametrize("text", ["", "I could not find it.", "```json\n{not json}\n```",
                                  '```json\n{"files": "a.py"}\n```', '```json\n[1, 2]\n```'])
def test_a_reply_without_a_usable_answer_is_recorded_as_no_answer(text):
    assert parse_answer(text) == ([], [], False)


def test_more_files_than_asked_for_are_cut_not_rewarded():
    text = "```json\n" + json.dumps({"files": [f"f{i}.py" for i in range(9)]}) + "\n```"
    assert len(parse_answer(text)[0]) == 5


def _transcript(tmp_path: Path, events: list[dict]) -> Path:
    path = tmp_path / "run.jsonl"
    path.write_text("not json\n" + "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return path


def _record() -> RunRecord:
    return RunRecord(task="shop-1", arm="r0-map", rung=0, with_map=True, repeat=0)


def _call(name: str, arguments: dict, result: str) -> list[dict]:
    return [{"type": "assistant", "message": {"content": [{"type": "tool_use", "name": name, "input": arguments}]}},
            {"type": "user", "message": {"content": [{"type": "tool_result", "content": result}]}}]


def test_a_transcript_becomes_numbers(tmp_path):
    answer = '```json\n{"files": ["shop/pricing.py"], "functions": []}\n```'
    events = [
        {"type": "system", "subtype": "init", "model": "claude-opus-5",
         "tools": ["Read", "Grep", "mcp__repo-insight__search_code"]},
        *_call("mcp__repo-insight__search_code", {"query": "total"}, "nothing relevant"),
        *_call("Grep", {"pattern": "round"}, "shop/pricing.py:10: return sum"),
        *_call("Read", {"file_path": str(tmp_path / "shop/pricing.py")}, "class Basket: ..."),
        {"type": "assistant", "message": {"content": [{"type": "text", "text": answer}]}},
        {"type": "result", "subtype": "success", "is_error": False, "num_turns": 4, "total_cost_usd": 0.42,
         "result": answer, "permission_denials": [],
         "usage": {"input_tokens": 100, "cache_creation_input_tokens": 2000,
                   "cache_read_input_tokens": 30000, "output_tokens": 800}},
    ]
    record = read_transcript(_transcript(tmp_path, events), _record(), ["shop/pricing.py"], tmp_path)
    assert (record.status, record.answered, record.answer_files) == ("ok", True, ["shop/pricing.py"])
    assert (record.turns, record.cost_usd, record.input_tokens, record.output_tokens) == (4, 0.42, 32100, 800)
    assert record.tool_calls == {"mcp__repo-insight__search_code": 1, "Grep": 1, "Read": 1}
    assert (record.map_calls, record.map_offered) == (1, True)
    assert record.files_opened == ["shop/pricing.py"]
    assert (record.first_gold_seen, record.first_gold_opened) == (2, 3)


@pytest.mark.parametrize("final, status", [
    ({"subtype": "error_max_turns", "num_turns": 14, "is_error": True}, "max_turns"),
    ({"subtype": "error_max_budget_usd", "num_turns": 9, "is_error": True}, "max_budget"),
    ({"subtype": "success", "is_error": True, "num_turns": 0, "result": "API Error: rate limit reached"}, "infra_error"),
    ({"subtype": "error_during_execution", "is_error": True, "num_turns": 3, "errors": ["tool crashed"]}, "agent_error"),
    (None, "infra_error"),
])
def test_how_a_run_ended_is_told_apart(tmp_path, final, status):
    events = [{"type": "result", **final}] if final else []
    assert read_transcript(_transcript(tmp_path, events), _record(), ["a.py"]).status == status


def test_an_answer_given_before_the_turn_cap_still_counts(tmp_path):
    events = [{"type": "assistant", "message": {"content": [
                  {"type": "text", "text": '```json\n{"files": ["a.py"]}\n```'}]}},
              {"type": "result", "subtype": "error_max_turns", "num_turns": 14, "is_error": True}]
    record = read_transcript(_transcript(tmp_path, events), _record(), ["a.py"])
    assert (record.status, record.answer_files) == ("max_turns", ["a.py"])


# -- scoring ------------------------------------------------------------------------

def test_a_run_is_scored_against_the_gold_files():
    run = {"answer_files": ["b.py", "a.py", "c.py", "d.py"], "answered": True, "turns": 7,
           "tool_calls": {"Read": 3, "Grep": 2}, "answer_functions": ["a.py::pkg.Basket.total()", "z.py::f"]}
    scores = score_run(run, ["a.py", "e.py"], ["a.py::Basket.total", "e.py::g"])
    assert scores["recall"] == 0.5 and scores["precision"] == 0.25
    assert scores["hit1"] == 0.0 and scores["all_found"] == 0.0
    assert scores["tool_calls"] == 5 and scores["function_recall"] == 0.5
    assert score_run({"answer_files": []}, ["a.py"])["recall"] == 0.0


def _run(task: str, arm: str, files: list[str], turns: int, status: str = "ok", repeat: int = 0) -> dict:
    return {"task": task, "arm": arm, "repeat": repeat, "status": status, "answered": bool(files),
            "answer_files": files, "turns": turns, "with_map": arm.endswith("map")}


def test_arms_are_compared_task_by_task_and_failed_runs_are_left_out():
    gold = {f"t{i}": {"gold_files": ["a.py"]} for i in range(12)}
    runs = []
    for i in range(12):
        runs.append(_run(f"t{i}", "r0-map", ["a.py"], turns=5 + i % 3))
        runs.append(_run(f"t{i}", "r0-plain", ["a.py"] if i % 2 else ["x.py"], turns=11 + i % 3))
    runs.append(_run("t0", "r0-plain", [], turns=0, status="infra_error", repeat=1))
    table = per_task(runs, gold)
    assert len(table["r0-plain"]) == 12 and table["r0-plain"]["t0"]["recall"] == 0.0

    recall = paired_difference(table["r0-map"], table["r0-plain"], "recall")
    assert recall["difference"] == pytest.approx(0.5) and recall["clear"] and recall["low"] > 0
    turns = paired_difference(table["r0-map"], table["r0-plain"], "turns")
    assert turns["difference"] == pytest.approx(-6) and turns["high"] < 0
    same = paired_difference(table["r0-map"], table["r0-map"], "recall")
    assert same["difference"] == 0 and not same["clear"]
    assert paired_difference(table["r0-map"], {}, "recall") is None


def test_the_spending_ceiling_holds_even_if_every_run_hits_its_cap():
    budget = Budget(ceiling=5.0, spent=1.0)
    assert budget.reserve(2.0) and budget.reserve(2.0)
    assert not budget.reserve(2.0)                 # 1 spent + 4 in flight + 2 would pass 5
    budget.settle(2.0, 0.3)                        # 1.3 spent, 2 still in flight
    assert not budget.reserve(2.0)
    assert budget.reserve(1.5)
    assert budget.spent == pytest.approx(1.3)


# -- end to end, with the stand-in agent ------------------------------------------------

def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@example.com",
                           "-c", "commit.gpgsign=false", *args],
                          check=True, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip()


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """A small project with a bug and its fix, as one SWE-bench-shaped task."""
    if not shutil.which("git"):
        pytest.skip("git not available")
    monkeypatch.setenv("REPO_INSIGHT_BENCH_DIR", str(tmp_path / "bench"))
    project = tmp_path / "shop"
    (project / "shop").mkdir(parents=True)
    (project / "tests").mkdir()
    (project / "shop" / "__init__.py").write_text("", encoding="utf-8")
    (project / "shop" / "pricing.py").write_text(textwrap.dedent('''\
        """Prices and baskets."""


        class Basket:
            """The items a customer is about to buy."""

            def __init__(self):
                self.prices = []

            def basket_total(self):
                """Add up the basket."""
                return sum(self.prices)
        '''), encoding="utf-8")
    (project / "shop" / "shipping.py").write_text(textwrap.dedent('''\
        """Delivery costs."""


        def delivery_fee(weight):
            """What it costs to send a parcel."""
            return 4 if weight < 2 else 9
        '''), encoding="utf-8")
    (project / "tests" / "test_pricing.py").write_text("def test_basket_total():\n    assert True\n", encoding="utf-8")
    _git(project, "init", "-q")
    _git(project, "add", ".")
    _git(project, "commit", "-q", "-m", "shop")
    base = _git(project, "rev-parse", "HEAD")
    fixed = (project / "shop" / "pricing.py").read_text(encoding="utf-8").replace("sum(self.prices)", "round(sum(self.prices), 2)")
    (project / "shop" / "pricing.py").write_text(fixed, encoding="utf-8")
    _git(project, "commit", "-q", "-am", "fix")
    row = {"instance_id": "shop-1", "repo": str(project), "base_commit": base,
           "patch": _git(project, "diff", "HEAD~1", "HEAD"),
           "problem_statement": "`basket_total` shows float noise\n\nBasket totals come out as 0.30000000000000004."}
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "patches.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert main(["prepare", "--run-dir", str(run_dir), "--tasks-file", str(tasks_file), "--force"]) == 0
    return run_dir


def test_the_whole_pipeline_runs_with_a_stand_in_agent(bench, tmp_path, capsys):
    assert main(["run", "--run-dir", str(bench), "--agent", "standin"]) == 0

    runs = {r["arm"]: r for r in report._jsonl(bench / "results.jsonl")}
    assert set(runs) == {"r0-plain", "r0-map"}
    assert all(r["status"] == "ok" and r["answered"] for r in runs.values())
    assert runs["r0-map"]["map_offered"] and runs["r0-map"]["map_calls"] >= 1     # a real server answered
    assert not runs["r0-plain"]["map_offered"] and runs["r0-plain"]["map_calls"] == 0
    assert runs["r0-map"]["answer_files"][0] == "shop/pricing.py"
    assert runs["r0-plain"]["answer_files"][0] == "shop/pricing.py"

    gold = report._jsonl(bench / "gold.jsonl")[0]
    assert gold["gold_functions"] == ["shop/pricing.py::Basket.basket_total"]
    assert gold["map"]["nodes"] > 0 and gold["map"]["embedded"] is False

    summary = json.loads((bench / "summary.json").read_text(encoding="utf-8"))
    assert all(check["passed"] for check in summary["shakedown"]), summary["shakedown"]
    assert "Stand-in agent" in (bench / "report.md").read_text(encoding="utf-8")
    assert not list((tmp_path / "bench" / "worktrees").rglob("pricing.py"))          # checkouts were removed

    capsys.readouterr()
    assert main(["run", "--run-dir", str(bench), "--agent", "standin"]) == 0          # nothing left to do
    assert "0 runs to do" in capsys.readouterr().out
    assert len(report._jsonl(bench / "results.jsonl")) == 2


def test_a_real_agent_never_runs_without_a_spending_ceiling(bench, capsys):
    assert main(["run", "--run-dir", str(bench)]) == 2
    assert "--max-total-usd" in capsys.readouterr().err
    assert not (bench / "results.jsonl").exists()


def _program(path: Path, code: str) -> Path:
    """A Python program the harness can start by its path: a script with a #! line, or on
    Windows (which ignores #!) a .cmd file that runs it."""
    code = textwrap.dedent(code)
    if sys.platform != "win32":
        path.write_text(f"#!{sys.executable}\n" + code, encoding="utf-8")
        path.chmod(0o755)
        return path
    script = path.with_suffix(".py")
    script.write_text(code, encoding="utf-8")
    launcher = path.with_suffix(".cmd")
    launcher.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    return launcher


def test_runs_stop_at_the_spending_ceiling(bench, tmp_path, capsys):
    fake = _program(tmp_path / "fake-claude", '''\
        import json, sys
        if "--version" in sys.argv:
            print("fake 1"); sys.exit(0)
        sys.stdin.read()
        text = '```json\\n{"files": ["shop/pricing.py"]}\\n```'
        print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "num_turns": 2,
                          "total_cost_usd": 0.6, "result": text,
                          "usage": {"input_tokens": 10, "output_tokens": 5}}))
        ''')
    manifest = json.loads((bench / "manifest.json").read_text(encoding="utf-8"))
    assert {arm["max_budget_usd"] for arm in manifest["arms"]} == {2.0}

    # 2.5 allows one run (its 2.0 worst case fits); after it costs 0.6, a second would not fit.
    assert main(["run", "--run-dir", str(bench), "--agent-binary", str(fake), "--max-total-usd", "2.5"]) == 0
    assert len(report._jsonl(bench / "results.jsonl")) == 1
    assert "stopped at the spending ceiling" in capsys.readouterr().out

    # A later invocation counts what was already spent, and finishes once the ceiling allows it.
    assert main(["run", "--run-dir", str(bench), "--agent-binary", str(fake), "--max-total-usd", "3"]) == 0
    assert len(report._jsonl(bench / "results.jsonl")) == 2


def test_a_dry_run_shows_the_command_and_starts_nothing(bench, capsys):
    assert main(["run", "--run-dir", str(bench), "--max-total-usd", "1", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "2 runs to do" in out and "--max-turns 40" in out and "--restricted" in out
    assert not (bench / "results.jsonl").exists()


# -- open-weights models on our own server ------------------------------------------

def test_an_open_model_runs_every_arm_with_no_effort_setting():
    chosen = arms([0, 2], model="qwen3-coder:30b")
    assert {arm.model for arm in chosen} == {"qwen3-coder:30b"}
    assert {arm.effort for arm in chosen} == {""}
    assert [arm.max_turns for arm in chosen] == [40, 40, 14, 14]     # the rungs still cut turns


def test_a_self_hosted_model_gets_no_anthropic_sign_in(tmp_path):
    arm = arms([0], model="qwen3-coder:30b")[1]
    inherited = {"PATH": "/usr/bin", "CLAUDE_CODE_OAUTH_TOKEN": "sign-in", "ANTHROPIC_API_KEY": "key",
                 "CLAUDE_CODE_USE_BEDROCK": "1"}
    env = ClaudeCode(base_url="http://gpu:8000").environment(arm, inherited)
    assert env["ANTHROPIC_BASE_URL"] == "http://gpu:8000"
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in env and "ANTHROPIC_API_KEY" not in env
    assert "CLAUDE_CODE_USE_BEDROCK" not in env
    assert env["ANTHROPIC_SMALL_FAST_MODEL"] == "qwen3-coder:30b"    # background jobs stay local too
    assert ClaudeCode().environment(arm, inherited)["ANTHROPIC_API_KEY"] == "key"


def test_a_self_hosted_model_needs_no_spending_ceiling(bench, capsys):
    assert main(["run", "--run-dir", str(bench), "--base-url", "http://gpu:8000", "--dry-run"]) == 0
    assert "ceiling" not in capsys.readouterr().out


def test_tasks_can_be_chosen_by_how_hard_they_are_to_fix(tmp_path, monkeypatch):
    rows = [{"instance_id": f"o__p-{n}", "repo": "o/p", "base_commit": "abc", "difficulty": level,
             "problem_statement": "it breaks",
             "patch": f"diff --git a/p/m{n}.py b/p/m{n}.py\n--- a/p/m{n}.py\n+++ b/p/m{n}.py\n"
                      "@@ -1 +1 @@\n-a\n+b\n"}
            for n, level in enumerate(["<15 min fix", "1-4 hours", "1-4 hours", "15 min - 1 hour"])]
    monkeypatch.setattr("benchmarks.agent.__main__.fetch_verified", lambda _: rows)
    run_dir = tmp_path / "run"
    assert main(["prepare", "--run-dir", str(run_dir), "--tasks", "10", "--difficulty", "1-4 hours",
                 "--model", "qwen3-coder:30b", "--no-clone"]) == 0
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert [task["instance_id"] for task in manifest["tasks"]] == ["o__p-1", "o__p-2"]
    assert manifest["difficulty"] == ["1-4 hours"]
    assert {arm["model"] for arm in manifest["arms"]} == {"qwen3-coder:30b"}


def test_a_self_hosted_run_records_no_spend(bench, tmp_path):
    fake = _program(tmp_path / "fake-claude", '''\
        import json, sys
        if "--version" in sys.argv:
            print("fake 1"); sys.exit(0)
        sys.stdin.read()
        print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "num_turns": 2,
                          "total_cost_usd": 0.6, "result": '```json\\n{"files": ["shop/pricing.py"]}\\n```',
                          "usage": {"input_tokens": 10, "output_tokens": 5}}))
        ''')
    assert main(["run", "--run-dir", str(bench), "--agent-binary", str(fake), "--base-url", "http://gpu:8000"]) == 0
    runs = report._jsonl(bench / "results.jsonl")
    assert len(runs) == 2 and all(r["self_hosted"] and r["cost_usd"] == 0 for r in runs)
    summary = json.loads((bench / "summary.json").read_text(encoding="utf-8"))
    assert dict((c["check"], c["passed"]) for c in summary["shakedown"])["cost and tokens were recorded"]


# -- end to end: the agent writes the fix ---------------------------------------------

def test_an_end_to_end_run_keeps_each_patch_and_scores_it_with_the_evaluator(bench, tmp_path, capsys):
    tasks_file = tmp_path / "tasks.jsonl"
    assert main(["prepare", "--run-dir", str(bench), "--tasks-file", str(tasks_file),
                 "--stage", "end-to-end", "--repeats", "2", "--force"]) == 0
    assert main(["run", "--run-dir", str(bench), "--agent", "standin", "--keep-worktrees"]) == 0

    runs = report._jsonl(bench / "results.jsonl")
    assert len(runs) == 4
    for run in runs:
        patch = Path(run["patch_file"]).read_text(encoding="utf-8")
        assert patch.count("looked at by the stand-in agent") == 1     # each run started from a clean checkout
        assert run["answered"] and run["answer_files"] == ["shop/pricing.py"]
    tree = next((tmp_path / "bench" / "worktrees").rglob("w1"))
    assert subprocess.run(["git", "-C", str(tree), "status", "--porcelain", "--", ".", ":(exclude).repo-insight"],
                          capture_output=True, text=True, encoding="utf-8", errors="replace").stdout == ""    # reset after the last run
    from repo_insight.store import store_path
    assert store_path(tree).exists()                                      # the map survives the reset

    # A fake evaluator: SWE-bench's writes <model>.<run_id>.json with the resolved ids.
    fake = _program(tmp_path / "fake-eval", '''\
        import json, sys
        args = sys.argv[1:]
        value = lambda name: args[args.index(name) + 1]
        rows = [json.loads(l) for l in open(value("--predictions_path"))]
        model = rows[0]["model_name_or_path"]
        resolved = [r["instance_id"] for r in rows if model.startswith("r0-map")]
        json.dump({"resolved_ids": resolved, "error_ids": []}, open(f"{model}.{value('--run_id')}.json", "w"))
        ''')
    assert main(["evaluate", "--run-dir", str(bench), "--evaluator", str(fake)]) == 0
    summary = json.loads((bench / "summary.json").read_text(encoding="utf-8"))
    assert summary["arms"]["r0-map"]["resolved"] == 1.0 and summary["arms"]["r0-plain"]["resolved"] == 0.0
    assert "issues fixed" in (bench / "report.md").read_text(encoding="utf-8")

    capsys.readouterr()
    assert main(["evaluate", "--run-dir", str(bench), "--evaluator", str(fake)]) == 0
    assert "nothing left to evaluate" in capsys.readouterr().out


def test_runs_stop_starting_at_the_time_limit(bench, capsys):
    assert main(["run", "--run-dir", str(bench), "--agent", "standin", "--stop-after-minutes", "0"]) == 0
    assert "stopped at the time limit" in capsys.readouterr().out
    assert not report._jsonl(bench / "results.jsonl")


def test_the_adapter_moves_mid_conversation_system_messages_into_the_system_prompt():
    from benchmarks.agent.adapter import fold_system_messages
    body = {"model": "m", "system": [{"type": "text", "text": "You are an agent."}], "messages": [
        {"role": "user", "content": [{"type": "text", "text": "context"}]},
        {"role": "system", "content": [{"type": "text", "text": "## repo-insight\nUse the map."}]},
        {"role": "user", "content": "Fix the bug."}]}
    folded = fold_system_messages(body)
    assert [b["text"] for b in folded["system"]] == ["You are an agent.", "## repo-insight\nUse the map."]
    assert [m["role"] for m in folded["messages"]] == ["user"]
    assert [b["text"] for b in folded["messages"][0]["content"]] == ["context", "Fix the bug."]
    assert fold_system_messages({"system": "s", "messages": [{"role": "user", "content": "x"}]}) == \
        {"system": "s", "messages": [{"role": "user", "content": "x"}]}


def test_the_adapter_passes_requests_and_streamed_replies_through(tmp_path):
    import http.server
    import threading
    import urllib.request
    from benchmarks.agent.adapter import handler
    seen = []

    class Model(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for part in (b"event: a\ndata: 1\n\n", b"event: b\ndata: 2\n\n"):
                self.wfile.write(part)
                self.wfile.flush()

        def log_message(self, *args):
            pass

    model = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
    adapter = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), handler(f"http://127.0.0.1:{model.server_address[1]}"))
    for server in (model, adapter):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        body = {"system": "s", "stream": True, "messages": [
            {"role": "system", "content": "the map"}, {"role": "user", "content": "hi"}]}
        request = urllib.request.Request(f"http://127.0.0.1:{adapter.server_address[1]}/v1/messages",
                                         data=json.dumps(body).encode(),
                                         headers={"content-type": "application/json", "x-api-key": "k"})
        with urllib.request.urlopen(request, timeout=10) as reply:
            assert reply.headers["content-type"] == "text/event-stream"
            assert reply.read() == b"event: a\ndata: 1\n\nevent: b\ndata: 2\n\n"
        assert seen[0]["system"] == [{"type": "text", "text": "s"}, {"type": "text", "text": "the map"}]
        assert [m["role"] for m in seen[0]["messages"]] == ["user"]
    finally:
        model.shutdown()
        adapter.shutdown()


def test_the_adapter_asks_again_when_a_reply_neither_says_nor_does_anything(tmp_path):
    import http.server
    import threading
    import urllib.request
    from benchmarks.agent.adapter import acts, handler
    empty = (b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
             b'"content_block":{"type":"thinking","thinking":"Let us inspect the file."}}\n\n')
    useful = (b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
              b'"content_block":{"type":"tool_use","id":"t1","name":"Read","input":{}}}\n\n')
    assert not acts(empty, True) and acts(useful, True)
    replies = [empty, empty, useful]

    class Model(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            self.wfile.write(replies.pop(0))

        def log_message(self, *args):
            pass

    log = tmp_path / "retries.jsonl"
    model = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
    adapter = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), handler(f"http://127.0.0.1:{model.server_address[1]}", 2, log))
    for server in (model, adapter):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{adapter.server_address[1]}/v1/messages",
                                         data=b'{"messages": []}', headers={"content-type": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as reply:
            assert reply.read() == useful
        assert log.read_text(encoding="utf-8").count("retry") == 2
    finally:
        model.shutdown()
        adapter.shutdown()


def test_delivery_arms_differ_only_in_how_the_map_reaches_the_agent(tmp_path):
    from benchmarks.agent.ladder import delivery_arms
    from benchmarks.agent.runner import ClaudeCode
    plain, lean, brief, push = delivery_arms("gpt-oss-120b")
    assert [a.name for a in (plain, lean, brief, push)] == ["r0-plain", "r0-lean", "r0-brief", "r0-push"]
    assert {(a.model, a.max_turns, a.effort) for a in (plain, lean, brief, push)} == {("gpt-oss-120b", 40, "")}
    agent = ClaudeCode(base_url="http://127.0.0.1:1")
    assert "repo-insight" in agent.mcp_config(tmp_path, True)["mcpServers"]
    assert agent.settings(lean) is None
    assert set(agent.settings(brief)["hooks"]) == {"UserPromptSubmit"}
    assert set(agent.settings(push)["hooks"]) == {"UserPromptSubmit", "PostToolUse"}
    argv = agent.command(push, tmp_path / "mcp.json", tmp_path / "s.json")
    assert argv[argv.index("--settings") + 1] == str(tmp_path / "s.json")


def test_a_self_hosted_model_has_no_per_run_dollar_cap(tmp_path):
    from benchmarks.agent.ladder import delivery_arms
    from benchmarks.agent.runner import ClaudeCode
    arm = delivery_arms("gpt-oss-120b")[1]
    assert "--max-budget-usd" not in ClaudeCode(base_url="http://127.0.0.1:1").command(arm, tmp_path / "m.json")
    assert "--max-budget-usd" in ClaudeCode().command(arm, tmp_path / "m.json")      # metered: kept
