# benchmarks/agent/__main__.py
"""prepare → run → (evaluate) → report. See the package docstring and docs/benchmark-plan.md.

`prepare` fixes the task list, the arms and the caps in a manifest before
anything runs. `run` is resumable, and it spends nothing it was not told it
could: a real agent needs --max-total-usd, and a run only starts if its own
worst case still fits under that ceiling.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import repos, report
from .ladder import Arm, arms, delivery_arms
from .runner import STAGES, ClaudeCode, RunRecord, run_once
from .score import SCORED
from .tasks import Task, fetch_verified, gold_functions, select, to_task

STANDIN = Path(__file__).with_name("standin.py")


class Budget:
    """A spending ceiling that holds even if every run in flight hits its own cap."""

    def __init__(self, ceiling: float, spent: float = 0.0):
        self.ceiling, self.spent, self.reserved = ceiling, spent, 0.0
        self._lock = threading.Lock()

    def reserve(self, amount: float) -> bool:
        with self._lock:
            if self.spent + self.reserved + amount > self.ceiling + 1e-9:
                return False
            self.reserved += amount
            return True

    def settle(self, reserved: float, actual: float) -> None:
        with self._lock:
            self.reserved -= reserved
            self.spent += actual


# -- prepare -------------------------------------------------------------------

def prepare(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    if (run_dir / "manifest.json").exists() and not args.force:
        print(f"{run_dir} already has a manifest; the task list is fixed once made (--force to redo)", file=sys.stderr)
        return 2
    if args.tasks_file:
        rows = [json.loads(line) for line in Path(args.tasks_file).read_text(encoding="utf-8").splitlines() if line.strip()]
        tasks = [task for task in map(to_task, rows) if task]
    else:
        rows = fetch_verified(repos.bench_dir() / "datasets")
        if args.difficulty:
            rows = [row for row in rows if row.get("difficulty") in args.difficulty]
        if args.instance:
            tasks = [task for task in map(to_task, (r for r in rows if r["instance_id"] in args.instance)) if task]
        else:
            tasks = select(rows, args.tasks, seed=args.seed, repos=args.repo or None)
    if not tasks:
        print("no usable tasks", file=sys.stderr)
        return 1
    if args.arms == "delivery":
        if not args.model:
            print("--arms delivery needs --model", file=sys.stderr)
            return 1
        chosen = delivery_arms(args.model, max_budget_usd=args.max_run_usd, full_turns=args.full_turns)
    else:
        chosen = arms(args.rung, max_budget_usd=args.max_run_usd, full_turns=args.full_turns,
                      model=args.model)
    manifest = {
        "stage": args.stage, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed, "difficulty": args.difficulty, "repeats": args.repeats, "embed": args.embed, "full_turns": args.full_turns,
        "summaries": args.summaries, "summary_limit": args.summary_limit,
        "arms": [arm.to_dict() for arm in chosen], "tasks": [task.to_dict() for task in tasks],
        "versions": _versions(),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    runs = len(tasks) * len(chosen) * args.repeats
    by_repo: dict[str, int] = {}
    for task in tasks:
        by_repo[task.repo] = by_repo.get(task.repo, 0) + 1
    print(f"{len(tasks)} tasks × {len(chosen)} arms × {args.repeats} repeats = {runs} runs")
    print("  " + ", ".join(f"{repo} {count}" for repo, count in sorted(by_repo.items(), key=lambda i: -i[1])))
    print(f"  {sum(task.names_a_gold_file for task in tasks)} issues name a gold file outright")
    print(f"  worst case with a real agent: ${runs * args.max_run_usd:,.0f} "
          f"({runs} runs × ${args.max_run_usd:g} cap); the ceiling you pass to `run` is what binds")
    if not args.no_clone:
        for repo in sorted(by_repo):
            repos.mirror(repo)
    return 0


def _versions() -> dict:
    def out(*command: str) -> str:
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=20, encoding="utf-8", errors="replace").stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return ""
    from importlib.metadata import PackageNotFoundError, version
    try:
        installed = version("repo-insight-mcp")
    except PackageNotFoundError:
        installed = ""
    here = str(Path(__file__).resolve().parents[2])
    return {"repo_insight": installed, "python": platform.python_version(), "platform": sys.platform,
            "git_head": out("git", "-C", here, "rev-parse", "--short", "HEAD"),
            "uncommitted_changes": bool(out("git", "-C", here, "status", "--porcelain"))}


# -- run -------------------------------------------------------------------------

def run(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    tasks = [Task(**task) for task in manifest["tasks"]][: args.limit_tasks or None]
    chosen = [Arm(**arm) for arm in manifest["arms"] if not args.arm or arm["name"] in args.arm]
    standin = args.agent == "standin"
    # A model on our own server is paid for by the hour, not the token: no ceiling to set.
    metered = not standin and not args.base_url
    if metered and args.max_total_usd is None:
        print("a real agent spends money: say how much with --max-total-usd", file=sys.stderr)
        return 2
    agent = ClaudeCode([sys.executable, str(STANDIN)] if standin else [args.agent_binary],
                       embed=manifest["embed"], name="standin" if standin else "claude-code",
                       base_url=args.base_url, stage=manifest.get("stage", "localisation"))
    deadline = (time.monotonic() + args.stop_after_minutes * 60
                if args.stop_after_minutes is not None else None)

    results_path = run_dir / "results.jsonl"
    earlier = report._latest(report._jsonl(results_path))
    done = {(r["task"], r["arm"], r["repeat"]) for r in earlier
            if r["status"] in SCORED or not args.retry_errors}
    budget = Budget(args.max_total_usd if metered else float("inf"), sum(r["cost_usd"] for r in earlier))
    plan = [(task, [(arm, repeat) for arm in chosen for repeat in range(manifest["repeats"])
                    if (task.instance_id, arm.name, repeat) not in done]) for task in tasks]
    plan = [(task, todo) for task, todo in plan if todo]
    # Seeded order, so a run cut short by --stop-after-minutes is still a fair sample.
    random.Random(f"{manifest['seed']}:order").shuffle(plan)
    total = sum(len(todo) for _, todo in plan)
    print(f"{total} runs to do across {len(plan)} tasks; ${budget.spent:.2f} spent so far"
          + (f", ceiling ${budget.ceiling:.2f}" if metered else ""))
    if args.dry_run:
        example = agent.command(chosen[-1], run_dir / "example.mcp.json")
        print("  e.g. " + " ".join(example))
        return 0
    (run_dir / "invocations.jsonl").open("a", encoding="utf-8").write(json.dumps({
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "agent": agent.name,
        "agent_version": agent.version(), "ceiling_usd": args.max_total_usd if metered else None,
        "base_url": args.base_url,
        "jobs": args.jobs, "versions": _versions()}) + "\n")

    write_lock, stopped, out_of_time = threading.Lock(), threading.Event(), threading.Event()

    def record(path: Path, data: dict) -> None:
        with write_lock, path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(data) + "\n")

    def one_task(item: tuple[Task, list[tuple[Arm, int]]]) -> None:
        task, todo = item
        if stopped.is_set() or out_of_time.is_set() or (deadline is not None and time.monotonic() > deadline):
            return
        base = repos.bench_dir() / "worktrees" / run_dir.name / task.instance_id
        trees: dict[bool, Path] = {}
        try:
            for with_map in sorted({arm.with_map for arm, _ in todo}):
                trees[with_map] = repos.checkout(task.repo, task.base_commit, base / f"w{int(with_map)}")
            first = next(iter(trees.values()))
            extra = {"instance_id": task.instance_id, "gold_functions": gold_functions(first, args_patch(run_dir, task))}
            if True in trees:
                extra["map"] = repos.build_map(trees[True], embed=manifest["embed"],
                                               summaries=manifest.get("summaries", "off"),
                                               summary_limit=manifest.get("summary_limit"))
            record(run_dir / "gold.jsonl", extra)
            random.Random(f"{manifest['seed']}:{task.instance_id}").shuffle(todo)
            for arm, repeat in todo:
                reserve = arm.max_budget_usd if metered else 0.0
                if deadline is not None and time.monotonic() > deadline:
                    out_of_time.set()
                if stopped.is_set() or out_of_time.is_set():
                    return
                if not budget.reserve(reserve):
                    stopped.set()
                    return
                outcome = RunRecord(task=task.instance_id, arm=arm.name, rung=arm.rung,
                                    with_map=arm.with_map, repeat=repeat, agent=agent.name)
                try:
                    outcome = run_once(agent, task, arm, repeat, trees[arm.with_map],
                                       run_dir / "transcripts" / task.instance_id, timeout=args.timeout)
                finally:
                    budget.settle(reserve, outcome.cost_usd)
                record(results_path, outcome.to_dict())
                print(f"  {task.instance_id} {arm.name}#{repeat}: {outcome.status}, "
                      f"{outcome.turns} turns, ${outcome.cost_usd:.3f}, named {len(outcome.answer_files)} "
                      f"({len(set(outcome.answer_files) & set(task.gold_files))}/{len(task.gold_files)} right)"
                      + (f", map ×{outcome.map_calls}" if arm.with_map else ""))
        except (repos.CheckoutError, subprocess.TimeoutExpired, OSError) as exc:
            print(f"  {task.instance_id}: skipped, {exc}", file=sys.stderr)
        finally:
            if not args.keep_worktrees:
                for tree in trees.values():
                    try:
                        repos.discard(task.repo, tree)
                    except repos.CheckoutError:
                        pass

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        list(pool.map(one_task, plan))
    if stopped.is_set():
        print(f"stopped at the spending ceiling: ${budget.spent:.2f} of ${budget.ceiling:.2f}")
    if out_of_time.is_set() or (deadline is not None and time.monotonic() > deadline):
        print(f"stopped at the time limit ({args.stop_after_minutes:g} minutes); run again to carry on")
    print(f"report: {report.write(run_dir)}")
    return 0


# -- evaluate --------------------------------------------------------------------

EVALUATOR = [sys.executable, "-m", "swebench.harness.run_evaluation"]


def evaluate(args: argparse.Namespace) -> int:
    """Score end-to-end patches with SWE-bench's own evaluator (it needs Docker):
    each patch is applied in the task's container and the hidden tests are run."""
    run_dir = Path(args.run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("stage") != "end-to-end":
        print("only an end-to-end run has patches to evaluate", file=sys.stderr)
        return 2
    evaluated = {(e["task"], e["arm"], e["repeat"]) for e in report._jsonl(run_dir / "evaluations.jsonl")}
    pending: dict[str, list[dict]] = {}
    for run in report._latest(report._jsonl(run_dir / "results.jsonl")):
        if run["status"] in SCORED and (run["task"], run["arm"], run["repeat"]) not in evaluated:
            pending.setdefault(f"{run['arm']}-{run['repeat']}", []).append(run)
    if not pending:
        print("nothing left to evaluate")
        return 0
    work = run_dir / "eval"
    work.mkdir(exist_ok=True)
    evaluator = args.evaluator.split() if args.evaluator else EVALUATOR
    for model, runs in sorted(pending.items()):
        predictions = work / f"{model}.jsonl"
        predictions.write_text("".join(json.dumps({
            "instance_id": run["task"], "model_name_or_path": model,
            "model_patch": Path(run["patch_file"]).read_text(encoding="utf-8") if run.get("patch_file") else ""}) + "\n"
            for run in runs), encoding="utf-8")
        run_id = f"{run_dir.name}-{model}"
        print(f"evaluating {len(runs)} patches from {model}")
        subprocess.run([*evaluator, "--dataset_name", args.dataset, "--predictions_path", str(predictions),
                        "--instance_ids", *[run["task"] for run in runs],
                        "--max_workers", str(args.max_workers), "--run_id", run_id],
                       cwd=work, check=False)
        verdicts = work / f"{model}.{run_id}.json"
        if not verdicts.exists():
            print(f"  no report from the evaluator for {model}; see {work}", file=sys.stderr)
            continue
        outcome = json.loads(verdicts.read_text(encoding="utf-8"))
        resolved, failed = set(outcome.get("resolved_ids", [])), set(outcome.get("error_ids", []))
        with (run_dir / "evaluations.jsonl").open("a", encoding="utf-8") as handle:
            for run in runs:
                if run["task"] in failed:      # the evaluator broke, not the patch: try again next time
                    continue
                handle.write(json.dumps({"task": run["task"], "arm": run["arm"], "repeat": run["repeat"],
                                         "resolved": run["task"] in resolved}) + "\n")
        print(f"  {len(resolved)} of {len(runs)} resolved")
    print(f"report: {report.write(run_dir)}")
    return 0


def args_patch(run_dir: Path, task: Task) -> str:
    """The gold patch for *task*: kept out of the manifest and the checkout, read
    only to work out which functions the fix touched."""
    for source in (run_dir / "patches.jsonl", repos.bench_dir() / "datasets" / "swebench_verified.jsonl"):
        if source.exists():
            for line in source.read_text(encoding="utf-8").splitlines():
                if task.instance_id in line:
                    row = json.loads(line)
                    if row.get("instance_id") == task.instance_id:
                        return row.get("patch", "")
    return ""


def show(args: argparse.Namespace) -> int:
    target = report.write(Path(args.run_dir))
    print(target.read_text(encoding="utf-8"))
    print(f"written to {target}", file=sys.stderr)
    return 0


# -- command line ------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.agent", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("prepare", help="fix the tasks, arms and caps for a run")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--tasks", type=int, default=10, help="how many SWE-bench Verified tasks (default 10)")
    p.add_argument("--tasks-file", help="JSONL rows in SWE-bench's format, instead of the dataset")
    p.add_argument("--repo", action="append", help="only these projects, e.g. django/django")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--rung", type=int, action="append", help="ladder rungs to run (default 0)")
    p.add_argument("--arms", choices=("ladder", "delivery"), default="ladder",
                   help="ladder: each rung with the map and without; delivery: one model with no map, "
                        "lean tools, lean + briefing, lean + briefing + annotations")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--full-turns", type=int, default=40, help="the unconstrained turn cap")
    p.add_argument("--max-run-usd", type=float, default=2.0, help="hard cap on any single run")
    p.add_argument("--stage", choices=STAGES, default="localisation",
                   help="name where the fix goes, or write the fix (scored later by `evaluate`)")
    p.add_argument("--difficulty", action="append",
                   choices=["<15 min fix", "15 min - 1 hour", "1-4 hours", ">4 hours"],
                   help="only tasks SWE-bench Verified rates this hard to fix (repeatable)")
    p.add_argument("--model", help="run every arm on this model instead of the ladder's, "
                                    "e.g. an open-weights model behind `run --base-url`")
    p.add_argument("--instance", action="append", help="these SWE-bench instance ids, instead of a sample")
    p.add_argument("--embed", action="store_true", help="build the map with embeddings")
    p.add_argument("--summaries", choices=["off", "local"], default="off",
                   help="who writes the map's summaries: nobody (the default, free ones only) "
                        "or a model on this machine")
    p.add_argument("--summary-limit", type=int, help="at most this many functions and classes summarized")
    p.add_argument("--no-clone", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(handler=prepare)

    r = commands.add_parser("run", help="do the runs that are not done yet")
    r.add_argument("--run-dir", required=True)
    r.add_argument("--agent", choices=["claude", "standin"], default="claude")
    r.add_argument("--agent-binary", default="claude")
    r.add_argument("--base-url", help="send the agent's requests to this Anthropic-compatible server "
                                      "(Ollama, vLLM) instead of Anthropic; no spending ceiling needed")
    r.add_argument("--max-total-usd", type=float, help="spending ceiling for this run directory, all invocations")
    r.add_argument("--arm", action="append", help="only these arms, e.g. r0-map (default: all in the manifest)")
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument("--timeout", type=int, default=1200, help="seconds before a run is killed")
    r.add_argument("--limit-tasks", type=int)
    r.add_argument("--retry-errors", action="store_true", help="redo runs that failed outside the agent")
    r.add_argument("--keep-worktrees", action="store_true")
    r.add_argument("--stop-after-minutes", type=float,
                   help="start no new runs after this long; a later `run` carries on")
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(handler=run)

    e = commands.add_parser("evaluate", help="score end-to-end patches with SWE-bench's evaluator (needs Docker)")
    e.add_argument("--run-dir", required=True)
    e.add_argument("--dataset", default="princeton-nlp/SWE-bench_Verified")
    e.add_argument("--max-workers", type=int, default=8)
    e.add_argument("--evaluator", help="the evaluator command (default: swebench's run_evaluation)")
    e.set_defaults(handler=evaluate)

    s = commands.add_parser("report", help="write report.md and summary.json")
    s.add_argument("--run-dir", required=True)
    s.set_defaults(handler=show)

    args = parser.parse_args(argv)
    if getattr(args, "rung", None) is None and args.command == "prepare":
        args.rung = [0]
    return int(args.handler(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
