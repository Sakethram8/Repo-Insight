# benchmarks/agent/score.py
"""Scoring: per run, per arm, and the paired differences between arms.

Agent runs vary, and tasks differ far more than arms do. So every comparison is
paired by task: the repeats of a task are averaged within each arm, the two arms
are subtracted task by task, and the confidence interval comes from resampling
tasks. Runs that failed for reasons outside the agent (rate limits, a crashed
process) are retried, never scored.
"""

from __future__ import annotations

import random
from collections import defaultdict
from statistics import mean
from typing import Iterable, Optional

SCORED = ("ok", "max_turns", "max_budget", "timeout", "agent_error")   # real outcomes
MEASURES = [   # key, label, whether higher is better
    ("resolved", "issues fixed (hidden tests pass)", True),
    ("recall", "gold files named", True),
    ("all_found", "every gold file named", True),
    ("hit1", "first file named is right", True),
    ("precision", "named files that are right", True),
    ("function_recall", "gold functions named", True),
    ("answered", "gave an answer", True),
    ("turns", "turns", False),
    ("tool_calls", "tool calls", False),
    ("input_tokens", "tokens read", False),
    ("output_tokens", "tokens written", False),
    ("cost_usd", "cost (USD)", False),
    ("wall_seconds", "wall time (s)", False),
    ("first_gold_seen", "tool calls until a gold file was shown", False),
]


def score_run(run: dict, gold_files: list[str], gold_functions: Optional[list[str]] = None) -> dict:
    named = run.get("answer_files") or []
    gold = set(gold_files)
    right = [f for f in named if f in gold]
    scores = {
        "recall": len(set(right)) / len(gold) if gold else 0.0,
        "precision": len(right) / len(named) if named else 0.0,
        "hit1": float(bool(named) and named[0] in gold),
        "all_found": float(bool(gold) and gold <= set(named)),
        "answered": float(bool(run.get("answered"))),
        "turns": float(run.get("turns") or 0),
        "tool_calls": float(sum((run.get("tool_calls") or {}).values())),
        "input_tokens": float(run.get("input_tokens") or 0),
        "output_tokens": float(run.get("output_tokens") or 0),
        "cost_usd": float(run.get("cost_usd") or 0.0),
        "wall_seconds": float(run.get("wall_seconds") or 0.0),
    }
    if run.get("resolved") is not None:
        scores["resolved"] = float(run["resolved"])
    if run.get("first_gold_seen") is not None:
        scores["first_gold_seen"] = float(run["first_gold_seen"])
    if gold_functions:
        scores["function_recall"] = _function_recall(run.get("answer_functions") or [], gold_functions)
    return scores


def _function_recall(named: list[str], gold: list[str]) -> float:
    """A gold function counts as named when the file matches and so does the
    function's own name; agents write `Class.method`, `method` and dotted module
    paths for the same thing."""
    def parts(entry: str) -> tuple[str, str]:
        path, _, name = entry.partition("::")
        return path, name.rsplit(".", 1)[-1].strip("()")
    wanted = {parts(g) for g in gold}
    found = {parts(n) for n in named}
    return len(wanted & found) / len(wanted) if wanted else 0.0


def per_task(runs: Iterable[dict], gold: dict[str, dict]) -> dict[str, dict[str, dict[str, float]]]:
    """{arm: {task: {measure: mean over repeats}}}, scored runs only."""
    collected: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        truth = gold.get(run["task"])
        if run.get("status") in SCORED and truth:
            collected[run["arm"]][run["task"]].append(
                score_run(run, truth["gold_files"], truth.get("gold_functions")))
    result: dict[str, dict[str, dict[str, float]]] = {}
    for arm, tasks in collected.items():
        result[arm] = {}
        for task, scores in tasks.items():
            keys = {key for score in scores for key in score}
            result[arm][task] = {key: mean(s[key] for s in scores if key in s) for key in keys}
    return result


def arm_means(table: dict[str, dict[str, float]]) -> dict[str, float]:
    keys = {key for scores in table.values() for key in scores}
    return {key: mean(s[key] for s in table.values() if key in s) for key in keys}


def paired_difference(treatment: dict[str, dict[str, float]], control: dict[str, dict[str, float]],
                      measure: str, resamples: int = 10000, seed: int = 11) -> Optional[dict]:
    """Mean of (treatment − control) over the tasks both arms scored, with a
    bootstrap 95% interval from resampling tasks."""
    differences = [treatment[t][measure] - control[t][measure] for t in sorted(treatment)
                   if t in control and measure in treatment[t] and measure in control[t]]
    if not differences:
        return None
    rng = random.Random(seed)
    count = len(differences)
    means = sorted(mean(rng.choices(differences, k=count)) for _ in range(resamples)) if count > 1 else differences
    low, high = means[int(0.025 * (len(means) - 1))], means[int(0.975 * (len(means) - 1))]
    return {"tasks": count, "difference": mean(differences), "low": low, "high": high,
            "clear": count > 1 and (low > 0 or high < 0)}
