# benchmarks/agent/report.py
"""Turn a run directory into a report a person can read, and a JSON summary."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .score import MEASURES, SCORED, arm_means, paired_difference, per_task

RATES = {"resolved", "recall", "all_found", "hit1", "precision", "function_recall", "answered"}


def load(run_dir: Path) -> tuple[dict, list[dict], dict[str, dict]]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    runs = _latest(_jsonl(run_dir / "results.jsonl"))
    verdicts = {(e["task"], e["arm"], e["repeat"]): e["resolved"] for e in _jsonl(run_dir / "evaluations.jsonl")}
    for run in runs:
        if (run["task"], run["arm"], run["repeat"]) in verdicts:
            run["resolved"] = verdicts[(run["task"], run["arm"], run["repeat"])]
    gold = {task["instance_id"]: dict(task) for task in manifest["tasks"]}
    for extra in _jsonl(run_dir / "gold.jsonl"):
        gold.setdefault(extra["instance_id"], {}).update(extra)
    return manifest, runs, gold


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _latest(runs: list[dict]) -> list[dict]:
    """A retried run replaces its earlier attempt."""
    kept: dict[tuple, dict] = {}
    for run in runs:
        kept[(run["task"], run["arm"], run["repeat"])] = run
    return list(kept.values())


def shakedown(manifest: dict, runs: list[dict]) -> list[tuple[str, bool, str]]:
    """The Stage 0 gate: is this harness measuring anything?"""
    started = {r["arm"] for r in runs}                # `run --arm` may leave an arm for later
    waiting = [arm["name"] for arm in manifest["arms"] if arm["name"] not in started]
    planned = len(manifest["tasks"]) * len(started) * manifest["repeats"]
    scored = [r for r in runs if r["status"] in SCORED]
    broken = [r for r in runs if r["status"] not in SCORED]
    with_map = [r for r in scored if r["with_map"]]
    used = [r for r in with_map if r["map_calls"]]
    offered = [r for r in with_map if r["map_offered"]]
    leaked = [r for r in scored if not r["with_map"] and (r["map_offered"] or r["map_calls"])]
    real = [r for r in scored if r.get("agent") != "standin"]
    checks = [
        ("every planned run finished", bool(runs) and len(scored) == planned,
         f"{len(scored)} of {planned} scored, {len(broken)} failed outside the agent"
         + (f"; not started yet: {', '.join(waiting)}" if waiting else "")),
        ("the map's tools reached the agent", bool(with_map) and len(offered) == len(with_map), f"{len(offered)} of {len(with_map)} map runs"),
        ("the agent used the map", bool(with_map) and len(used) >= 0.8 * len(with_map), f"{len(used)} of {len(with_map)} map runs called it"),
        ("the control arm had no map", not leaked, f"{len(leaked)} control runs saw it"),
        ("no tool call was refused", not any(r["denied"] for r in scored), f"{sum(r['denied'] for r in scored)} refusals"),
        ("answers were parsable", bool(scored) and sum(r["answered"] for r in scored) >= 0.9 * len(scored), f"{sum(r['answered'] for r in scored)} of {len(scored)} runs gave one"),
    ]
    if real:
        recorded = [r for r in real if (r["cost_usd"] > 0 or r.get("self_hosted")) and r["input_tokens"] > 0]
        checks.append(("cost and tokens were recorded", len(recorded) == len(real),
                       f"{len(recorded)} of {len(real)} runs"))
    return checks


def summarise(run_dir: Path) -> dict:
    manifest, runs, gold = load(run_dir)
    table = per_task(runs, gold)
    arms = {arm["name"]: arm for arm in manifest["arms"]}
    summary: dict = {
        "run_dir": str(run_dir), "stage": manifest.get("stage"), "agent": sorted({r.get("agent", "") for r in runs}),
        "tasks": len(manifest["tasks"]), "repeats": manifest["repeats"], "runs": len(runs),
        "status": dict(Counter(r["status"] for r in runs)),
        "spent_usd": round(sum(r["cost_usd"] for r in runs), 4),
        "shakedown": [{"check": c, "passed": ok, "detail": d} for c, ok, d in shakedown(manifest, runs)],
        "arms": {name: arm_means(scores) for name, scores in table.items()},
        "map_tools": dict(sum((Counter({k: v for k, v in r["tool_calls"].items() if k.startswith("mcp__")})
                               for r in runs if r["with_map"]), Counter())),
        "comparisons": [],
    }
    opponent = table.get("r0-plain")
    for rung in sorted({arm["rung"] for arm in arms.values()}):
        control = table.get(f"r{rung}-plain")
        # Every map arm of the rung against its plain arm: r{n}-map on the ladder, or
        # the delivery arms (lean, brief, push) of one model.
        for name in sorted((n for n, a in arms.items() if a["rung"] == rung and a["with_map"]),
                           key=lambda n: list(arms).index(n)):
            treatment = table.get(name)
            if not (treatment and control):
                continue
            what = "with the map" if name.endswith("-map") else name.split("-", 1)[1]
            summary["comparisons"].append(_compare(f"rung {rung}: {what} − without", treatment, control))
            for label, keep in (("issue names a gold file", True), ("issue does not", False)):
                subset = {t for t in treatment if bool(gold.get(t, {}).get("names_a_gold_file")) == keep}
                if subset and len(subset) < len(treatment):
                    summary["comparisons"].append(_compare(
                        f"rung {rung}, {what}, {label} ({len(subset)} tasks)",
                        {t: s for t, s in treatment.items() if t in subset},
                        {t: s for t, s in control.items() if t in subset}))
            if rung and opponent:
                summary["comparisons"].append(_compare(f"rung {rung} {what} − the fixed opponent", treatment, opponent))
    return summary


def _compare(title: str, treatment: dict, control: dict) -> dict:
    rows = {}
    for key, _, _ in MEASURES:
        difference = paired_difference(treatment, control, key)
        if difference:
            rows[key] = difference
    return {"title": title, "measures": rows}


def render(summary: dict) -> str:
    lines = [f"# Agent benchmark: {Path(summary['run_dir']).name}", "",
             f"Agent: {', '.join(summary['agent']) or 'none yet'} · {summary['tasks']} tasks × "
             f"{len(summary['arms'])} arms × {summary['repeats']} repeats · {summary['runs']} runs · "
             f"${summary['spent_usd']:.2f} spent · outcomes: "
             + ", ".join(f"{count} {status}" for status, count in sorted(summary["status"].items())), ""]
    if summary["agent"] == ["standin"]:
        lines += ["> Stand-in agent: no model was involved. This proves the harness and compares the map's",
                  "> search with plain text search on issue text. It is not evidence about coding agents.",
                  "> Read the file measures only: text search names no functions, so the function measure",
                  "> is one-sided here, and turns, tokens and cost are fixed by construction.", ""]
    lines += ["## Is the harness measuring anything?", "", "| check | | detail |", "|---|---|---|"]
    lines += [f"| {c['check']} | {'pass' if c['passed'] else '**FAIL**'} | {c['detail']} |" for c in summary["shakedown"]]
    lines += ["", "## Arms", "", "| arm | " + " | ".join(label for _, label, _ in MEASURES) + " |",
              "|---|" + "---:|" * len(MEASURES)]
    for name in sorted(summary["arms"]):
        means = summary["arms"][name]
        lines.append(f"| {name} | " + " | ".join(_format(key, means.get(key)) for key, _, _ in MEASURES) + " |")
    if summary["map_tools"]:
        lines += ["", "Map tools called: " + ", ".join(
            f"{name.split('__')[-1]} ×{count}" for name, count in sorted(summary["map_tools"].items(), key=lambda i: -i[1]))]
    for comparison in summary["comparisons"]:
        lines += ["", f"## {comparison['title']}", "",
                  "| measure | difference | 95% interval | tasks | |", "|---|---:|---|---:|---|"]
        for key, label, higher_is_better in MEASURES:
            row = comparison["measures"].get(key)
            if not row:
                continue
            verdict = ""
            if row["clear"]:
                verdict = "better" if (row["difference"] > 0) == higher_is_better else "worse"
            lines.append(f"| {label} | {_format(key, row['difference'], signed=True)} | "
                         f"{_format(key, row['low'], signed=True)} to {_format(key, row['high'], signed=True)} | "
                         f"{row['tasks']} | {verdict} |")
    lines += ["", "Differences are paired by task; an interval that excludes zero is marked. "
              "Runs that failed outside the agent are retried, not scored."]
    return "\n".join(lines) + "\n"


def _format(key: str, value, signed: bool = False) -> str:
    if value is None:
        return "–"
    sign = "+" if signed and value > 0 else ""
    if key in RATES:
        return f"{sign}{value * 100:.1f}{' pts' if signed else '%'}"
    if key == "cost_usd":
        return f"{sign}{value:.3f}"
    if key in ("input_tokens", "output_tokens"):
        return f"{sign}{value:,.0f}"
    return f"{sign}{value:.1f}"


def write(run_dir: Path) -> Path:
    summary = summarise(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    target = run_dir / "report.md"
    target.write_text(render(summary), encoding="utf-8")
    return target
