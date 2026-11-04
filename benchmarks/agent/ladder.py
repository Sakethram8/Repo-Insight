# benchmarks/agent/ladder.py
"""The arms: one fixed opponent, and a ladder of constrained agents that each run
twice — with the map and without.

Every rung's own "without" arm is what makes a result readable. If the rung-5
agent with the map ties the opponent, that only means something when the rung-5
agent *without* the map does not.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

OPPONENT_MODEL = "claude-opus-5"
FULL_TURNS = 40


@dataclass(frozen=True)
class Arm:
    name: str
    rung: int
    with_map: bool
    model: str = OPPONENT_MODEL
    effort: str = "high"
    max_turns: int = FULL_TURNS
    max_budget_usd: float = 2.0        # hard per-run ceiling, enforced by the agent CLI
    # How the map reaches the agent (delivery_arms): which tools it is shown, and the
    # hooks that put the map's knowledge in front of it without a tool call.
    tools: str = "full"                # "full" (all 19) or "lean" (five)
    brief: bool = False                # a briefing on the task before the first turn
    annotate: bool = False             # route lines added to Read and Grep results

    def to_dict(self) -> dict:
        return asdict(self)


RUNGS = [   # (rung, model, effort, share of the full turn budget)
    (0, OPPONENT_MODEL, "high", 1.00),
    (1, OPPONENT_MODEL, "high", 0.60),
    (2, OPPONENT_MODEL, "high", 0.35),
    (3, OPPONENT_MODEL, "medium", 0.35),
    (4, OPPONENT_MODEL, "low", 0.35),
    (5, "claude-sonnet-5", "high", 1.00),
    (6, "claude-haiku-4-5", "high", 1.00),
]


def delivery_arms(model: str, max_budget_usd: float = 2.0, full_turns: int = FULL_TURNS) -> list[Arm]:
    """Four ways to give one agent the map, against none:

        r0-plain   no map
        r0-lean    the five lean tools
        r0-brief   lean, plus a briefing on the task (UserPromptSubmit hook)
        r0-push    brief, plus route lines on every Read and Grep (PostToolUse hook)
    """
    effort = "" if model.startswith("claude-haiku") or not model.startswith("claude") else "high"
    common = {"rung": 0, "model": model, "effort": effort, "max_turns": full_turns,
              "max_budget_usd": max_budget_usd}
    return [Arm(name="r0-plain", with_map=False, **common),
            Arm(name="r0-lean", with_map=True, tools="lean", **common),
            Arm(name="r0-brief", with_map=True, tools="lean", brief=True, **common),
            Arm(name="r0-push", with_map=True, tools="lean", brief=True, annotate=True, **common)]


def arms(rungs: list[int], max_budget_usd: float = 2.0, full_turns: int = FULL_TURNS,
         model: str | None = None) -> list[Arm]:
    """Both arms of each requested rung. Rung 0 without the map is the fixed opponent.

    *model* puts every rung on one model, such as an open-weights one served
    locally; the rungs then differ only in turns and effort."""
    result = []
    for rung, ladder_model, effort, share in RUNGS:
        if rung not in rungs:
            continue
        name = model or ladder_model
        # Haiku 4.5 rejects the effort setting, and other providers' models have none.
        effort = "" if name.startswith("claude-haiku") or not name.startswith("claude") else effort
        for with_map in (False, True):
            result.append(Arm(name=f"r{rung}-{'map' if with_map else 'plain'}", rung=rung,
                              with_map=with_map, model=name, effort=effort,
                              max_turns=max(3, round(full_turns * share)),
                              max_budget_usd=max_budget_usd))
    return result
