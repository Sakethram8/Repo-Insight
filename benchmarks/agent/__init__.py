"""Agent benchmark: what is Repo-Insight worth to a coding agent?

    python -m benchmarks.agent prepare  --run-dir RUN --tasks 10
    python -m benchmarks.agent run      --run-dir RUN --max-total-usd 5
    python -m benchmarks.agent report   --run-dir RUN

See docs/benchmark-plan.md for the design. This package covers the stages that
need no Docker: the shakedown and localisation.
"""
