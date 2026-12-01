# benchmarks/agent/tasks.py
"""Benchmark tasks and their ground truth.

A localisation task is an issue from SWE-bench Verified: the agent reads the
issue and names the files and functions that need to change. The answer key is
the files (and the functions) the project's own fix touched — taken from the
gold patch, never from Repo-Insight, so the tool being measured has no hand in
marking its own work.
"""

from __future__ import annotations

import ast
import json
import random
import re
import subprocess
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

DATASET = "princeton-nlp/SWE-bench_Verified"
ROWS_API = ("https://datasets-server.huggingface.co/rows?dataset={dataset}"
            "&config=default&split=test&offset={offset}&length={length}")
_DIFF_FILE = re.compile(r"^diff --git a/(\S+) b/(\S+)$", re.M)
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", re.M)


@dataclass
class Task:
    instance_id: str
    repo: str                          # "django/django"
    base_commit: str
    problem_statement: str
    gold_files: list[str]
    gold_functions: list[str] = field(default_factory=list)   # "path::qualname"
    names_a_gold_file: bool = False    # the issue text itself points at the answer

    def to_dict(self) -> dict:
        return asdict(self)


def fetch_verified(cache: Path, opener=urllib.request.urlopen) -> list[dict]:
    """SWE-bench Verified rows, fetched once through the datasets-server JSON API."""
    cached = cache / "swebench_verified.jsonl"
    if cached.exists():
        return [json.loads(line) for line in cached.read_text(encoding="utf-8").splitlines() if line.strip()]
    cache.mkdir(parents=True, exist_ok=True)
    rows, offset = [], 0
    while True:
        url = ROWS_API.format(dataset=DATASET.replace("/", "%2F"), offset=offset, length=100)
        with opener(url, timeout=60) as response:
            page = json.loads(response.read())
        batch = [item["row"] for item in page.get("rows", [])]
        rows.extend(batch)
        offset += len(batch)
        if not batch or offset >= page.get("num_rows_total", 0):
            break
    cached.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return rows


def _sections(patch: str) -> list[tuple[str, str]]:
    """(path, text) for each file's part of a unified diff."""
    heads = list(_DIFF_FILE.finditer(patch))
    return [(head.group(2), patch[head.end():heads[i + 1].start() if i + 1 < len(heads) else len(patch)])
            for i, head in enumerate(heads)]


def gold_files(patch: str) -> list[str]:
    """Files the fix changed. New files are left out: nobody can localise those."""
    files = []
    for path, text in _sections(patch):
        header = text.split("\n@@", 1)[0]
        if "\nnew file mode" not in header and path not in files:
            files.append(path)
    return files


def changed_lines(patch: str) -> dict[str, list[tuple[int, int]]]:
    """{file: [(first, last)]} line ranges of the *old* file that each hunk covers."""
    ranges: dict[str, list[tuple[int, int]]] = {}
    sections = list(_DIFF_FILE.finditer(patch))
    for index, match in enumerate(sections):
        end = sections[index + 1].start() if index + 1 < len(sections) else len(patch)
        for hunk in _HUNK.finditer(patch, match.end(), end):
            start, length = int(hunk.group(1)), int(hunk.group(2) or 1)
            ranges.setdefault(match.group(2), []).append((start, start + max(length, 1) - 1))
    return ranges


def functions_in(source: str, spans: list[tuple[int, int]]) -> list[str]:
    """Qualified names of the innermost functions or classes overlapping *spans*."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return []
    found: list[str] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                first, last = child.lineno, getattr(child, "end_lineno", child.lineno)
                if any(not (end < first or start > last) for start, end in spans):
                    before = len(found)
                    visit(child, name + ".")
                    if len(found) == before and not isinstance(child, ast.ClassDef):
                        found.append(name)
                    elif len(found) == before:
                        found.append(name)          # a change in the class body itself
            else:
                visit(child, prefix)

    visit(tree, "")
    return found


def gold_functions(checkout: Path, patch: str) -> list[str]:
    result = []
    for path, spans in changed_lines(patch).items():
        target = checkout / path
        if path.endswith(".py") and target.is_file():
            source = target.read_text(encoding="utf-8", errors="replace")
            result.extend(f"{path}::{name}" for name in functions_in(source, spans))
    return result


def issue_names_a_file(problem: str, files: list[str]) -> bool:
    lowered = problem.lower()
    return any(path.lower() in lowered or Path(path).name.lower() in lowered for path in files)


def to_task(row: dict) -> Optional[Task]:
    files = [f for f in gold_files(row["patch"]) if not _is_test_path(f)]
    if not files:
        return None
    return Task(instance_id=row["instance_id"], repo=row["repo"], base_commit=row["base_commit"],
                problem_statement=row["problem_statement"], gold_files=files,
                names_a_gold_file=issue_names_a_file(row["problem_statement"], files))


def _is_test_path(path: str) -> bool:
    parts = Path(path).parts
    return any(part in ("tests", "test", "testing") for part in parts) or Path(path).name.startswith("test_")


def select(rows: list[dict], count: int, seed: int = 7,
           repos: Optional[list[str]] = None) -> list[Task]:
    """A seeded sample, dealt out one project at a time. Django is 46% of SWE-bench
    Verified; dealing round-robin keeps any one project from deciding the result."""
    tasks = [task for task in map(to_task, rows) if task is not None
             and (not repos or task.repo in repos)]
    rng = random.Random(seed)
    by_repo: dict[str, list[Task]] = {}
    for task in sorted(tasks, key=lambda t: t.instance_id):
        by_repo.setdefault(task.repo, []).append(task)
    for group in by_repo.values():
        rng.shuffle(group)
    chosen: list[Task] = []
    while len(chosen) < min(count, len(tasks)):
        for repo in sorted(by_repo, key=lambda r: -len(by_repo[r])):
            if by_repo[repo] and len(chosen) < count:
                chosen.append(by_repo[repo].pop())
    return sorted(chosen, key=lambda t: t.instance_id)


def git(cwd: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {result.stderr.strip()[:300]}")
    return result.stdout
