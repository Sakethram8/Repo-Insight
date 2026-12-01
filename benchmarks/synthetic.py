# benchmarks/synthetic.py
"""A generated repository of any size, shaped like real code.

Packages of modules; each module has classes with methods and free functions
that import and call across modules, with branches, loops and handlers so the
logic-flow layer has work to do. Deterministic for a given seed, so timings are
comparable run to run and no network is needed.
"""

from __future__ import annotations

import random
from pathlib import Path


def generate(root: Path, files: int = 200, functions_per_file: int = 12, seed: int = 7) -> Path:
    rng = random.Random(seed)
    packages = max(2, files // 25)
    modules = [(f"pkg{p}", f"mod{m}") for p in range(packages)
               for m in range(files // packages + 1)][:files]
    for package in {p for p, _ in modules}:
        (root / package).mkdir(parents=True, exist_ok=True)
        (root / package / "__init__.py").write_text(f'"""Package {package}."""\n', encoding="utf-8")

    for index, (package, module) in enumerate(modules):
        others = rng.sample(modules[:index] or modules[:1], k=min(4, max(1, index)))
        lines = [f'"""Module {package}.{module}: generated workload."""', ""]
        for other_package, other_module in others:
            lines.append(f"from {other_package} import {other_module} as {other_package}_{other_module}")
        lines += ["", "", "class Record:", '    """A value passed between modules."""', "",
                  "    def __init__(self, value: int):", "        self.value = value", "",
                  "    def bump(self, by: int) -> int:", "        self.value += by",
                  "        return self.value", "", ""]
        for f in range(functions_per_file):
            target_package, target_module = rng.choice(others)
            callee = f"{target_package}_{target_module}.fn{rng.randrange(functions_per_file)}"
            documented = f'    """Step {f} of {module}: combine and validate records."""\n' if f % 3 == 0 else ""
            lines.append(f"def fn{f}(record: Record, limit: int = {rng.randrange(2, 9)}) -> Record:")
            if documented:
                lines.append(documented.rstrip("\n"))
            lines += [
                "    if record is None:",
                "        raise ValueError('no record')",
                "    if record.value > limit:",
                f"        return {callee}(record, limit - 1) if limit > 0 else record",
                "    for step in range(limit):",
                "        try:",
                "            record.bump(step)",
                "        except OverflowError:",
                f"            fn{(f + 1) % functions_per_file}(record, 0)",
                "    return record", "", "",
            ]
        (root / package / f"{module}.py").write_text("\n".join(lines), encoding="utf-8")
    return root


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1])
    generate(target, files=int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    print(target)
