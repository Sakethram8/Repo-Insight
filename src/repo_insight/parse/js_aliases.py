"""Where a JavaScript/TypeScript project says its bare import names point.

`import {t} from 'sentry/locale'` is not a package from npm in Sentry: a pnpm
workspace dependency (`"sentry": "workspace:@sentry-internal/app@*"`) makes
`sentry/` mean `static/app/`. Without that, the whole frontend's calls into its
own code looked like calls into an outside library. Two declarations cover most
repositories:

    tsconfig.json   compilerOptions.paths and baseUrl, following `extends`
    workspaces      pnpm-workspace.yaml or package.json "workspaces": each package's
                    name, plus dependencies declared `workspace:`, `link:` or `file:`

The result is a list of (specifier prefix, [repo-relative directories]), longest
prefix first. A prefix ending in "/" replaces that much of the specifier; one
without matches the whole specifier (a package imported by its bare name).
Nothing here reads node_modules or runs any code.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path, PurePosixPath

logger = logging.getLogger(__name__)

Alias = tuple[str, list[str]]
_SKIP_DIRS = {"node_modules", ".git", "dist", "build", ".next"}


def read_jsonc(path: Path) -> dict:
    """JSON with comments and trailing commas (tsconfig.json). Comments are removed
    only outside strings: `"$schema": "http://…"` keeps its slashes."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    out, i, n, in_string = [], 0, len(text), False
    while i < n:
        char = text[i]
        if in_string:
            out.append(char)
            if char == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if char == '"':
                in_string = False
            i += 1
        elif char == '"':
            in_string = True
            out.append(char)
            i += 1
        elif text.startswith("//", i):
            end = text.find("\n", i)
            i = n if end < 0 else end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
        else:
            out.append(char)
            i += 1
    cleaned = re.sub(r",(\s*[}\]])", r"\1", "".join(out))
    try:
        data = json.loads(cleaned)
    except ValueError:
        logger.debug("could not read %s", path)
        return {}
    return data if isinstance(data, dict) else {}


def _relative(repo_root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve())).replace("\\", "/").strip("/")
    except ValueError:
        return ""


def _tsconfig_aliases(repo_root: Path, config: Path, seen: set[Path]) -> list[Alias]:
    """`paths` (and `baseUrl`) from *config* and what it extends; the nearest wins."""
    config = config.resolve()
    if config in seen or not config.is_file():
        return []
    seen.add(config)
    data = read_jsonc(config)
    aliases: list[Alias] = []
    options = data.get("compilerOptions") or {}
    base = (config.parent / options["baseUrl"]) if isinstance(options.get("baseUrl"), str) else config.parent
    for pattern, targets in (options.get("paths") or {}).items():
        if not isinstance(targets, list):
            continue
        dirs = []
        for target in targets:
            if isinstance(target, str):
                relative = _relative(repo_root, base / target.replace("*", "").rstrip("/") or base)
                dirs.append(relative)
        prefix = pattern.replace("*", "")
        if dirs:
            aliases.append((prefix if pattern.endswith("*") else pattern, dirs))
    if isinstance(options.get("baseUrl"), str):
        aliases.append(("", [_relative(repo_root, base)]))     # bare names under baseUrl
    extends = data.get("extends")
    for parent in ([extends] if isinstance(extends, str) else extends or []):
        if isinstance(parent, str) and parent.startswith("."):
            target = config.parent / parent
            if not target.suffix:
                target = target.with_suffix(".json")
            aliases += _tsconfig_aliases(repo_root, target, seen)
    return aliases


def _workspace_dirs(repo_root: Path) -> list[Path]:
    """Package folders the workspace declares (pnpm-workspace.yaml or package.json)."""
    patterns: list[str] = []
    pnpm = repo_root / "pnpm-workspace.yaml"
    if pnpm.is_file():
        inside = False
        for line in pnpm.read_text(encoding="utf-8", errors="replace").splitlines():
            if re.match(r"^packages\s*:", line):
                inside = True
                continue
            if inside:
                item = re.match(r"^\s*-\s*['\"]?([^'\"#]+?)['\"]?\s*(#.*)?$", line)
                if item:
                    patterns.append(item.group(1).strip())
                elif line.strip() and not line.startswith((" ", "\t")):
                    inside = False
    root_package = repo_root / "package.json"
    if root_package.is_file():
        try:
            data = json.loads(root_package.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
        workspaces = data.get("workspaces")
        if isinstance(workspaces, dict):
            workspaces = workspaces.get("packages")
        if isinstance(workspaces, list):
            patterns += [w for w in workspaces if isinstance(w, str)]
    dirs: list[Path] = []
    for pattern in patterns:
        if pattern.startswith("!"):
            continue
        for match in sorted(repo_root.glob(pattern.rstrip("/"))):
            if match.is_dir() and (match / "package.json").is_file() and not (
                    set(match.relative_to(repo_root).parts) & _SKIP_DIRS):
                dirs.append(match)
    return dirs


def _package_aliases(repo_root: Path) -> list[Alias]:
    packages: dict[str, str] = {}                     # package name → repo-relative folder
    manifests = [repo_root / "package.json"] + [d / "package.json" for d in _workspace_dirs(repo_root)]
    loaded = []
    for manifest in manifests:
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        loaded.append((manifest, data))
        if isinstance(data.get("name"), str) and manifest.parent != repo_root:
            packages[data["name"]] = _relative(repo_root, manifest.parent)
    aliases: list[Alias] = [(name, [folder]) for name, folder in packages.items()]
    for manifest, data in loaded:
        for table in ("dependencies", "devDependencies", "peerDependencies"):
            for name, spec in (data.get(table) or {}).items():
                if not isinstance(spec, str):
                    continue
                if spec.startswith("workspace:"):
                    # "workspace:*" (same name) or "workspace:@scope/pkg@*" (an alias)
                    target = spec[len("workspace:"):]
                    target_name = target.rsplit("@", 1)[0] if target.count("@") > (1 if target.startswith("@") else 0) else target
                    folder = packages.get(target_name) or packages.get(name)
                    if folder is not None:
                        aliases.append((name, [folder]))
                elif spec.startswith(("link:", "file:")):
                    folder = _relative(repo_root, manifest.parent / spec.split(":", 1)[1])
                    if folder:
                        aliases.append((name, [folder]))
    return aliases


def js_aliases(repo_root: str | Path) -> list[Alias]:
    """Every alias the project declares, longest prefix first."""
    repo_root = Path(repo_root)
    aliases = _tsconfig_aliases(repo_root, repo_root / "tsconfig.json", set())
    for name, dirs in _package_aliases(repo_root):
        # A package name works both bare ("sentry") and as a prefix ("sentry/locale").
        aliases.append((name, dirs))
        aliases.append((f"{name}/", dirs))
    unique: dict[str, list[str]] = {}
    for prefix, dirs in aliases:
        unique.setdefault(prefix, [d for d in dirs if d is not None])
    return sorted(unique.items(), key=lambda item: -len(item[0]))


def apply_alias(specifier: str, aliases: list[Alias]) -> list[str]:
    """Repo-relative paths *specifier* may stand for, most likely first."""
    candidates = []
    for prefix, dirs in aliases:
        if prefix.endswith("/") and specifier.startswith(prefix):
            rest = specifier[len(prefix):]
        elif prefix == specifier:
            rest = ""
        elif prefix == "" and not specifier.startswith((".", "/")):
            rest = specifier                          # baseUrl: everything else
        else:
            continue
        for folder in dirs:
            candidates.append(str(PurePosixPath(folder) / rest).strip("/") if rest else folder)
        if prefix:
            break                                     # the longest matching prefix decides
    return candidates
