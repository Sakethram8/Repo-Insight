"""Where a JavaScript/TypeScript project says its bare import names point.

`import {t} from 'sentry/locale'` is not a package from npm in Sentry: a pnpm
workspace dependency (`"sentry": "workspace:@sentry-internal/app@*"`) makes
`sentry/` mean `static/app/`. Without that, the whole frontend's calls into its
own code looked like calls into an outside library. Two declarations cover most
repositories:

    tsconfig.json   compilerOptions.paths and baseUrl, following `extends` and
                    `references`; the one nearest the importing file
    workspaces      pnpm-workspace.yaml or package.json "workspaces": each package's
                    name, plus dependencies declared `workspace:`, `link:` or `file:`
    imports         package.json "imports": a package's own names for its files
                    (`#utils`, `#lib/*`), for the files under that package.json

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
from typing import Iterable, Iterator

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
    # A Vite project's tsconfig.json has no options, only the configs it is made of:
    # {"files": [], "references": [{"path": "./tsconfig.app.json"}, …]}.
    for reference in data.get("references") or []:
        path = reference.get("path") if isinstance(reference, dict) else None
        if isinstance(path, str) and not aliases:
            target = config.parent / path
            aliases += _tsconfig_aliases(repo_root, target / "tsconfig.json" if target.is_dir() else target, seen)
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
        workspaces = data.get("workspaces") if isinstance(data, dict) else None
        if isinstance(workspaces, dict):
            workspaces = workspaces.get("packages")
        if isinstance(workspaces, list):
            patterns += [w for w in workspaces if isinstance(w, str)]
    dirs: list[Path] = []
    for pattern in patterns:
        parts = [part for part in pattern.split("/") if part not in ("", ".")]
        # "." is the root itself, read anyway; "../x" and "/x" are not in this repository.
        if not parts or ".." in parts or pattern.startswith(("!", "/")):
            continue
        try:
            matches = sorted(repo_root.glob("/".join(parts)))
        except (ValueError, NotImplementedError):          # not a pattern pathlib can read: "a**"
            continue
        for match in matches:
            if match.is_dir() and (match / "package.json").is_file() and not (
                    set(match.relative_to(repo_root).parts) & _SKIP_DIRS):
                dirs.append(match)
    return dirs


_BUILT = re.compile(r"^(?:dist|build|lib|out|output|es|esm|cjs)(?:/(?:esm?|cjs|umd|types|modern|legacy|node|browser|module))*/")
_EXTENSION = re.compile(r"(?:\.d)?\.[cm]?[jt]sx?$")


def _sources(folder: str, target: str) -> list[str]:
    """Where the source of a published file may be: `./dist/esm/index.js` is built from
    src/index.ts. Only a file that exists is taken, so a wrong guess costs nothing."""
    path = "/".join(part for part in target.split("/") if part not in ("", "."))
    inner = _BUILT.sub("", path)
    found = [path] + ([f"src/{inner}", inner] if inner != path else [])
    found += [_EXTENSION.sub("", one) for one in found if _EXTENSION.search(one)]
    return list(dict.fromkeys("/".join(part for part in (folder, one) if part) for one in found))


def _targets(value) -> list[str]:
    """Every file an `exports` value names, under whichever condition ("import", "types", …)."""
    if isinstance(value, str):
        return [value]
    parts = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return [target for part in parts for target in _targets(part)]


def _entry_points(name: str, folder: str, manifest: dict) -> list[Alias]:
    """What `import … from "name"` and `"name/sub"` open: package.json's `exports`, or its
    `main` and the like, else the folder's or its src/'s index."""
    exports = manifest.get("exports")
    if not isinstance(exports, dict) or not any(key.startswith(".") for key in exports):
        exports = {".": exports}
    main = [manifest.get(key) for key in ("source", "module", "main", "types", "typings")]
    inside = [one for one in (folder, "/".join(p for p in (folder, "src") if p)) if one]
    aliases: list[Alias] = []
    for sub, value in exports.items():
        targets = _targets(value) + ([one for one in main if isinstance(one, str)] if sub == "." else [])
        if "*" in sub:                                     # "./*": "./dist/*.js"
            before = [target.split("*", 1)[0] for target in targets if "*" in target]
            dirs = [one.rstrip("/") for target in before for one in _sources(folder, target)]
            if sub.split("*", 1)[0].endswith("/") and dirs:
                aliases.append((name + sub[1:].split("*", 1)[0], list(dict.fromkeys(dirs)) + inside))
        elif sub.startswith("."):
            files = [one for target in targets if "*" not in target for one in _sources(folder, target)]
            aliases.append((name + sub[1:], list(dict.fromkeys(files)) + (inside if sub == "." else [])))
    return [alias for alias in aliases if alias[1]]


def _own_names(repo_root: Path, folder: str) -> list[Alias]:
    """package.json's `imports`: names starting with "#" that only this package's files use."""
    names = read_jsonc(repo_root / folder / "package.json").get("imports")
    aliases: list[Alias] = []
    for name, value in names.items() if isinstance(names, dict) else ():
        targets = [target for target in _targets(value) if target.startswith("./")]        # else another package
        if not name.startswith("#"):
            continue
        if "*" in name:                                    # "#lib/*": "./src/lib/*.js"
            before = [target.split("*", 1)[0] for target in targets if "*" in target]
            dirs = [one.rstrip("/") for target in before for one in _sources(folder, target)]
            if name.split("*", 1)[0].endswith("/") and dirs:
                aliases.append((name.split("*", 1)[0], list(dict.fromkeys(dirs))))
        else:
            files = [one for target in targets if "*" not in target for one in _sources(folder, target)]
            if files:
                aliases.append((name, list(dict.fromkeys(files))))
    return aliases


def _package_aliases(repo_root: Path) -> list[Alias]:
    packages: dict[str, str] = {}                     # package name → repo-relative folder
    manifests = [repo_root / "package.json"] + [d / "package.json" for d in _workspace_dirs(repo_root)]
    loaded = []
    for manifest in manifests:
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        loaded.append((manifest, data))
        if isinstance(data.get("name"), str) and manifest.parent != repo_root:
            packages[data["name"]] = _relative(repo_root, manifest.parent)
    aliases: list[Alias] = []
    for manifest, data in loaded:
        if isinstance(data.get("name"), str):
            folder = "" if manifest.parent == repo_root else _relative(repo_root, manifest.parent)
            aliases += _entry_points(data["name"], folder, data)
    for manifest, data in loaded:
        for table in ("dependencies", "devDependencies", "peerDependencies"):
            listed = data.get(table)
            for name, spec in listed.items() if isinstance(listed, dict) else ():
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
        if not name.endswith("/"):
            aliases.append((f"{name}/", [one for one in dirs if not _EXTENSION.search(one)]))
    aliases += _own_names(repo_root, "")
    unique: dict[str, list[str]] = {}
    for prefix, dirs in aliases:
        unique.setdefault(prefix, [d for d in dirs if d is not None])
    return sorted(unique.items(), key=lambda item: -len(item[0]))


class ProjectAliases:
    """The aliases of a repository, by importing file: a frontend in web/ has its own
    tsconfig.json, and its `@/lib/api` is web/src/lib/api."""

    def __init__(self, repo_root: str | Path, paths: Iterable[str]):
        self.root, self.shared = Path(repo_root), js_aliases(repo_root)
        self.folders = {""}
        for path in paths:
            folder = path.rpartition("/")[0]
            while folder and folder not in self.folders:
                self.folders.add(folder)
                folder = folder.rpartition("/")[0]
        self._own: dict[str, list[Alias]] = {}

    def _of(self, folder: str) -> list[Alias]:
        found = self._own.get(folder)
        if found is None:
            found = []
            for name in ("tsconfig.json", "jsconfig.json"):
                if folder and not found:
                    found = _tsconfig_aliases(self.root, self.root / folder / name, set())
            if folder:
                found = found + _own_names(self.root, folder)
            found = self._own[folder] = sorted(found, key=lambda item: -len(item[0]))
        return found

    def candidates(self, specifier: str, importer: str) -> Iterator[str]:
        """Repo-relative paths *specifier* may stand for in the file *importer*, likeliest first."""
        folder, above = importer.rpartition("/")[0], []
        while folder:
            above.append(folder)
            yield from apply_alias(specifier, self._of(folder))
            folder = folder.rpartition("/")[0]
        yield from apply_alias(specifier, self.shared)
        # Declared in vite.config.ts or webpack's alone: `@/x` and `~/x` are x in the
        # project's src/ (or app/) nearly always. Only a file that exists is taken.
        if specifier.startswith(("@/", "~/")):
            for folder in [*above, ""]:
                for source in ("src/", "app/", ""):
                    yield f"{folder}/{source}{specifier[2:]}".lstrip("/")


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
