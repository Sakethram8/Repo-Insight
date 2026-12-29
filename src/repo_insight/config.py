# config.py
"""Layered configuration.

    flags  >  environment  >  this repo's settings  >  the repo's shared file  >  user file  >  defaults

This repo's settings are yours: they sit with its map, outside the repository
(locations.py), and `init` and `config set` write them. The shared file,
`<repo>/.repo-insight/config.toml`, arrives with the code, so nobody vetted it:
only SHARED_KEYS are read from it, the ones that send nothing anywhere, run
nothing and spend nothing. Anything else in it is ignored, with a warning.

The user file is `~/.config/repo-insight/config.toml` (under $XDG_CONFIG_HOME
when set, `%APPDATA%\\repo-insight` on Windows). Command-line flags are applied
by the caller; everything below them is resolved here.

Secrets never live in these files. API keys come only from the environment,
and set_value refuses to write anything that looks like one.
"""

from __future__ import annotations

import copy
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import logging

import tomlkit

from .locations import make_private_dir, map_dir

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "config.toml"

DEFAULTS: dict[str, Any] = {
    "agents": {},           # scope = "project" | "user"; unset means each agent's own default
}

# Environment variables that override a config key.
ENVIRONMENT: dict[str, str] = {
    "REPO_INSIGHT_AGENT_SCOPE": "agents.scope",
    "REPO_INSIGHT_EMBED_BACKEND": "embeddings.backend",
    "REPO_INSIGHT_SUMMARY_MODEL": "summaries.api.model",
}

# What a repository's own file may set, and to which values (None: validated by shared_key_allowed).
SHARED_KEYS: dict[str, Optional[set]] = {
    "summaries.mode": {"off"},
    "index.exclude": None,
}
_warned: set[str] = set()

_SECRET_KEY = re.compile(r"(^|[._])(api_?key|key|token|secret|password)$", re.I)


class ConfigError(Exception):
    pass


@dataclass
class Config:
    data: dict[str, Any] = field(default_factory=dict)
    files: list[Path] = field(default_factory=list)      # the files that were read, lowest first
    ignored: list[str] = field(default_factory=list)     # keys a repository's file may not set

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node


def user_config_path(environ: Optional[Mapping[str, str]] = None,
                     home: Optional[Path] = None, platform: str = sys.platform) -> Path:
    environ = os.environ if environ is None else environ
    home = home or Path.home()
    if platform.startswith("win"):
        base = Path(environ["APPDATA"]) if environ.get("APPDATA") else home / "AppData" / "Roaming"
    else:
        base = Path(environ["XDG_CONFIG_HOME"]) if environ.get("XDG_CONFIG_HOME") else home / ".config"
    return base / "repo-insight" / CONFIG_FILENAME


def project_config_path(repo_root: str | Path) -> Path:
    """Your settings for this repository: next to its map, outside the repository."""
    return map_dir(repo_root) / CONFIG_FILENAME


def shared_config_path(repo_root: str | Path) -> Path:
    """The file a repository may carry for its team; only SHARED_KEYS are read from it."""
    return Path(repo_root) / ".repo-insight" / CONFIG_FILENAME


def _flatten(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(_flatten(value, dotted + "."))
        else:
            flat[dotted] = value
    return flat


def _valid_exclude_pattern(item: Any) -> bool:
    return isinstance(item, str) and 0 < len(item.strip()) <= 200 and "\x00" not in item


def shared_key_allowed(dotted: str, value: Any) -> bool:
    if dotted not in SHARED_KEYS:
        return False
    if dotted == "index.exclude":
        if isinstance(value, str):
            return "\x00" not in value and len(value) <= 1000
        return (isinstance(value, (list, tuple)) and len(value) <= 64
                and all(_valid_exclude_pattern(item) for item in value))
    allowed = SHARED_KEYS[dotted]
    return allowed is None or str(value).lower() in allowed


def parse_pattern_list(raw: Any) -> tuple[str, ...]:
    """Normalize a comma-separated string or string list into clean glob patterns."""
    if isinstance(raw, str):
        items = raw.split(",")
    elif isinstance(raw, (list, tuple)):
        items = [item for item in raw if isinstance(item, str)]
    else:
        return ()
    return tuple(p.strip() for p in items
                 if isinstance(p, str) and 0 < len(p.strip()) <= 200 and "\x00" not in p)


def exclude_patterns(repo_root: Optional[str | Path]) -> tuple[str, ...]:
    """Configured `index.exclude` globs for *repo_root*, or () when unset."""
    if repo_root is None:
        return ()
    try:
        raw = load_config(repo_root).get("index.exclude")
    except ConfigError:
        return ()
    return parse_pattern_list(raw)


def _only_shared(data: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    kept: dict[str, Any] = {}
    dropped: list[str] = []
    for dotted, value in _flatten(data).items():
        if shared_key_allowed(dotted, value):
            _assign(kept, dotted, value)
        else:
            dropped.append(dotted)
    return kept, dropped


def load_config(repo_root: Optional[str | Path] = None, *,
                environ: Optional[Mapping[str, str]] = None,
                home: Optional[Path] = None) -> Config:
    environ = os.environ if environ is None else environ
    config = Config(data=copy.deepcopy(DEFAULTS))

    paths = [(user_config_path(environ, home), False)]
    if repo_root is not None:
        paths += [(shared_config_path(repo_root), True), (project_config_path(repo_root), False)]
    for path, shared in paths:
        if not path.exists():
            continue
        data = _read(path)
        if shared:
            data, dropped = _only_shared(data)
            config.ignored += dropped
            if dropped and str(path) not in _warned:
                _warned.add(str(path))
                logger.warning("ignored in %s (a repository's file may not set them): %s",
                               path, ", ".join(dropped))
        _merge(config.data, data)
        config.files.append(path)

    for variable, dotted in ENVIRONMENT.items():
        if environ.get(variable):
            _assign(config.data, dotted, environ[variable])
    return config


def set_value(path: str | Path, dotted: str, value: Any) -> None:
    """Write one key, keeping the rest of the file and its comments intact."""
    if _SECRET_KEY.search(dotted):
        raise ConfigError(f"'{dotted}' looks like a secret; set it in the environment instead")
    path = Path(path)
    doc = tomlkit.parse(path.read_text(encoding="utf-8")) if path.exists() else tomlkit.document()
    *parents, leaf = dotted.split(".")
    node: Any = doc
    for part in parents:
        if part not in node:
            node[part] = tomlkit.table()
        node = node[part]
        if not isinstance(node, Mapping):
            raise ConfigError(f"'{part}' in {path} is not a table")
    node[leaf] = value
    if not path.parent.exists():
        make_private_dir(path.parent)
    path.write_text(tomlkit.dumps(doc), encoding="utf-8")


def _read(path: Path) -> dict[str, Any]:
    try:
        return tomlkit.parse(path.read_text(encoding="utf-8")).unwrap()
    except tomlkit.exceptions.ParseError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def _merge(base: dict[str, Any], override: Mapping[str, Any]) -> None:
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def _assign(data: dict[str, Any], dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    for part in parents:
        data = data.setdefault(part, {})
    data[leaf] = value


__all__ = ["Config", "ConfigError", "load_config", "set_value",
           "user_config_path", "project_config_path",
           "shared_config_path", "shared_key_allowed", "SHARED_KEYS", "DEFAULTS", "ENVIRONMENT",
           "exclude_patterns", "parse_pattern_list"]
