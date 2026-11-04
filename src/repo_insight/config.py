# config.py
"""Layered configuration.

    flags  >  environment  >  <repo>/.repo-insight/config.toml  >  user file  >  defaults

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

import tomlkit

CONFIG_FILENAME = "config.toml"

DEFAULTS: dict[str, Any] = {
    "agents": {},           # scope = "project" | "user"; unset means each agent's own default
}

# Environment variables that override a config key.
ENVIRONMENT: dict[str, str] = {
    "REPO_INSIGHT_AGENT_SCOPE": "agents.scope",
    "REPO_INSIGHT_EMBED_BACKEND": "embeddings.backend",
    "REPO_INSIGHT_SUMMARY_MODEL": "summaries.api.model",
    "REPO_INSIGHT_TOOLS": "server.tools",     # lean (default) | full
}

_SECRET_KEY = re.compile(r"(^|[._])(api_?key|key|token|secret|password)$", re.I)


class ConfigError(Exception):
    pass


@dataclass
class Config:
    data: dict[str, Any] = field(default_factory=dict)
    files: list[Path] = field(default_factory=list)      # the files that were read, lowest first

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
    return Path(repo_root) / ".repo-insight" / CONFIG_FILENAME


def load_config(repo_root: Optional[str | Path] = None, *,
                environ: Optional[Mapping[str, str]] = None,
                home: Optional[Path] = None) -> Config:
    environ = os.environ if environ is None else environ
    config = Config(data=copy.deepcopy(DEFAULTS))

    paths = [user_config_path(environ, home)]
    if repo_root is not None:
        paths.append(project_config_path(repo_root))
    for path in paths:
        if path.exists():
            _merge(config.data, _read(path))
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
    doc = tomlkit.parse(path.read_text()) if path.exists() else tomlkit.document()
    *parents, leaf = dotted.split(".")
    node: Any = doc
    for part in parents:
        if part not in node:
            node[part] = tomlkit.table()
        node = node[part]
        if not isinstance(node, Mapping):
            raise ConfigError(f"'{part}' in {path} is not a table")
    node[leaf] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomlkit.dumps(doc))


def _read(path: Path) -> dict[str, Any]:
    try:
        return tomlkit.parse(path.read_text()).unwrap()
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
           "user_config_path", "project_config_path", "DEFAULTS", "ENVIRONMENT"]
