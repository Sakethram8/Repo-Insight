# agents/__init__.py
"""Registering the MCP server with coding agents.

    from repo_insight.agents import connectors, get_connector, ServerSpec

    for connector in connectors():
        if connector.detect().installed:
            connector.install(ServerSpec.local(), connector.default_scope, repo_root)

Adding an agent means one small class: where its config lives, which key holds
servers, and whether it starts servers inside the project. See editors.py.
"""

from __future__ import annotations

from typing import Optional

from .base import (
    BACKUP_SUFFIX, PROJECT, SERVER_NAME, USER, Connector, Detection, FileConnector, Host,
    JsonServers, Outcome, ServerSpec, TomlServers, Unwritable,
)
from .claude_code import ClaudeCode
from .codex import Codex
from .editors import Cursor, Gemini, VSCode, Windsurf
from .opencode import OpenCode

CONNECTOR_CLASSES: tuple[type[Connector], ...] = (ClaudeCode, Codex, Cursor, VSCode, Gemini, Windsurf, OpenCode)


def connectors(host: Optional[Host] = None) -> list[Connector]:
    host = host or Host.current()
    return [cls(host) for cls in CONNECTOR_CLASSES]


def get_connector(name: str, host: Optional[Host] = None) -> Connector:
    key = name.lower()
    for cls in CONNECTOR_CLASSES:
        if key == cls.id or key in cls.aliases:
            return cls(host or Host.current())
    known = ", ".join(cls.id for cls in CONNECTOR_CLASSES)
    raise KeyError(f"unknown agent '{name}' (known: {known})")


def generic_snippets(spec: ServerSpec) -> dict[str, str]:
    """Config for any other MCP client, in the two shapes nearly all of them use."""
    entry = spec.entry()
    return {
        "json": JsonServers("mcpServers").snippet(spec.name, entry),
        "toml": TomlServers("mcp_servers").snippet(spec.name, entry),
    }


__all__ = [
    "connectors", "get_connector", "generic_snippets", "CONNECTOR_CLASSES",
    "Connector", "FileConnector", "Host", "ServerSpec", "Detection", "Outcome",
    "ClaudeCode", "Codex", "Cursor", "VSCode", "Gemini", "Windsurf", "OpenCode",
    "JsonServers", "TomlServers", "Unwritable",
    "PROJECT", "USER", "SERVER_NAME", "BACKUP_SUFFIX",
]
