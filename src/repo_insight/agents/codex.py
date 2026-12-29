# agents/codex.py
"""OpenAI Codex CLI: `[mcp_servers.<name>]` tables in `config.toml`.

User scope is `$CODEX_HOME/config.toml` (default `~/.codex`). Project scope is
`.codex/config.toml`, which Codex only loads for projects the user has trusted.
"""

from __future__ import annotations

from pathlib import Path

from .base import PROJECT, USER, FileConnector, Outcome, ServerSpec, TomlServers


class Codex(FileConnector):
    id = "codex"
    display_name = "Codex"
    scopes = (PROJECT, USER)
    binaries = ("codex",)
    home_markers = (".codex",)
    format = TomlServers("mcp_servers")

    def config_path(self, scope: str, repo_root: Path) -> Path:
        if scope == PROJECT:
            return repo_root / ".codex" / "config.toml"
        codex_home = self.host.environ.get("CODEX_HOME")
        return (Path(codex_home) if codex_home else self.host.home / ".codex") / "config.toml"

    def install(self, spec: ServerSpec, scope: str, repo_root: Path,
                dry_run: bool = False, hooks: bool = False, briefing: bool = True) -> Outcome:
        outcome = super().install(spec, scope, repo_root, dry_run, hooks)
        if scope == PROJECT and outcome.ok:
            outcome.notes.append("Codex reads .codex/config.toml only in trusted projects")
        return outcome
