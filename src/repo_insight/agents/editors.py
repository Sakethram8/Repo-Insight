# agents/editors.py
"""Cursor, VS Code, Gemini CLI and Windsurf — agents configured by one JSON file.

Each differs only in where the file lives, the key servers sit under, and
whether it starts servers inside the project.
"""

from __future__ import annotations

from pathlib import Path

from .base import PROJECT, USER, FileConnector, JsonServers, ServerSpec


class Cursor(FileConnector):
    id = "cursor"
    display_name = "Cursor"
    scopes = (PROJECT, USER)
    binaries = ("cursor",)
    home_markers = (".cursor",)
    format = JsonServers("mcpServers")
    launches_in_project_dir = False

    def config_path(self, scope: str, repo_root: Path) -> Path:
        base = repo_root if scope == PROJECT else self.host.home
        return base / ".cursor" / "mcp.json"

    def render(self, spec: ServerSpec, scope: str) -> dict:
        return spec.entry(type="stdio")


class VSCode(FileConnector):
    id = "vscode"
    display_name = "VS Code"
    aliases = ("code", "copilot")
    scopes = (PROJECT, USER)
    binaries = ("code",)
    format = JsonServers("servers")
    launches_in_project_dir = False

    @property
    def user_dir(self) -> Path:
        if self.host.platform == "darwin":
            return self.host.home / "Library" / "Application Support" / "Code" / "User"
        if self.host.platform.startswith("win"):
            appdata = self.host.environ.get("APPDATA")
            return (Path(appdata) if appdata else self.host.home / "AppData" / "Roaming") / "Code" / "User"
        config = self.host.environ.get("XDG_CONFIG_HOME")
        return (Path(config) if config else self.host.home / ".config") / "Code" / "User"

    def detect(self):
        found = super().detect()
        if not found.installed and self.user_dir.exists():
            found.installed, found.evidence = True, str(self.user_dir)
        return found

    def config_path(self, scope: str, repo_root: Path) -> Path:
        if scope == PROJECT:
            return repo_root / ".vscode" / "mcp.json"
        return self.user_dir / "mcp.json"

    def spec_for(self, spec: ServerSpec, scope: str, repo_root: Path) -> tuple[ServerSpec, list[str]]:
        # VS Code expands ${workspaceFolder} itself, so a project entry
        # follows the checkout instead of naming this machine's path.
        if scope == PROJECT:
            return spec.pinned("${workspaceFolder}"), []
        return super().spec_for(spec, scope, repo_root)

    def render(self, spec: ServerSpec, scope: str) -> dict:
        return spec.entry(type="stdio")


class Gemini(FileConnector):
    id = "gemini"
    display_name = "Gemini CLI"
    scopes = (PROJECT, USER)
    binaries = ("gemini",)
    home_markers = (".gemini",)
    format = JsonServers("mcpServers")

    def config_path(self, scope: str, repo_root: Path) -> Path:
        base = repo_root if scope == PROJECT else self.host.home
        return base / ".gemini" / "settings.json"


class Windsurf(FileConnector):
    id = "windsurf"
    display_name = "Windsurf"
    scopes = (USER,)
    binaries = ("windsurf",)
    home_markers = (".codeium/windsurf",)
    format = JsonServers("mcpServers")
    launches_in_project_dir = False

    def config_path(self, scope: str, repo_root: Path) -> Path:
        return self.host.home / ".codeium" / "windsurf" / "mcp_config.json"
