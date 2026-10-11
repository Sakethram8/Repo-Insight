"""Layered configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from repo_insight.config import (
    ConfigError, load_config, project_config_path, set_value, user_config_path,
)


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path


def test_defaults_apply_with_no_files(home, tmp_path):
    config = load_config(tmp_path, environ={}, home=home)
    assert config.get("agents.scope") is None
    assert config.get("agents") == {}
    assert config.files == []


def test_project_overrides_user_and_environment_overrides_both(home, tmp_path):
    repo = tmp_path / "repo"
    set_value(user_config_path({}, home), "agents.scope", "user")
    set_value(user_config_path({}, home), "embeddings.backend", "fastembed")
    set_value(project_config_path(repo), "embeddings.backend", "none")

    config = load_config(repo, environ={}, home=home)
    assert config.get("agents.scope") == "user"
    assert config.get("embeddings.backend") == "none"
    assert len(config.files) == 2

    config = load_config(repo, environ={"REPO_INSIGHT_AGENT_SCOPE": "project"}, home=home)
    assert config.get("agents.scope") == "project"


def test_user_config_location_follows_the_platform(home):
    assert user_config_path({}, home, "linux") == home / ".config/repo-insight/config.toml"
    assert user_config_path({"XDG_CONFIG_HOME": "/x"}, home, "linux") == Path("/x/repo-insight/config.toml")
    assert user_config_path({"APPDATA": "/a"}, home, "win32") == Path("/a/repo-insight/config.toml")


def test_set_value_keeps_comments(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("# mine\n[agents]\nscope = \"user\"  # why\n")
    set_value(path, "summaries.mode", "local")
    text = path.read_text()
    assert "# mine" in text and "# why" in text
    assert load_config(None, environ={"XDG_CONFIG_HOME": str(tmp_path / "none")},
                       home=tmp_path).get("summaries.mode") is None


@pytest.mark.parametrize("key", ["summaries.api.key", "summaries.api.api_key", "remote.token"])
def test_secrets_are_refused(tmp_path, key):
    with pytest.raises(ConfigError, match="environment"):
        set_value(tmp_path / "config.toml", key, "sk-123")


def test_a_broken_file_names_itself(home, tmp_path):
    path = project_config_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("agents = [\n")
    with pytest.raises(ConfigError, match="config.toml"):
        load_config(tmp_path, environ={}, home=home)
