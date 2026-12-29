"""Shared fixtures: a small but realistic sample repository, indexed."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore


@pytest.fixture(autouse=True, scope="session")
def _maps_in_a_temporary_folder(tmp_path_factory):
    """Maps live in the user's data folder, settings in the user's config folder; a test
    never reads or writes the real ones. Session-wide, so fixtures of any scope see it
    before they build a map."""
    config = tmp_path_factory.mktemp("config-home")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("REPO_INSIGHT_DATA_DIR", str(tmp_path_factory.mktemp("maps-home")))
        patch.setenv("XDG_CONFIG_HOME", str(config))        # Linux, macOS
        patch.setenv("APPDATA", str(config))                # Windows
        # No test downloads a model; the ones about vectors bring their own backend.
        patch.setenv("REPO_INSIGHT_EMBED_BACKEND", "none")
        patch.setenv("HF_HUB_OFFLINE", "1")                 # and none can by accident
        patch.setenv("REPO_INSIGHT_STRICT", "1")            # a parser's mistake fails the test, not just one file
        yield

SAMPLE = {
    "app/__init__.py": "from app.models import User\n",
    "app/config.py": '''
"""Runtime configuration."""

DATABASE_URL = "sqlite:///app.db"
DEBUG = False
''',
    "app/models.py": '''
"""Domain objects."""


class User:
    """A person who can sign in."""

    def __init__(self, name: str):
        self.name = name

    def display(self) -> str:
        """Return the name shown in the UI."""
        return self.name


class AdminUser(User):
    """A user with elevated rights."""

    def display(self) -> str:
        return f"admin:{self.name}"
''',
    "app/errors.py": '''
class AuthError(Exception):
    """Raised when credentials do not check out."""
''',
    "app/db.py": '''
import json

from app import config


def connect():
    """Open a connection using the configured URL."""
    return json.loads(json.dumps({"url": config.DATABASE_URL}))


def query(sql: str) -> list:
    """Run a statement and return its rows."""
    conn = connect()
    return [conn, sql]
''',
    "app/auth.py": '''
from app import config
from app.db import query
from app.errors import AuthError
from app.models import User


def login(name: str, password: str) -> User:
    """Authenticate a user and return them."""
    if not password:
        raise AuthError("password required")
    config.DEBUG = True
    rows = query(name)
    return User(rows[1])


def logout(user: User) -> None:
    """End a session."""
    return None
''',
    "app/api.py": '''
from app.auth import login


def handler(request):
    """HTTP entry point for sign-in."""
    return login(request["name"], request["password"])
''',
    "tests/test_login.py": '''
from app.auth import login


def test_login_returns_user():
    assert login("ada", "secret")
''',
}


def write_sample(root: Path) -> Path:
    for rel, content in SAMPLE.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.lstrip("\n"), encoding="utf-8")
    return root


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    """An unindexed copy of the sample repository."""
    return write_sample(tmp_path / "sample")


@pytest.fixture
def git_repo(sample_repo: Path) -> Path:
    """The sample repository, committed to git."""
    run = lambda *args: subprocess.run(
        ["git", "-C", str(sample_repo), *args], check=True, capture_output=True)
    run("init", "-q")
    run("add", "-A")
    run("-c", "user.email=t@example.com", "-c", "user.name=Test", "commit", "-qm", "initial")
    return sample_repo


@pytest.fixture
def indexed(sample_repo: Path) -> GraphStore:
    """The sample repository, indexed, with an open store."""
    store = GraphStore.open(sample_repo)
    index_repository(sample_repo, store)
    yield store
    store.close()
