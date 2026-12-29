"""Imports through folders that are not packages. Dropped, they cost a map nearly every link
between files: 94-98% of the internal imports of 3 in 19 repositories created in 2026."""
from __future__ import annotations

import pytest

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from tests.test_hierarchy import write

PROJECT = "[project]\nname = 'x'\n"


def links(root, rebuild=False):
    index_repository(root, rebuild=rebuild)
    with GraphStore.open(root) as store:
        return {(r["src"], r["dst"]) for r in store.conn.execute(
            "SELECT src, dst FROM edges WHERE kind = 'CALLS' AND external = 0")}


MONOREPO = {                       # `repowise` is split over two projects and has no __init__.py
    "packages/cli/pyproject.toml": PROJECT,
    "packages/cli/src/repowise/cli/__init__.py": "",
    "packages/cli/src/repowise/cli/main.py":
        "from repowise.core.store import save\nfrom repowise.cli import ui\n\n\ndef run():\n    ui.show()\n    return save()\n",
    "packages/cli/src/repowise/cli/ui.py": "def show():\n    return 1\n",
    "packages/core/pyproject.toml": PROJECT,
    "packages/core/src/repowise/core/__init__.py": "",
    "packages/core/src/repowise/core/store.py": "def save():\n    return 1\n",
    "tests/test_main.py": "from repowise.cli.main import run\n\n\ndef test_run():\n    assert run()\n",
}


def test_a_namespace_package_over_two_projects(tmp_path):
    found = links(write(tmp_path, MONOREPO))
    assert {("cli.main.run", "core.store.save"), ("cli.main.run", "cli.ui.show"),
            ("tests.test_main.test_run", "cli.main.run")} <= found


def test_a_src_folder_with_an_init_file(tmp_path):
    found = links(write(tmp_path, {
        "src/__init__.py": "", "src/app/__init__.py": "", "src/app/core.py": "def go():\n    return 1\n",
        "tests/test_core.py": "from app.core import go\n\n\ndef test_go():\n    assert go()\n"}))
    assert ("tests.test_core.test_go", "src.app.core.go") in found


def test_a_script_and_its_helpers(tmp_path):
    found = links(write(tmp_path, {
        "tools/run.py": "from helpers.text import clean\nimport shared as s\n\n\ndef main():\n    s.log()\n    return clean()\n",
        "tools/shared.py": "def log():\n    return 1\n", "tools/helpers/text.py": "def clean():\n    return 1\n"}))
    assert {("tools.run.main", "tools.helpers.text.clean"), ("tools.run.main", "tools.shared.log")} <= found


def test_an_installed_library_is_not_a_folder_that_shares_its_name(tmp_path):
    files = {"pyproject.toml": PROJECT, "app/__init__.py": "", "app/mcp/__init__.py": "",
             "app/mcp/types.py": "def Tool():\n    return 1\n",
             "app/server.py": "from mcp.types import Tool\n\n\ndef serve():\n    return Tool()\n",
             "examples/redis/client.py": "def Redis():\n    return 1\n",
             "examples/redis/demo.py": "from redis.client import Redis\n\n\ndef demo():\n    return Redis()\n",
             "scripts/json.py": "def dumps():\n    return 1\n",
             "scripts/show.py": "from json import dumps\n\n\ndef show():\n    return dumps()\n"}
    found = links(write(tmp_path, files))
    assert not found & {("app.server.serve", "app.mcp.types.Tool"), ("examples.redis.demo.demo", "examples.redis.client.Redis"),
                        ("scripts.show.show", "scripts.json.dumps")}


def test_two_places_it_could_be_is_no_link_unless_one_is_nearer(tmp_path):
    files = {f"{project}/{name}": text for project in ("one", "two") for name, text in {
        "pyproject.toml": PROJECT, "ns/tool/__init__.py": "", "ns/tool/run.py": "def go():\n    return 1\n",
        "ns/tool/cli.py": "from ns.tool.run import go\n\n\ndef main():\n    return go()\n"}.items()}
    files["checks/test_it.py"] = "from ns.tool.run import go\n\n\ndef test_it():\n    assert go()\n"
    index_repository(write(tmp_path, files))
    with GraphStore.open(tmp_path) as store:
        found = {(r["file_path"], r["external"]) for r in store.conn.execute(
            "SELECT file_path, external FROM edges WHERE kind = 'CALLS' AND dst LIKE '%.go'")}
    assert ("checks/test_it.py", 1) in found and ("checks/test_it.py", 0) not in found


@pytest.mark.parametrize("change", [
    {"packages/core/src/repowise/core/store.py": None},                                     # its target goes
    {"packages/core/src/repowise/core/extra.py": "def more():\n    return 1\n"},
    {"packages/other/src/repowise/core/store.py": "def save():\n    return 2\n", "packages/other/src/repowise/core/__init__.py": ""},
    {"packages/cli/src/repowise/__init__.py": ""},                                          # a package after all
])
def test_an_update_gives_the_map_a_fresh_build_gives(tmp_path, change):
    root = write(tmp_path, MONOREPO)
    first = links(root)
    for name, text in change.items():
        (root / name).unlink() if text is None else write(root, {name: text})
    updated = links(root)
    assert updated == links(root, rebuild=True)
    for name in change:                                    # and back again
        (root / name).unlink(missing_ok=True)
    write(root, {name: text for name, text in MONOREPO.items() if name in change})
    assert links(root) == first


SERVICES = {f"services/{name}/{path}": text for name in ("billing", "mail") for path, text in {
    "app/__init__.py": "", "app/db.py": f"def connect():\n    return {name!r}\n",
    "app/main.py": "from app.db import connect\nfrom .db import connect as again\n\n\ndef serve():\n    again()\n    return connect()\n",
    "tests/__init__.py": "", "tests/test_main.py": "from app.main import serve\n\n\ndef test_serve():\n    assert serve()\n",
}.items()}


def test_two_services_with_the_same_package_name_are_both_in_the_map(tmp_path):
    found = links(write(tmp_path, SERVICES))
    with GraphStore.open(tmp_path) as store:
        files = {r["file_path"]: r["id"] for r in store.conn.execute("SELECT id, file_path FROM nodes WHERE kind = 'module'")}
    assert set(files) == set(SERVICES) and len(set(files.values())) == len(files)
    assert files["services/mail/app/main.py"] == "services.mail.app.main"
    for name in ("billing", "mail"):                       # and each imports its own
        main, db, test = (files[f"services/{name}/{path}"] for path in ("app/main.py", "app/db.py", "tests/test_main.py"))
        assert {(f"{main}.serve", f"{db}.connect"), (f"{test}.test_serve", f"{main}.serve")} <= found


def test_adding_and_removing_a_second_service_is_as_good_as_a_fresh_build(tmp_path):
    root = write(tmp_path, {name: text for name, text in SERVICES.items() if "billing" in name})
    alone = links(root)
    write(root, SERVICES)
    assert links(root) == links(root, rebuild=True)
    for name in SERVICES:
        if "mail" in name:
            (root / name).unlink()
    assert links(root) == alone


def test_files_of_two_languages_or_a_module_called_index_keep_their_own_entry(tmp_path):
    files = {"web/gate.py": "def a():\n    return 1\n", "web/gate.ts": "export function b() { return 1 }\n",
             "pkg/__init__.py": "def c():\n    return 1\n", "pkg/index.py": "def d():\n    return 1\n"}
    index_repository(write(tmp_path, files))
    with GraphStore.open(tmp_path) as store:
        found = {r["file_path"]: r["id"] for r in store.conn.execute("SELECT id, file_path FROM nodes WHERE kind = 'function'")}
    assert found == {"web/gate.py": "web.gate.a", "web/gate.ts": "web.gate_ts.b", "pkg/__init__.py": "pkg.c", "pkg/index.py": "pkg.index.d"}


def test_an_import_that_could_mean_either_service_links_to_neither(tmp_path):
    found = links(write(tmp_path, {**SERVICES, "e2e/check.py": "from app.main import serve\n\n\ndef check():\n    return serve()\n"}))
    assert not [link for link in found if link[0] == "e2e.check.check"]


def test_a_test_package_named_like_the_code_does_not_take_its_name(tmp_path):
    index_repository(write(tmp_path, {
        "src/shop/__init__.py": "", "src/shop/utils/__init__.py": "def a():\n    return 1\n",
        "tests/shop/__init__.py": "", "tests/shop/utils/__init__.py": "def b():\n    return 1\n"}))
    with GraphStore.open(tmp_path) as store:
        found = {r["file_path"]: r["id"] for r in store.conn.execute("SELECT id, file_path FROM nodes WHERE kind = 'function'")}
    assert found == {"src/shop/utils/__init__.py": "shop.utils.a", "tests/shop/utils/__init__.py": "tests.shop.utils.b"}


def test_a_module_written_after_the_code_that_imports_it_is_linked(tmp_path):
    root = write(tmp_path, {"app/__init__.py": "", "app/main.py":
                            "from app import later\nfrom app.soon import go\n\n\ndef run():\n    later.start()\n    return go()\n"})
    assert links(root) == set()
    write(root, {"app/later.py": "def start():\n    return 1\n", "app/soon.py": "def go():\n    return 1\n"})
    assert links(root) == {("app.main.run", "app.later.start"), ("app.main.run", "app.soon.go")} == links(root, rebuild=True)
