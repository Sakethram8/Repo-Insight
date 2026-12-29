"""JavaScript and TypeScript: parsing, module resolution, and mixed repos."""

from __future__ import annotations

import pytest

from repo_insight.indexer import index_repository
from repo_insight.parse import language_of, parse_file
from repo_insight.resolve import resolve_js_specifier
from repo_insight.store import GraphStore

SERVICE_TS = '''
import { Database } from './db';
import config from './config';
const { logger } = require('./log');

/** Loads users and their roles. */
export class UserService extends BaseService {
  constructor(db: Database) {
    this.db = db;
  }

  async findUser(id: string): Promise<User> {
    const row = await this.db.query(id);
    if (!row) {
      throw new NotFoundError(id);
    }
    config.lastLookup = id;
    return hydrate(row, logger.level);
  }
}

export const hydrate = (row, level) => normalize(row);
'''


@pytest.fixture
def parsed(tmp_path):
    (tmp_path / "service.ts").write_text(SERVICE_TS.lstrip(), encoding="utf-8")
    return parse_file(tmp_path / "service.ts", tmp_path)


class TestExtraction:
    def test_language_is_detected_from_the_extension(self, tmp_path):
        assert language_of("a.ts") == "typescript"
        assert language_of("a.jsx") == "javascript"
        assert language_of("a.zig") is None

    def test_classes_and_methods_are_found(self, parsed):
        assert [c.name for c in parsed.classes] == ["UserService"]
        assert "UserService.findUser" in {f.qualname for f in parsed.functions}

    def test_extends_becomes_a_base(self, parsed):
        assert parsed.classes[0].bases == ["BaseService"]

    def test_jsdoc_above_an_export_is_captured(self, parsed):
        assert parsed.classes[0].docstring == "Loads users and their roles."

    def test_typescript_annotations_are_captured(self, parsed):
        find_user = next(f for f in parsed.functions if f.name == "findUser")
        assert find_user.param_types == {"id": "string"}
        assert find_user.return_annotation == "Promise<User>"
        assert find_user.is_async

    def test_throw_becomes_a_raise(self, parsed):
        find_user = next(f for f in parsed.functions if f.name == "findUser")
        assert find_user.raises == ["NotFoundError"]

    def test_arrow_functions_assigned_to_const_are_functions(self, parsed):
        assert "hydrate" in {f.name for f in parsed.functions}

    def test_exports_are_recorded(self, parsed):
        assert set(parsed.exports) == {"UserService", "hydrate"}

    def test_all_import_forms_are_recognised(self, parsed):
        imports = {(i.module, i.imported_name) for i in parsed.imports}
        assert ("./db", "Database") in imports        # named
        assert ("./config", "default") in imports     # default
        assert ("./log", "logger") in imports         # destructured require

    def test_member_assignment_is_a_mutation(self, parsed):
        assert [(w.writer_qualname, w.target) for w in parsed.attr_writes] == [
            ("UserService.findUser", "config.lastLookup")]


class TestSpecifierResolution:
    KNOWN = {"src/db.ts", "src/service.ts", "src/lib/index.ts", "src/util.js"}

    def test_relative_specifier_gains_its_extension(self):
        assert resolve_js_specifier("./db", "src/service.ts", self.KNOWN) == "src/db.ts"

    def test_a_directory_resolves_to_its_index(self):
        assert resolve_js_specifier("./lib", "src/service.ts", self.KNOWN) == "src/lib/index.ts"

    def test_parent_traversal_works(self):
        assert resolve_js_specifier("../util", "src/lib/index.ts", self.KNOWN) == "src/util.js"

    def test_package_specifiers_stay_external(self):
        assert resolve_js_specifier("react", "src/service.ts", self.KNOWN) is None


class TestMixedRepo:
    def test_python_and_typescript_land_in_one_graph(self, tmp_path):
        (tmp_path / "api.py").write_text("def handler():\n    return 1\n", encoding="utf-8")
        (tmp_path / "db.ts").write_text("export function query(sql: string) { return []; }\n", encoding="utf-8")
        (tmp_path / "service.ts").write_text(
            "import { query } from './db';\n\nexport function findAll() { return query('all'); }\n", encoding="utf-8")
        store = GraphStore.open(tmp_path)
        index_repository(tmp_path, store)

        assert store.get_node("api.handler").language == "python"
        assert store.get_node("service.findAll").language == "typescript"
        calls = [e.dst for e in store.edges_from("service.findAll") if e.kind == "CALLS"]
        assert "db.query" in calls
        store.close()
