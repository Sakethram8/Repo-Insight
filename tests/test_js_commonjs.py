"""CommonJS files: exports, required modules, and classes written as functions with a prototype.
Of fastify's 9,034 calls the map linked 755 before this."""
from __future__ import annotations

import pytest

pytest.importorskip("tree_sitter_javascript")

from repo_insight.indexer import index_repository
from repo_insight.store import GraphStore
from tests.test_value_types import build, links

LIB = """
'use strict'
function helper () { return 1 }
function local () { return 2 }
const arrow = () => 3
class Client { ping () { return 1 } }
module.exports = { helper, renamed: local, arrow, Client, inline () { return 1 }, late: function () { return 2 } }
"""


def certain(root, start):
    return {dst for (src, dst), sure in links(root).items() if src == start and sure}


def test_what_an_exported_object_hands_out(tmp_path):
    build(tmp_path, {"lib/a.js": LIB, "lib/index.js": "module.exports = { ...require('./a'), all: require('./a') }\n", "use.js": """
        const { helper, renamed, arrow, Client: Other } = require('./lib/a')
        const a = require('./lib/a')
        const whole = require('./lib')
        const late = require('./lib/a').late
        function one () { helper(); renamed(); arrow(); new Other().ping() }
        function two () { a.helper(); a.renamed(); a.inline(); a.late() }
        function three () { whole.helper(); whole.all.arrow() }
        function four () { late(); require('./lib/a').inline() }
        """})
    assert certain(tmp_path, "use.one") == {"lib.a.helper", "lib.a.local", "lib.a.arrow", "lib.a.Client", "lib.a.Client.ping"}
    assert certain(tmp_path, "use.two") == {"lib.a.helper", "lib.a.local", "lib.a.inline", "lib.a.late"}
    assert certain(tmp_path, "use.three") == {"lib.a.helper", "lib.a.arrow"}
    assert certain(tmp_path, "use.four") == {"lib.a.late", "lib.a.inline"}


def test_a_required_module_is_called_as_what_it_exports(tmp_path):
    build(tmp_path, {
        "build.js": "module.exports = function build () { return 1 }\nmodule.exports.extra = function () { return 2 }\n",
        "tool.js": "class Tool { run () { return 1 } }\nmodule.exports = Tool\nmodule.exports.Tool = Tool\n",
        "unnamed.js": "module.exports = class { run () { return this.walk() } walk () { return 1 } }\n",
        "again.js": "module.exports = require('./tool')\n",
        "store.js": "class Store { get () { return 1 } }\nmodule.exports = new Store()\n",
        "use.mjs": "import build from './build.js'\nexport function five () { return build() }\n",
        "use.js": """
        const build = require('./build')
        const Tool = require('./tool')
        const Unnamed = require('./unnamed')
        const Again = require('./again')
        const store = require('./store')
        function one () { build(); build.extra() }
        function two () { new Tool().run() }
        function three () { const it = new Unnamed(); it.run() }
        function four () { new Again().run(); store.get() }
        """})
    assert certain(tmp_path, "use.one") == {"build.build", "build.extra"}
    assert certain(tmp_path, "use.two") == {"tool.Tool", "tool.Tool.run"}
    assert certain(tmp_path, "use.three") == {"unnamed.default", "unnamed.default.run"}
    assert certain(tmp_path, "unnamed.default.run") == {"unnamed.default.walk"}
    assert certain(tmp_path, "use.four") == {"tool.Tool", "tool.Tool.run", "store.Store.get"}
    assert ("use_mjs.five", "build.build") in links(tmp_path) or ("use.five", "build.build") in links(tmp_path)


def test_functions_put_on_the_exports(tmp_path):
    build(tmp_path, {
        "d.js": "exports.one = function () { return 1 }\nexports.two = two\nfunction two () { return exports.one() }\n",
        "app.js": "var app = exports = module.exports = {}\napp.start = function start () { return this.stop() }\n"
                  "app.stop = function () { return 1 }\n",
        "res.js": "var res = Object.create(null)\nmodule.exports = res\nres.send = function (x) { return this.end(x) }\n"
                  "res.end = function (x) { return x }\n",
        "use.js": """
        const d = require('./d')
        const app = require('./app')
        const res = require('./res')
        function use () { d.one(); d.two(); app.start(); res.send() }
        """})
    assert certain(tmp_path, "use.use") == {"d.one", "d.two", "app.start", "res.send"}
    assert certain(tmp_path, "d.two") == {"d.one"}
    assert certain(tmp_path, "app.start") == {"app.stop"} and certain(tmp_path, "res.send") == {"res.end"}


def test_a_function_with_a_prototype_is_a_class(tmp_path):
    build(tmp_path, {"reply.js": """
        const { inherits } = require('util')
        function Base () { this.log = new Logger() }
        Base.prototype = { up () { return this.down() }, down: function () { return this.log.info() } }
        function Reply () { Base.call(this) }
        inherits(Reply, Base)
        Reply.prototype.send = function (v) { return this.code(v) }
        Reply.prototype.code = function code (v) { return this.up() }
        class Logger { info () { return 1 } }
        module.exports = Reply
        """, "use.js": """
        const Reply = require('./reply')
        function use () { const reply = new Reply(); reply.send(1); return reply.down() }
        """})
    assert certain(tmp_path, "use.use") == {"reply.Reply", "reply.Reply.send", "reply.Base.down"}
    assert certain(tmp_path, "reply.Reply.send") == {"reply.Reply.code"}
    assert certain(tmp_path, "reply.Reply.code") == {"reply.Base.up"}
    assert certain(tmp_path, "reply.Reply.constructor") == {"reply.Base"}
    assert certain(tmp_path, "reply.Base.down") == {"reply.Logger.info"}


def test_functions_put_on_an_object(tmp_path):
    # undici: webidl.errors.exception = function (message) { … }
    build(tmp_path, {"idl.js": """
        const webidl = { errors: {}, name: 'x' }
        webidl.errors.exception = function (m) { return m }
        webidl.top = function () { return this.errors.exception(1) }
        webidl.other = helper
        function helper () { return 3 }
        function log () {}
        function handle () { return run({ onerror: log.bind(this) }) }
        module.exports = { webidl }
        """, "x.js": "exports.utils = {}\nexports.utils.trim = function () { return 1 }\n", "use.js": """
        const { webidl } = require('./idl')
        const x = require('./x')
        function use () { webidl.errors.exception(1); webidl.top(); webidl.other(); x.utils.trim() }
        """})
    assert certain(tmp_path, "use.use") == {"idl.webidl.errors.exception", "idl.webidl.top", "idl.helper", "x.utils.trim"}
    assert "idl.webidl.errors.exception" in certain(tmp_path, "idl.webidl.top")
    assert ("idl.handle", "idl.log") in links(tmp_path, "REFERS")


def test_exports_that_change_reach_files_that_did_not(tmp_path):
    build(tmp_path, {"a.js": LIB, "index.js": "module.exports = { ...require('./a') }\n",
                     "use.js": "const lib = require('.')\nfunction use () { return lib.renamed() }\n"})
    assert certain(tmp_path, "use.use") == {"a.local"}
    path = tmp_path / "a.js"
    for before, after in (("renamed: local", "renamed: helper"), ("renamed: helper", "renamed: arrow")):
        path.write_text(path.read_text().replace(before, after))
        index_repository(tmp_path)
        updated = links(tmp_path)
        index_repository(tmp_path, rebuild=True)
        assert updated == links(tmp_path)


def test_types_written_in_comments(tmp_path):
    # webpack: 22,000 @param and 16,000 @type, and no other word on what a parameter is.
    pytest.importorskip("tree_sitter_typescript")
    build(tmp_path, {"module.js": """
        class Module {
          build () { return 1 }
          /** @returns {Snapshot} the snapshot */
          snap () { return this._s }
        }
        module.exports = Module
        /** @typedef {import("./snapshot").Snapshot} Snapshot */
        """, "snapshot.js": """
        class Snapshot { files () { return 1 } }
        class Chunk { size () { return 1 } }
        module.exports = { Snapshot, Chunk }
        /** @typedef {import("./module")} Mod */
        """, "use.js": """
        /** @import { Snapshot, Chunk as Piece } from "./snapshot" */
        /** @typedef {import("./module")} Module */
        /**
         * Does it.
         * @param {Snapshot} snapshot the snapshot
         * @param {Module[]=} modules the modules
         * @returns {Promise<Module>} the module
         */
        async function one (snapshot, modules) { snapshot.files(); for (const m of modules) m.build() }
        async function two () { const m = await one(); m.snap().files() }
        /** @type {Map<string, Module>} */
        const all = new Map()
        function three () { all.get('x').build(); const p = /** @type {Piece} */ (globalThis.y); p.size() }
        class K {
          constructor () { /** @type {Module | null} */ this.mod = null }
          /** @param {import("./snapshot").Snapshot} s */
          go (s) { this.mod.build(); s.files() }
        }
        /** @param {import("./snapshot").Mod} m */
        exports.four = (m) => m.build()
        /**
         * @param {object} o options
         * @param {Piece} o.chunk the chunk
         */
        function five ({ chunk }) { chunk.size() }
        /** @param {string} name @param {*} other */
        function six (name, other) { name.build(); other.build() }
        """})
    module, snapshot, chunk = "module.Module", "snapshot.Snapshot", "snapshot.Chunk"
    assert certain(tmp_path, "use.one") == {f"{snapshot}.files", f"{module}.build"}
    assert certain(tmp_path, "use.two") == {"use.one", f"{module}.snap", f"{snapshot}.files"}
    assert certain(tmp_path, "use.three") == {f"{module}.build", f"{chunk}.size"}
    assert certain(tmp_path, "use.K.go") == {f"{module}.build", f"{snapshot}.files"}
    assert certain(tmp_path, "use.four") == {f"{module}.build"} and certain(tmp_path, "use.five") == {f"{chunk}.size"}
    assert not certain(tmp_path, "use.six")
