-- Repo-Insight graph store.
--
-- One file per indexed repository, at <repo>/.repo-insight/graph.db.
-- Holds the whole map: nodes, edges, their summaries, and embeddings.

PRAGMA journal_mode = WAL;
PRAGMA synchronous  = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

-- Indexed files and their content hashes. The hash is what makes re-indexing
-- incremental: unchanged files are skipped entirely.
CREATE TABLE IF NOT EXISTS files (
    path         TEXT PRIMARY KEY,
    language     TEXT NOT NULL,
    module_fqn   TEXT,
    content_hash TEXT NOT NULL,
    loc          INTEGER DEFAULT 0,
    indexed_at   REAL,
    parse_error  TEXT,
    summary      TEXT
);

CREATE TABLE IF NOT EXISTS nodes (
    id                TEXT PRIMARY KEY,       -- canonical FQN
    kind              TEXT NOT NULL,          -- repo | directory | module | class | function
    name              TEXT NOT NULL,
    qualname          TEXT,
    module            TEXT,
    parent            TEXT,
    file_path         TEXT,
    language          TEXT,
    start_line        INTEGER DEFAULT 0,
    end_line          INTEGER DEFAULT 0,
    params            TEXT,                   -- JSON array
    param_types       TEXT,                   -- JSON object
    return_type       TEXT,
    docstring         TEXT,
    decorators        TEXT,                   -- JSON array
    raises            TEXT,                   -- JSON array
    bases             TEXT,                   -- JSON array
    is_method         INTEGER DEFAULT 0,
    is_async          INTEGER DEFAULT 0,
    is_exported       INTEGER DEFAULT 1,
    is_test           INTEGER DEFAULT 0,
    body_hash         TEXT,                   -- invalidates the summary when the body changes
    fingerprint       TEXT,
    summary           TEXT,
    summary_source    TEXT,                   -- llm | agent | docstring | heuristic
    summary_model     TEXT,
    summary_body_hash TEXT,
    summary_stale     INTEGER DEFAULT 0,      -- kept, though some children changed since
    summary_basis     TEXT,                   -- JSON {child id: summary hash} a roll-up was written from
    flow_summary      TEXT,                   -- how the function proceeds, step by step
    flow_source       TEXT,                   -- heuristic | llm | agent
    flow_body_hash    TEXT,
    fan_in            INTEGER DEFAULT 0,
    fan_out           INTEGER DEFAULT 0,
    depth             INTEGER DEFAULT 0,      -- hops below the repo node
    child_count       INTEGER DEFAULT 0       -- CONTAINS children
);

CREATE INDEX IF NOT EXISTS idx_nodes_file   ON nodes(file_path);
CREATE INDEX IF NOT EXISTS idx_nodes_kind   ON nodes(kind);
CREATE INDEX IF NOT EXISTS idx_nodes_module ON nodes(module);
CREATE INDEX IF NOT EXISTS idx_nodes_name   ON nodes(name);
CREATE INDEX IF NOT EXISTS idx_nodes_parent ON nodes(parent);

CREATE TABLE IF NOT EXISTS edges (
    src            TEXT NOT NULL,
    dst            TEXT NOT NULL,
    kind           TEXT NOT NULL,
    file_path      TEXT,
    line           INTEGER DEFAULT 0,
    count          INTEGER DEFAULT 1,
    resolved       INTEGER DEFAULT 1,
    external       INTEGER DEFAULT 0,        -- dst lives outside the indexed repo
    detail         TEXT,
    summary        TEXT,
    summary_source TEXT,
    first_seq      INTEGER,                  -- earliest flow-site position in the caller
    conditional    INTEGER DEFAULT 0,        -- every site guarded, looped, handled or deferred
    in_loop        INTEGER DEFAULT 0,
    in_handler     INTEGER DEFAULT 0,
    PRIMARY KEY (src, dst, kind)
) WITHOUT ROWID;
-- Stored in key order: the key is the lookup by source, so it needs no copy of its
-- own (a rowid table kept one: 184 MB of Home Assistant's 1.4 GB map). Nothing is
-- looked up by file: a file's edges go with its nodes.

CREATE INDEX IF NOT EXISTS idx_edges_dst  ON edges(dst, kind);
CREATE INDEX IF NOT EXISTS idx_edges_kind ON edges(kind);

-- Logic flow: every call, write, raise and conditional return inside a function,
-- in source order, with the condition and blocks around it. Edges merge sites;
-- this keeps each one. Rows are replaced whenever their file is reparsed.
-- No primary key beyond the rowid and no file column: a wide text key doubled the
-- table's size, and a file's rows are found through their function (src).
CREATE TABLE IF NOT EXISTS flow_sites (
    src        TEXT NOT NULL,       -- enclosing function
    dst        TEXT NOT NULL,       -- callee / mutated module / exception / returned expression
    kind       TEXT NOT NULL,       -- CALLS | MUTATES | RAISES | RETURNS_EARLY | RECURSES
    line       INTEGER NOT NULL,
    col        INTEGER DEFAULT 0,
    seq        INTEGER NOT NULL,    -- source order among src's sites, from 0
    guard      TEXT,
    blocks     TEXT,                -- JSON list, outermost first
    handler    TEXT,
    is_await   INTEGER DEFAULT 0,
    deferred   INTEGER DEFAULT 0,
    resolved   INTEGER DEFAULT 1,
    detail     TEXT
);

CREATE INDEX IF NOT EXISTS idx_flow_sites_src  ON flow_sites(src, seq);
CREATE INDEX IF NOT EXISTS idx_flow_sites_dst  ON flow_sites(dst, kind);

-- Work handed to coding agents writing summaries (summarize/agent.py). A lease
-- keeps two sessions from summarizing the same node, and records what the node
-- looked like when it was handed out, so a summary of changed code is refused.
CREATE TABLE IF NOT EXISTS summary_leases (
    node_id    TEXT PRIMARY KEY,
    lease      TEXT NOT NULL,
    body_hash  TEXT,               -- the node's body hash, or a folder's children digest
    expires_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS embeddings (
    node_id   TEXT PRIMARY KEY,
    dim       INTEGER NOT NULL,
    vec       BLOB NOT NULL,                 -- float32, L2-normalized
    text_hash TEXT                           -- skips re-embedding unchanged text
);

-- Vectors made while answering a question, when `embeddings` is empty: search embeds only
-- the few dozen functions that keywords, names and calls propose. Keyed by the embedded
-- text, so an edited function gets a new vector and an unchanged one is embedded once.
CREATE TABLE IF NOT EXISTS vectors (
    model     TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    vec       BLOB NOT NULL,                 -- float32, L2-normalized
    PRIMARY KEY (model, text_hash)
) WITHOUT ROWID;

-- Lexical half of hybrid retrieval. BM25 over names and prose; the vector half
-- lives in embeddings. Each row's rowid is its node's rowid: an FTS table cannot
-- index node_id, so finding a row by it scans the whole table, and doing that
-- once per node made indexing quadratic.
CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
    node_id UNINDEXED,
    name,
    qualname,
    docstring,
    summary,
    flow,
    tokenize = 'porter unicode61'
);

-- Entry points (where control arrives from outside the codebase) and exit points
-- (where it leaves). Derived from the graph after every index run (boundaries.py).
CREATE TABLE IF NOT EXISTS boundaries (
    node_id   TEXT NOT NULL,       -- first-party function, class or module
    direction TEXT NOT NULL,       -- entry | exit
    kind      TEXT NOT NULL,       -- script | console | cli | route | handler | api | test,
                                   -- or network | database | filesystem | process | output | library
    target    TEXT NOT NULL DEFAULT '',   -- exits: what is called outside the repo
    evidence  TEXT,                -- why, in the reader's terms
    line      INTEGER DEFAULT 0,
    PRIMARY KEY (node_id, direction, kind, target)
);

CREATE INDEX IF NOT EXISTS idx_boundaries_kind ON boundaries(direction, kind);

-- The reading tree (reading_tree.py): the call graph as a dominator tree hanging
-- from the entry points, in reading order. Derived; rebuilt after every index run.
CREATE TABLE IF NOT EXISTS reading_tree (
    node_id    TEXT PRIMARY KEY,   -- function or class
    parent     TEXT,               -- dominator: every route here passes through it;
                                   -- <root> for entry points, <shared>, <unreached>
    read_order INTEGER,            -- position in a walk taking calls in source order
    hops       INTEGER,            -- shortest distance from an entry point
    via        TEXT,               -- the previous step on that shortest route
    via_link   TEXT,               -- NULL: a call in the code; else how the step is implied
                                   -- (constructor, override, dunder, by name = a guess …)
    origin     TEXT,               -- the entry point that route starts at
    subtree    INTEGER,            -- nodes in its part of the tree, itself included
    role       TEXT,               -- the entry kind, "probable", or NULL
    reason     TEXT                -- for probable entry points: why it looks unreached
);

CREATE INDEX IF NOT EXISTS idx_reading_tree_parent ON reading_tree(parent, read_order);
CREATE INDEX IF NOT EXISTS idx_reading_tree_origin ON reading_tree(origin);

-- Links the code implies but does not state (reading_tree.py): a class to its
-- constructor, a base method to its overrides, an untyped `x.name()` call to the
-- methods called `name` (a guess). Kept so a walk can follow them, labelled.
CREATE TABLE IF NOT EXISTS tree_links (
    src  TEXT NOT NULL,
    dst  TEXT NOT NULL,
    how  TEXT NOT NULL,           -- constructor | instance call | override | dunder |
                                  -- by name | entry class method
    ord  REAL,                    -- where it falls among src's calls
    PRIMARY KEY (src, dst)
);

-- What each package __init__.py re-exports, so an unchanged one need not be re-read
-- on every index run (Home Assistant has 2,900). `star` names the module a
-- `from x import *` took the name from: the file is re-read when that module
-- changes. A star that brought in nothing is kept with an empty alias, for the
-- same reason.
CREATE TABLE IF NOT EXISTS reexports (
    path      TEXT NOT NULL,       -- the __init__.py
    alias     TEXT NOT NULL,       -- package.Name
    canonical TEXT NOT NULL,       -- module.Name
    star      TEXT                 -- the star-imported module, or NULL
);

CREATE INDEX IF NOT EXISTS idx_reexports_path ON reexports(path);
CREATE INDEX IF NOT EXISTS idx_reexports_star ON reexports(star);

-- What fields, module variables and return values are made of (value_types.py), so a call
-- in an edited file can be followed through files that did not change.
CREATE TABLE IF NOT EXISTS value_facts (
    path   TEXT NOT NULL,          -- the file that states it
    owner  TEXT NOT NULL,          -- class, module or function id
    name   TEXT NOT NULL,          -- attribute, variable, "return", "yield", "@property"
    value  TEXT NOT NULL           -- a JSON list
);

CREATE INDEX IF NOT EXISTS idx_value_facts_owner ON value_facts(owner);
CREATE INDEX IF NOT EXISTS idx_value_facts_path  ON value_facts(path);

-- The names each file's links were found through: when a fact of that name changes, the
-- file is read again.
CREATE TABLE IF NOT EXISTS field_defs (      -- C and C++: struct fields and global variables
    path   TEXT NOT NULL,
    owner  TEXT NOT NULL,          -- the struct's id; for a variable, its file's module
    name   TEXT NOT NULL,
    line   INTEGER DEFAULT 0,
    type   TEXT
);

CREATE INDEX IF NOT EXISTS idx_field_defs_name ON field_defs(name);
CREATE INDEX IF NOT EXISTS idx_field_defs_path ON field_defs(path);

CREATE TABLE IF NOT EXISTS field_uses (      -- who reads and writes them
    path   TEXT NOT NULL,
    owner  TEXT NOT NULL,          -- "" when the struct is not known; name "*" is the whole struct
    name   TEXT NOT NULL,
    src    TEXT NOT NULL,          -- the function, or the module for a table outside functions
    line   INTEGER NOT NULL,
    how    TEXT NOT NULL,          -- r read, w written, m changed in place, a address taken, c called
    sure   INTEGER DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_field_uses_name ON field_uses(name, owner);
CREATE INDEX IF NOT EXISTS idx_field_uses_src  ON field_uses(src);
CREATE INDEX IF NOT EXISTS idx_field_uses_path ON field_uses(path);

CREATE TABLE IF NOT EXISTS value_uses (
    path   TEXT PRIMARY KEY,
    names  TEXT NOT NULL           -- separated by spaces
) WITHOUT ROWID;

-- Calls seen running (`repo-insight observe -- <tests>`): caller -> callee by node id,
-- including what static analysis cannot see (dispatch, getattr, operators, registries).
-- Kept apart from edges so re-indexing never discards them; replaced on each observe.
CREATE TABLE IF NOT EXISTS observed_calls (
    src    TEXT NOT NULL,
    dst    TEXT NOT NULL,
    count  INTEGER DEFAULT 1,
    PRIMARY KEY (src, dst)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_observed_calls_dst ON observed_calls(dst);
