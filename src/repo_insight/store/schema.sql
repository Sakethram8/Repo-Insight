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
);

CREATE INDEX IF NOT EXISTS idx_edges_src  ON edges(src, kind);
CREATE INDEX IF NOT EXISTS idx_edges_dst  ON edges(dst, kind);
CREATE INDEX IF NOT EXISTS idx_edges_kind ON edges(kind);
CREATE INDEX IF NOT EXISTS idx_edges_file ON edges(file_path);

-- Logic flow: every call, write, raise and conditional return inside a function,
-- in source order, with the condition and blocks around it. Edges merge sites;
-- this keeps each one. Rows are replaced whenever their file is reparsed.
-- No primary key beyond the rowid and no file column: a wide text key doubled the
-- table's size, and a file's rows are found through their function (src).
CREATE TABLE IF NOT EXISTS flow_sites (
    src        TEXT NOT NULL,       -- enclosing function
    dst        TEXT NOT NULL,       -- callee / mutated module / exception / returned expression
    kind       TEXT NOT NULL,       -- CALLS | MUTATES | RAISES | RETURNS_EARLY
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
