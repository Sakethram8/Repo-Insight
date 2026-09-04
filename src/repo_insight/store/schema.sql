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
    kind              TEXT NOT NULL,          -- module | class | function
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
    fan_in            INTEGER DEFAULT 0,
    fan_out           INTEGER DEFAULT 0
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
    PRIMARY KEY (src, dst, kind)
);

CREATE INDEX IF NOT EXISTS idx_edges_src  ON edges(src, kind);
CREATE INDEX IF NOT EXISTS idx_edges_dst  ON edges(dst, kind);
CREATE INDEX IF NOT EXISTS idx_edges_kind ON edges(kind);
CREATE INDEX IF NOT EXISTS idx_edges_file ON edges(file_path);

CREATE TABLE IF NOT EXISTS embeddings (
    node_id   TEXT PRIMARY KEY,
    dim       INTEGER NOT NULL,
    vec       BLOB NOT NULL,                 -- float32, L2-normalized
    text_hash TEXT                           -- skips re-embedding unchanged text
);

-- Lexical half of hybrid retrieval. BM25 over names and prose; the vector half
-- lives in embeddings. Rows are maintained explicitly alongside nodes.
CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
    node_id UNINDEXED,
    name,
    qualname,
    docstring,
    summary,
    tokenize = 'porter unicode61'
);
