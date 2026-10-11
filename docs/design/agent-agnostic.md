# Repo-Insight for every coding agent: design

Status: **built** (phases 0–8, 2026-09-16 to 2026-09-18), uncommitted on `v2-graphrag` · version 0.4.0

What was built differs from the plan in places; each section has an *As built* note,
and §13 lists what is still unverified.

## 1. Goal

A developer runs `pip install repo-insight` and `repo-insight init`, and any
MCP-capable coding agent they use (Claude Code, Codex, Cursor, VS Code, Gemini
CLI, and others) can query a hierarchical, summarized, searchable graph map of the
codebase.

Summaries are always **opt-in**. The user chooses who writes them and pays for
them:

| Mode | Who writes summaries | Cost |
|---|---|---|
| `off` | docstrings plus heuristic roll-ups only | free |
| `api` | Anthropic, OpenAI or any OpenAI-compatible hosted API | API credits, estimated up front |
| `local` | a local model: managed Ollama, or llama.cpp in-process | electricity, time |
| `agent` | the user's coding agent, through MCP tools | the agent's tokens |

### Non-goals
- A hosted service or shared index. Everything stays in `<repo>/.repo-insight/`.
- A separate vector database. See §5.4.
- Tying the design to any single agent. IBM Bob, SWE-bench and FalkorDB are the
  old direction and stay out of the package.

### Principles carried over from v2
- No infrastructure: SQLite, numpy, stdio MCP.
- Degrade and say so: every optional capability has a working fallback.
- Nothing that spends money or tokens runs without an explicit choice.

---

## 2. Current state (v2) and gaps

| Area | v2 has | Gap |
|---|---|---|
| MCP server | 14 tools, stdio, agent-neutral | Fails if no index exists. The repo is fixed by `--repo`. No MCP prompts. *(Phase 2 fixed the first two.)* |
| Agent registration | `install-mcp` prints JSON | Doesn't write any config. JSON only (Codex uses TOML). Doesn't detect installed agents. |
| Hierarchy | module → class → method (`CONTAINS`) | No directory, package or repo levels. No roll-up summaries. |
| Logic flow | `CALLS` edges merged per caller→callee pair, with a count | No call order, no guarding conditions, no loop, `try` or `await` context. Nothing says how a function proceeds step by step. |
| Summaries | docstring, Anthropic, OpenAI-compatible URL, `store_summary` one node at a time | No saved mode choice. No local-model management. No batch workflow for agents. |
| Search | RRF over exact cosine + FTS5 + fan-in | Flat: can't scope search to a subtree, no coarse-to-fine drill-down. |
| Config | environment variables only | No per-project or per-user config file. |
| Repo hygiene | clean `src/` | Stale `.claude/settings.json` and `.claude/mcp.json` (FalkorDB, `mcp_server.py`). `.mcp.json` calls `python`, which is missing on many systems. |

---

## 3. User experience

```bash
pip install 'repo-insight[js,embed]'
cd my-project
repo-insight init
```

`init` is one interactive flow. Every step also has a flag, so it can run
non-interactively (`--yes`, `--agents claude,codex`, `--summaries local`).

```
Repo-Insight · my-project
  ✓ indexed 412 files · 3,904 symbols · 11,230 edges       (4.1s)
  ✓ embeddings: fastembed bge-small                        (semantic search on)

Coding agents found
  [x] Claude Code   → .mcp.json (project)
  [x] Codex         → ~/.codex/config.toml (user)
  [ ] Cursor        not installed
Register Repo-Insight with the selected agents? [Y/n]

Summaries (optional). 2,871 symbols have no docstring.
  1) off     docstrings and heuristic roll-ups only                  free
  2) api     claude-haiku-4-5 via ANTHROPIC_API_KEY                  ~$0.61
  3) local   qwen2.5-coder:7b via Ollama · RTX 4070 12 GB            ~9 min
  4) agent   your coding agent writes them on request                ~180k agent tokens
Choose [1]:
```

Only options that can actually run are offered. The estimates come from §6.2.

Later commands:

```bash
repo-insight connect [--agent codex] [--scope user|project] [--remove]
repo-insight summarize [--mode api|local|agent] [--dry-run]
repo-insight doctor          # checks index, agents, backends and hardware, and prints fixes
repo-insight index / search / show / map / flow / impact / ui / status   # unchanged
```

`install-mcp` stays, and prints JSON and TOML config for any other MCP client.

---

## 4. Agent integration

### 4.1 Connector registry

`src/repo_insight/agents/` holds one small connector per agent, behind one
interface:

```python
class Connector:
    id: str                              # "claude"; aliases such as "claude-code"
    display_name: str
    scopes: tuple[str, ...]              # ("project", "user") or ("user",)
    launches_in_project_dir: bool
    def __init__(self, host: Host): ...  # home, environ, platform, which, run; faked in tests
    def detect(self) -> Detection: ...
    def install(self, spec: ServerSpec, scope, repo_root, dry_run=False) -> Outcome: ...
    def remove(self, scope, repo_root, dry_run=False) -> Outcome: ...
    def registered(self, scope, repo_root) -> Optional[dict]: ...
```

`ServerSpec` is `{name, command, repo, env}`, and its args are
`-m repo_insight.mcp [--repo R]`. `command` is always the absolute path of the
interpreter that installed the package (`sys.executable`), never a bare
`python`. `Outcome.action` is one of `created`, `updated`, `unchanged`,
`removed`, `absent`, `manual` (entry printed for the user to add) or `failed`.
Under `--dry-run` it also carries a unified diff.

**Strategy: edit the config file; use the agent's CLI only where the file is
not safe to edit.** *(Changed in phase 1. The original plan was CLI first.)*
File edits allow real `--dry-run` diffs, can tell when nothing needs changing,
and can be tested with fixture files. CLI flags drift between releases just as
file formats do. The one exception is Claude Code's user scope: `~/.claude.json`
is a state file Claude Code rewrites while running, so that scope goes through
`claude mcp add/remove -s user`.

Formats verified against each agent's documentation on 2026-09-17:

| Agent (`--agent`) | Detect | Project scope | User scope | Starts servers in project? |
|---|---|---|---|---|
| Claude Code (`claude`) | `claude` on PATH, `~/.claude/` | `.mcp.json` → `mcpServers`, `--repo .` | `claude mcp add -s user` | yes |
| Codex (`codex`) | `codex` on PATH, `~/.codex/` | `.codex/config.toml` → `[mcp_servers.<name>]` (trusted projects only) | `$CODEX_HOME/config.toml`, default `~/.codex` | yes |
| Cursor (`cursor`) | `cursor` on PATH, `~/.cursor/` | `.cursor/mcp.json` → `mcpServers`, `"type": "stdio"` | `~/.cursor/mcp.json` | not assumed |
| VS Code (`vscode`) | `code` on PATH, user dir | `.vscode/mcp.json` → `servers`, `"type": "stdio"`, `--repo ${workspaceFolder}` | `<Code user dir>/mcp.json` (per platform) | not assumed |
| Gemini CLI (`gemini`) | `gemini` on PATH, `~/.gemini/` | `.gemini/settings.json` → `mcpServers` | `~/.gemini/settings.json` | yes |
| Windsurf (`windsurf`) | `windsurf` on PATH, `~/.codeium/windsurf/` | none | `~/.codeium/windsurf/mcp_config.json` → `mcpServers` | not assumed |
| any other client | — | `repo-insight install-mcp` prints JSON and TOML snippets | | |

**Repository argument**
- Project entries always name the repository: `.` for Claude Code,
  `${workspaceFolder}` for VS Code, and the absolute path for the rest.
- User entries leave `--repo` out when the agent starts servers in the project
  directory, so one entry serves every repository.
- User entries **never** name a repository, even for agents not known to start
  servers in the project (Cursor, VS Code, Windsurf). A pinned entry would
  silently answer about the wrong project after a switch; an unpinned one either
  finds the project from its start directory or asks the agent to pass `repo`
  (§4.2). *(Phase 1 pinned these; phase 2 removed the pin.)*

More connectors (Zed, OpenCode, Cline, Goose, Kiro, Copilot CLI) are one small
class each in `agents/editors.py`.

**File-edit rules**
- Parse, merge, write. Never touch another server's entry or other settings.
- TOML edits go through `tomlkit`, which keeps comments and layout. JSON output
  keeps the file's own indentation and keeps short arrays on one line.
- JSON files with comments (common in VS Code) are never rewritten. `connect`
  reports `manual` and prints the entry to paste. Reading them for `--list`
  still works.
- Back up the original to `<file>.repo-insight.bak` before the first write.
  Writes are atomic.
- An existing entry with the same command, args and env is `unchanged`, and the
  file isn't rewritten.

**`repo-insight connect`**

```
repo-insight connect [path] [--agent NAME]... [--scope project|user] [--remove] [--dry-run] [--list]
```

- With no `--agent`, it registers every agent it detects. With none detected, it
  prints the generic snippets and exits 1.
- Scope comes from `--scope`, then `agents.scope` in config
  (`REPO_INSIGHT_AGENT_SCOPE`), then each agent's first supported scope
  (project, or user for Windsurf). If an agent lacks the requested scope, it
  falls back to one it has and says so.
- The interpreter is always `sys.executable`, so project files contain a
  machine-specific path.
- Exit code 0 when every agent is registered, unchanged or removed; 1 if any is
  `manual` or `failed`; 2 for a bad argument.

### 4.2 One registration, many repos

*(Revised in phase 2.)* The plan was to learn the client's workspace through MCP
**Roots**. Protocol revision 2026-07-28 deprecates Roots, along with Sampling
and Logging (SEP-2577). Its suggested migration is to "pass directories or files
via tool parameters, resource URIs, or server configuration instead of Roots".
So the repository for each call is, in order:

1. the call's `repo` argument, which every tool accepts (an absolute path; a
   subdirectory resolves to its project)
2. `--repo` / `REPO_INSIGHT_REPO` in the server entry
3. the server's start directory, walking up to the nearest directory with a
   `.repo-insight/` index, else the nearest git checkout

If none applies, the call returns an error telling the agent to pass `repo`, and
the server `instructions` say the same up front. A home directory or filesystem
root is never indexed as a project, since a dotfiles checkout in `$HOME` would
otherwise qualify. One server process can serve several repositories; each gets
its own index state.

### 4.3 Server behaviour

Implemented in `mcp/workspace.py` on the `mcp` 2.x low-level server (handlers
passed to the `Server` constructor). The 2.x SDK serves both the legacy
initialize handshake and the stateless 2026-07-28 protocol, so current clients
keep working.

- **Index on first use.** With no index, the call starts one on a background
  thread and waits up to 20 s, so small and medium repositories answer on the
  first call. Past that, it returns
  `{"status": "indexing", "stage": …, "elapsed_seconds": …, "retry_after_seconds": 5}`,
  which isn't flagged as an error. Later calls join the same run, never a second one.
- **Stale-index refresh.** At most every 5 s, a call compares source files with
  the `(mtime, size)` stats recorded as the last index run *began*. Any
  difference starts a background incremental run, and the call waits up to 3 s
  for it. If it isn't done, the call answers from the existing index and adds
  `"index_note": "files changed …; refreshing in the background …"`.
  - Comparing recorded stats, rather than "modified after the last run", means
    a future timestamp, a touch without an edit, or an unparseable file settles
    after one run instead of refreshing forever. An edit made *during* a run
    still triggers the next one.
  - Before the process has run an index itself, it compares against the store's
    per-file index times.
- **`reindex`** goes through the same job machinery, so it never runs alongside
  a background run. It is now rarely needed, and its description says so.
- **Threads and SQLite.** Tool calls use a connection owned by the event-loop
  thread. Each index run opens its own connection. The filesystem scan runs in
  a worker thread. When a run finishes, cached graph and search state is
  dropped before the next call.
- **Results.** A result containing `error` is sent with `isError: true`, so
  the agent sees it as a tool failure it can correct. `tools/list` sets a
  one-hour `ttlMs`, since the list only changes with the package.
- **Server `instructions`** give a short guide: which tool answers which
  question, that the map refreshes itself, what `status: indexing` means, and
  when to pass `repo`.
- **Prompts** (§7.3) arrive in phase 7.

---

## 5. Hierarchical map

### 5.1 New levels

```
repo                      <repo>                       one node
└─ directory / package    dir:src/app/auth             one per source-bearing directory
   └─ module              app.auth.login               (existing)
      └─ class            app.auth.login.Session       (existing)
         └─ function      app.auth.login.Session.check (existing)
```

- `NODE_KINDS` gains `repo` and `directory`.
- **Ids.** Directory ids use a `dir:` prefix and a POSIX path. Without it,
  `src/lib/index.ts` (module `src.lib`) would collide with the directory
  `src/lib`. A Python package's folder (`dir:app`) and its `__init__` module
  (`app`) are separate nodes, and the module is a child of the folder, so the
  hierarchy is uniform across languages. *(As built: no meta link is needed.)*
- Only directories that contain indexed source, directly or below, get a node.
  Chains of single-child directories are collapsed (`src/` → `src/app`) so
  browsing never shows a level with nothing to choose between.
- `CONTAINS` edges: repo → top directories → subdirectories → modules. The
  existing module → class → method edges are unchanged.
- New columns on `nodes`: `depth INTEGER` and `child_count INTEGER`. They let
  `browse` render without walking the tree.
- Aggregate edges between directories (`DEPENDS_ON`, weighted count of
  `IMPORTS`, `CALLS`, `READS`, `MUTATES` and `INHERITS` crossing the boundary)
  are computed at index time. *(As built: each crossing counts once, between
  the two sibling folders where the paths diverge, e.g. `app → lib` and
  `lib/b → lib/a`, never `app → lib/a`. That is the level `browse` shows.)*

**As built (phase 3)** — `hierarchy.py`, run at the end of every index run that
changed something:
- The whole repo/directory layer is rebuilt each time from module paths and the
  edge table. It's one pass, so it can't drift. Aggregate summaries survive via
  the body-hash rule `upsert_nodes` already applies.
- A symbol whose recorded `parent` is not a node is adopted by its module, so
  every node is reachable from the root. The parser misnames classes defined
  inside functions (`Outer.Inner` instead of `Outer.method.<locals>.Inner`).
  The adoption edge carries the file path, so reparsing that file clears it.
  *Follow-up:* fix the parser's scope tracking, which keeps separate class and
  function stacks.
- Module docstrings are now captured by the Python parser. Before this, module
  nodes never had one, so module summaries came only from an LLM.
- `depth` and `child_count` are recomputed for every node by BFS over `CONTAINS`.

### 5.2 Roll-up summaries

Summaries are generated bottom-up. Each aggregate node is summarized from its
children's summaries, not from raw code, so the cost scales with the number of
nodes rather than the amount of code.

| Level | Input to the summarizer |
|---|---|
| function / class | code skeleton (existing) |
| module | module docstring, plus the summaries and signatures of its top classes and functions (ranked by fan-in, cut to a token budget), plus its imports |
| directory | README in that directory if any, plus summaries of child modules and directories, plus outgoing `DEPENDS_ON` |
| repo | top of the root README, plus top-level directory summaries, plus the language mix |

**Invalidation.** An aggregate node's `body_hash` is the hash of its sorted
`(child_id, child_summary)` pairs, its own docstring and README text. When a
child summary changes, the parent becomes stale. To stop a single edit from
cascading into re-summarizing up to the repo root:
- a parent is re-queued only if at least 20% of its children's summaries
  changed, or a child was added or removed;
- otherwise it keeps the old summary, marked `summary_stale=1`, and is shown
  with a `(may be outdated)` hint.

**Free fallback (`heuristic`).** With summaries `off`, aggregates still get a
deterministic summary, for example: *"12 modules; main entry points: `serve`,
`index_repository`; depends on `store`, `parse`"*. So `browse` is useful from
the first index with no LLM involved.

*As built (phase 3):* heuristic summaries cover modules without a docstring,
folders and the repo. For example:
- `mcp/`: *"4 modules __main__, mcp, service, workspace; most used: dispatch,
  Workspace, RepoInsightService; depends on store, summarize, search"*
- repo: *"68 source files (Python 67, TypeScript 1); top level:
  src/repo_insight, tests; …"*

Private (`_`-prefixed) names are left out of "most used", and methods appear as
`Class.method`. Any docstring, LLM or agent summary takes precedence. A written
folder summary stands while its digest is unchanged, and is replaced by the
heuristic once the folder's contents change. The 20% threshold and
`summary_stale` arrive with LLM roll-ups in phase 5.

### 5.3 Traversal tools

| Tool | New/changed | Returns |
|---|---|---|
| `browse(path?)` | new | a node plus its direct children with kind, summary, child count, and top outgoing dependencies. With no argument, starts at the repo node. This is how an agent zooms in from the top. |
| `search_code(query, scope?, kind?)` | changed | `scope` (a path or name) limits search to a subtree. *(As built: no separate `level` argument; `kind` gained `directory`.)* Every hit carries a `breadcrumb` (`sample › app › auth › login`). |
| `module_map` | unchanged | kept as is for compatibility; `browse` covers the hierarchy |
| `get_node` | changed | adds `parent`, `breadcrumb` and `children` (count plus the first 10) |

The tool count stays manageable: `browse` is the only new traversal tool.

*`browse` path resolution (as built):* an exact node id always wins, because
agents browse by the fqns tools return. So `app` is the package module when one
exists, and the folder is `app/`, `./app`, an absolute path or `dir:app`. A
folder folded into its only subfolder resolves to that subfolder. An earlier
version preferred the folder for `app`, which made following child fqns loop
forever; a test now walks the whole tree by fqn.

*Browser map (as built):*
- **Layout.** The flat force layout was replaced by bottom-up circle packing
  over the containment tree. Each folder packs its modules and subfolders,
  placing each next disc beside its best-connected placed neighbours; a
  frontier of discs with free room keeps it compact.
- **Measured on this repo.** The map spans about 2,400 units instead of about
  21,000, `mcp/`'s radius went from 3,174 to 205, and discs never overlap.
- **Synthetic test.** A 600-module flat folder packs in 0.36 s at 1.2× the
  area of an ideal tight pack.
- **Zoom.** Below zoom 0.32 the page shows folder discs, their labels and
  weighted `DEPENDS_ON` lines; above it, modules, symbols and calls. Clicking
  empty space in a disc selects the innermost folder and opens a folder panel.
- **How it was checked.** No browser was available in the build session, so
  the page script was run in Node against stub DOM and canvas objects, using
  the real payload.

### 5.4 Vector store

Keep the v2 design, **exact cosine over numpy float32 matrices loaded from
SQLite**. It gains one matrix per level (`directory`, `module`, `symbol`) so
scoped and level-restricted searches don't scan irrelevant rows.

- 50k symbols × 384 dimensions ≈ 77 MB in memory and one millisecond-scale
  matmul per query. Approximate-nearest-neighbour indexes only pay off well
  beyond repo scale, and they cost rebuilds on every incremental edit.
- Beyond about 200k nodes (monorepos), the matrix loads lazily per top-level
  directory. `sqlite-vec` is the documented escape hatch, behind the same
  `Searcher` interface, and not a dependency.

**Hierarchical retrieval** (for queries without `scope`):
1. Score directory and module vectors, and take the top *k₁* parents.
2. Score symbols inside those subtrees, plus a global top *k₂* so a good match
   outside the chosen parents isn't lost.
3. Fused score = RRF(vector, lexical) + γ·parent_score + graph boost.

For symbols, embedding text includes the parent module's summary line, so
"auth" context carries down into a function named `check`.

*As built (phase 3):* folders and modules are embedded alongside symbols, into
the one existing matrix. Search excludes the repo node, filters by `kind` and
`scope` (walking parent links), and widens the candidate pool to 400 when
scoped. **Deferred:**
- Per-level matrices and the coarse-to-fine fusion above. Without an
  evaluation set there is nothing to tune γ, *k₁* and *k₂* against.
- Parent summaries in symbol embedding text. Heuristic module summaries change
  whenever a function is added, which would re-embed every symbol in the module.

### 5.5 Logic flow

The graph's edges fall into three groups:

| Group | Edges |
|---|---|
| Structure | `CONTAINS`, `IMPORTS`, `INHERITS`, `DEPENDS_ON` |
| Control flow | `CALLS` |
| Data flow | `READS`, `MUTATES`, `ACCEPTS`, `RETURNS`, `RAISES` |

A `CALLS` edge says *that* `login` calls `query`, but not *when* or *in what
order*. Logic flow adds that at two granularities. Neither adds nodes for
statements, so the graph stays at symbol granularity.

#### 5.5.1 Flow sites: annotated call, raise and mutate sites

Edges are keyed by `(src, dst, kind)`, so one edge can stand for several call
sites with different conditions. Site-level facts go in a new table, and the
edge keeps a small aggregate.

```sql
CREATE TABLE IF NOT EXISTS flow_sites (
    src        TEXT NOT NULL,       -- enclosing function
    dst        TEXT NOT NULL,       -- callee / exception class / mutated value
    kind       TEXT NOT NULL,       -- CALLS | RAISES | MUTATES | RETURNS_EARLY
    line       INTEGER NOT NULL,
    col        INTEGER DEFAULT 0,
    seq        INTEGER NOT NULL,    -- source order among this function's sites, 0-based
    guard      TEXT,                -- "not cached and user is None"; NULL = unconditional
    context    TEXT,                -- JSON list, outermost first: ["loop", "try", "with"]
    handler    TEXT,                -- for sites inside except/catch: the caught type
    is_await   INTEGER DEFAULT 0,
    deferred   INTEGER DEFAULT 0,   -- inside a lambda / callback / nested def: may not run here
    PRIMARY KEY (src, kind, line, col)
);
CREATE INDEX IF NOT EXISTS idx_flow_sites_src ON flow_sites(src, seq);
CREATE INDEX IF NOT EXISTS idx_flow_sites_dst ON flow_sites(dst, kind);
```

Aggregates added to `edges` so common queries don't need a join:
- `first_seq INTEGER`: earliest position of this callee in the caller
- `conditional INTEGER`: 1 if *every* site has a guard, loop-only or handler
  context, or is deferred; 0 if at least one site always runs when the caller
  runs
- `in_loop INTEGER`, `in_handler INTEGER`: whether any site has that context

**Extraction.** The parsers already walk every call, raise and attribute write
with tree-sitter. The walker keeps a context stack as it descends and snapshots
it at each site. No second parse is needed.

| Construct | Python | JS/TS | Recorded as |
|---|---|---|---|
| `if` / `elif` / `else` | ✓ | ✓ | guard: the condition text; `else` branches get `not (…)` of every earlier condition in the chain |
| `match` / `switch` case | ✓ | ✓ | guard: `subject == pattern` (pattern text) |
| ternary, `a and f()`, `a or f()`, `a?.f()`, `a && f()` | ✓ | ✓ | guard: the short-circuit operand (negated for `or`) |
| `for`, `while`, comprehensions, `.map`/`.forEach` callbacks | ✓ | ✓ | context `loop` (callbacks are also `deferred`) |
| `try` body / `except T` / `catch` / `finally` | ✓ | ✓ | context `try`, or `handler` with the caught type, or `finally` |
| `with` / `using` | ✓ | ✓ | context `with` |
| `await` | ✓ | ✓ | `is_await = 1` |
| nested `def`, `lambda`, arrow functions, `.then` callbacks | ✓ | ✓ | `deferred = 1` |
| early `return` / `raise` under a guard | ✓ | ✓ | a `RETURNS_EARLY` or `RAISES` site with its guard |

Rules that keep this precise and cheap:
- **Guard text is the source expression**, whitespace-normalized, nested guards
  joined with ` and `, truncated to 120 characters. It is never evaluated or
  simplified.
- **`seq` is source order, not a claim about execution order.** Inside loops or
  after early returns, the two can differ, and `context` and `guard` show that.
  Tool descriptions say "in source order".
- **Guards reset at function boundaries.** A nested function's sites belong to
  the nested function node when it has one, and are otherwise marked `deferred`.
- Unresolved or external callees still get sites, with `dst` set to the external
  marker, so a step list doesn't have gaps.
- Cost: one row per call, raise or mutate site. That is a small multiple of the
  `CALLS` edge count (to be measured on this repo in phase 4), and small for
  SQLite at repo scale.

#### 5.5.2 Flow summaries: a readable step list per function

A one-line description of how a function proceeds, stored on the node:

> checks cache → on miss queries users table → raises AuthError if no user →
> creates Session → returns it

New `nodes` columns: `flow_summary TEXT`, `flow_source TEXT`
(`heuristic | llm | agent`), `flow_body_hash TEXT`. Invalidation uses the same
body hash as `summary`.

**Which functions get one.** Only functions with enough logic to be worth it:
at least 3 flow sites, or at least 2 sites where one is conditional, or any
`handler`/`RETURNS_EARLY` site. Trivial wrappers and getters are skipped, which
keeps cost and noise down.

**Three sources, cheapest first, as with summaries.**
1. **Heuristic (free, deterministic).** Rendered from `flow_sites` in `seq`
   order: `if not cached: cache.get → query_user → raise AuthError [if user is
   None] → Session`. Always available after indexing, and the fallback for every
   mode, including `off`.
2. **LLM.** Produced in the *same request* as the node summary. The node schema
   gets an optional `flow` field, and the skeleton already keeps control flow.
   The heuristic outline is included as input, so the model rewords and
   compresses steps instead of reading raw control flow from scratch. Adds about
   20–40 output tokens per qualifying function, and is included in `--dry-run`
   estimates.
3. **Agent.** `summary_work` items for qualifying functions include
   `flow_outline` and ask for `flow`; `submit_summaries` accepts it (§7.2).

Rules for flow summaries (added to `NODE_SYSTEM`): steps joined with ` → `, at
most 7 steps, conditions as `if …` or `on …`, no restating the function name,
under 160 characters. The quality guard (§6.3) also rejects a flow summary that
names a callee not present in `flow_sites`, a cheap check against hallucinated
steps.

#### 5.5.3 Where logic flow shows up

| Surface | Change |
|---|---|
| `logic_flow(fqn)` (new tool) | `flow_summary` plus ordered steps: `[{seq, kind, target, target_summary, guard, context, handler, is_await, deferred, line}]`. Answers "what does this do, step by step, and under what conditions" without reading the body. |
| `get_node` | adds `flow` (the summary). Outgoing `CALLS` are sorted by `first_seq`, and conditional ones are marked `conditional`. |
| `what_it_calls` | each hop carries `conditional`, and the guard when there is exactly one site |
| `path_between` | each step shows its guard, e.g. `login → query_user  [if not cached]`, so "this path only exists on a cache miss" is visible |
| `explain_change` | lists the guards under which callers reach the target, plus the target's flow summary |
| `diff_impact` | flags changed lines that alter a guard or reorder sites (site guard/seq differs from the indexed version) as **behaviour changes**, even when signatures are untouched |
| search | `flow_summary` is added to FTS and to the embedding text, so "where do we retry on timeout" can match a flow like `… → on TimeoutError retries send` |
| CLI | `repo-insight flow FQN` shows data flow *and* the step list |
| browser map | conditional calls drawn dashed; node panel shows the flow summary |

`logic_flow` is the only new tool; the tool count goes to 16 with `browse`.

#### 5.5.4 As built (phase 4)

**Extraction.** No context stack is threaded through the walkers. Each site's
context is computed by climbing from its syntax node to the enclosing function
(`_flow_context` in `parse/python.py` and `parse/javascript.py`, with the shared
`parse/flow.py`). The walkers' recursion is untouched, and the cost is
proportional to nesting depth. Every construct in the §5.5.1 table is covered
for Python and TypeScript, plus `with`, `do … while`, and `.find`/`.some`-style
callbacks. JS boundaries follow the walker's own rule: a named function (or one
assigned to a variable) is its own node; an anonymous one is `deferred`.

**Model.**
- `FlowContext` rides on `CallEdge` and `AttrWrite`. A new `ExitSite` records
  `raise`/`throw`, and `return`s that are guarded or inside a block. An
  unconditional final return is not a step.
- `FlowSite.dst` is resolved exactly like the matching edge (a RAISES target
  goes through `resolve_type_name`), so aggregates attach by `(src, dst, kind)`.
- The `flow_sites` table keeps `file_path`, so reparsing a file replaces its sites.
- A site is conditional when it has a guard, is deferred, or sits in a loop or
  handler. `try`, `finally` and `with` don't make it conditional.

**Outlines** (`logic_flow.py`).
- **Qualifies:** at least 3 steps, or 2 with one conditional, or any handler or
  early-return step.
- **Filtered out:** built-ins, logging, built-in methods on unresolved receivers
  (`path.strip`), a call already shown inside a later guard, and the exception
  constructor on a `raise` line.
- **Format:** consecutive steps under the same prefix are grouped
  (`each on AuthError: connect`), capped at 240 characters.
- **On this repo:** 398 of about 900 functions get one.
- **Written step lists (LLM or agent):** they survive reparsing through
  `snapshot_flow_summaries`, as long as the body hash holds.

**`diff_impact` behaviour changes.** Not "site guard differs from the indexed
version": the index refreshes itself, so it always reflects the working tree. The
diff's base and new versions of each changed function are parsed from git
(`git show`, and the working tree for uncommitted diffs), and their step
sequences are aligned with `difflib.SequenceMatcher`. Unmatched steps are then
paired by `(kind, target)`, giving `condition_changes`, `reordered`,
`steps_added` and `steps_removed`. A cosmetic edit reports nothing. A function
new in the diff is skipped.

**Deferred.**
- *Flow summaries in search.* Heuristic outlines are call names already covered
  by edges, and adding them to FTS needs a `nodes_fts` rebuild. Revisit with
  LLM-written flows in phase 5.
- *Callers inside nested functions.* The parser attributes their calls to the
  bare inner name, which doesn't match the node's `<locals>` qualname. This is
  the same scope-tracking follow-up noted in §5.1.

---

## 6. Summary backends

### 6.1 Configuration

All TOML reading and writing goes through `tomlkit`, a small pure-Python
dependency that keeps comments when editing. It also removes the need for a
`tomli` shim on Python 3.10.

Precedence, highest first: CLI flags → environment variables → project config
`.repo-insight/config.toml` → user config
`~/.config/repo-insight/config.toml` (`%APPDATA%` on Windows) → defaults.

```toml
[summaries]
mode = "local"                     # off | api | local | agent
levels = ["symbol", "module", "directory", "repo"]
edges = true
max_cost_usd = 5.0                 # api: refuse runs estimated above this
max_agent_nodes_per_session = 300  # agent: hard ceiling

[summaries.api]
provider = "anthropic"             # anthropic | openai | openai-compatible
model = "claude-haiku-4-5"
# base_url = "https://…"           # for openai-compatible

[summaries.local]
runtime = "auto"                   # auto | ollama | llamacpp
model = "auto"                     # or an explicit tag / GGUF repo
keep_running = false

[embeddings]
backend = "auto"                   # auto | fastembed | remote | none
```

API keys are **never** written to config. They come only from the environment
(`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `REPO_INSIGHT_SUMMARY_KEY`).

### 6.2 Deciding what is feasible

`repo_insight/compute.py`, with no heavy dependencies:

**Hardware probe**
- NVIDIA: `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader`
- AMD: `rocm-smi --showmeminfo vram --json`
- Apple Silicon: `sysctl hw.memsize` plus `uname -m == arm64`. Unified memory,
  budget about 65% of RAM.
- RAM: `/proc/meminfo`, `sysctl`, or `GlobalMemoryStatusEx` on Windows
- CPU cores: `os.cpu_count()`

**Model tiers** (defaults; the table lives in data so it can be updated without
code changes):

| Usable VRAM / unified memory | Ollama tag | GGUF (llama.cpp) |
|---|---|---|
| ≥ 22 GB | `qwen3-coder:30b` (MoE, 3B active) | `Qwen3-Coder-30B-A3B-Instruct` Q4_K_M |
| ≥ 10 GB | `qwen2.5-coder:14b` | `Qwen2.5-Coder-14B-Instruct` Q4_K_M |
| ≥ 6 GB | `qwen2.5-coder:7b` | `Qwen2.5-Coder-7B-Instruct` Q4_K_M |
| CPU only, ≥ 16 GB RAM | `qwen2.5-coder:3b` | `Qwen2.5-Coder-3B-Instruct` Q4_K_M |
| less | local mode not offered | — |

**Feasible means fast enough, not just fits in memory.** After the model loads,
a 10-second calibration call measures tokens per second. The estimated total
time is `pending_input_tokens / prefill_tps + pending_output_tokens / decode_tps`.
`init` shows that number. If it exceeds `local.max_minutes` (default 60), the
option is shown as not recommended, with a suggestion to use `--limit` or to
summarize only modules and directories.

**API estimate:** the existing `estimate_cost`, extended to aggregate levels,
and checked against `max_cost_usd`.

**Agent estimate:** skeleton tokens plus prompt overhead plus output, per batch.
Shown as tokens, since pricing depends on the agent's plan.

### 6.3 Local runtime: Ollama and llama.cpp

`summarize/local.py` provides a single `LocalRuntime` that produces a
`SummaryBackend`.

```
runtime = auto
  ├─ Ollama reachable at OLLAMA_HOST (GET /api/version)?          → use it
  ├─ `ollama` binary on PATH?                                    → start `ollama serve`, use it
  ├─ llama_cpp importable (pip install 'repo-insight[local]')?   → in-process llama.cpp
  └─ neither → offer: "install Ollama (link)" or "pip install 'repo-insight[local]'"
```

**Managed Ollama lifecycle**
1. If the server isn't running, start `ollama serve` as a child process with
   output to `.repo-insight/logs/ollama.log`, and poll `/api/version` for up to 30s.
2. If the model isn't in `/api/tags`, call `POST /api/pull` with streaming and
   show download progress. Ask first, with the size shown, unless `--yes`.
3. Summarize through the existing `OpenAICompatibleBackend` at
   `http://127.0.0.1:11434/v1`. Requests set `keep_alive` so the model stays
   loaded for the whole run.
4. Clean up: if Repo-Insight started the server and `keep_running = false`,
   terminate it. Otherwise send `keep_alive: 0` to unload the model and leave a
   user-run server untouched.

**In-process llama.cpp**
- Optional extra: `local = ["llama-cpp-python>=0.3", "huggingface-hub>=0.24"]`.
  The README documents the GPU build flags (`CMAKE_ARGS="-DGGML_CUDA=on"`, Metal
  is on by default on macOS).
- Models download with `hf_hub_download` into the Hugging Face cache, shared with
  other tools.
- `LlamaCppBackend.complete_json` calls `Llama.create_chat_completion` with
  `response_format={"type": "json_object", "schema": …}`. llama.cpp enforces
  this through its grammar, so local output is schema-valid, which is more
  reliable than Ollama's prompt-based JSON.
- `n_gpu_layers=-1` when a GPU was detected. Context is sized to the batch
  (8192 tokens is enough for 12 skeletons).
- No server process, so nothing to clean up.

**Quality guard (all backends, stronger for local).** Summaries are rejected
and the node re-queued once (then stored with `summary_source="llm-lowconf"`)
when a summary:
- is empty or longer than 200 characters,
- starts with filler ("This function", "A helper"),
- merely repeats the symbol name,
- or comes back with an id that wasn't in the batch.

Flow summaries are also rejected (and replaced by the heuristic outline) when
they have more than 7 steps or name a callee that isn't in the function's
`flow_sites` (§5.5.2).

### 6.4 API backends

- `anthropic`: existing. ~~Change the default model for bulk runs to
  `claude-haiku-4-5`.~~ *(Dropped in phase 5.)* The default stays
  `claude-opus-5`: picking a cheaper model is the user's decision, not a silent
  default. The CLI shows the per-level estimate before any request and suggests
  `--model claude-haiku-4-5` in its help. On this repo a full run estimates
  about $2.12 on Opus 5, or $0.38 for symbols alone on Haiku 4.5.
- `openai`: new. Picks up `OPENAI_API_KEY` automatically and uses the
  structured-output `json_schema` response format.
- `openai-compatible`: existing (`REPO_INSIGHT_SUMMARY_URL`).
- `auto` never selects a paid API without `mode = "api"` in config or an
  explicit flag. The presence of a key alone is not consent.

#### 6.6 As built (phase 6) — the local runtime

`compute.py` and `summarize/local.py`, wired into the CLI.

- **Hardware.** NVIDIA via `nvidia-smi` (largest GPU wins), AMD via
  `rocm-smi --json`, Apple silicon as unified memory (65% budget), otherwise RAM
  (55%) and cores. Nothing raises: unreadable output leaves zeros.
- **Model tiers**, verified against the registries on 2026-09-18 rather than
  recalled: Ollama's `qwen3-coder:30b` (19 GB), `qwen2.5-coder:14b` (9 GB),
  `:7b` (4.7 GB), `:3b` (1.9 GB).
  - **Changed from the design:** `Qwen3-Coder-30B-A3B-Instruct-GGUF` is not
    publicly downloadable (HTTP 401), so llama.cpp tops out at 14B unless
    `summaries.local.model_path` points at a file. Ollama still offers the 30B.
  - The 7B and 14B need a GPU (a 7B on CPU is too slow to suggest), so a
    CPU-only machine is offered the 3B. The 14B's floor is 11 GB, not 10: 9 GB
    of weights plus context does not fit a 16 GB Apple machine.
  - Qwen's Q4_K_M files are **split into shards** (`…-00001-of-00002.gguf`), so
    the downloader fetches every shard and hands llama.cpp the first.
- **Runtimes**, in order: a server the user already runs (never started or
  stopped here); Ollama (started if installed but not running, model pulled with
  progress, held with `keep_alive` for the run, unloaded after, and the server
  stopped only if we started it); llama.cpp in-process, whose grammar enforces
  the JSON schema.
- **Feasibility is measured, not guessed.** `measure_rate` times one small
  request against the loaded model; `estimate_minutes` counts input and output
  tokens at that rate (pessimistic: prompt processing is faster than
  generation). Over `summaries.local.max_minutes` (60) the run is refused unless
  `--yes`. A download is confirmed first, with its size; without a terminal,
  `--yes` is required.
- **Verification.** 41 tests with fakes for the probes, the tier table, the
  Ollama lifecycle (start, pull progress, keep-alive, unload, stop only what we
  started), planning, sharded GGUF download, the llama.cpp request shape, and
  the CLI. **Not run:** the real run (`tests/test_local.py::test_a_real_local_run`,
  marked `slow`) — this machine has no GPU, no Ollama and no llama.cpp, so the
  runtime has never talked to a real model.

#### 6.5 As built (phase 5)

**Choosing** (`summarize/modes.py`).
- **Settings:** `SummarySettings` is resolved from flags → environment → repo
  config → user config. With no `mode` anywhere, `build_backend` returns
  nothing, even with an API key set (tested).
- **Legacy environment variables:** `REPO_INSIGHT_SUMMARY_BACKEND` maps
  `anthropic` → `api`, `openai` → `local` and `none` → `off`. A bare
  `REPO_INSIGHT_SUMMARY_URL` implies `local`.
- **Unavailable modes:** `local` without a URL, `agent` (arrives in phase 7) and
  a provider missing its model or key return a one-line reason; nothing is sent.
- **Credentials:** Anthropic credentials are checked when the client is built,
  via the SDK's public `api_key` / `auth_token` / `credentials`, the last of
  which covers `ant auth login` profiles. Otherwise the SDK raises a bare
  `TypeError` only at request time, and every batch would fail the same way.
- **CLI:** `repo-insight config get|set` writes the choice; secrets are refused.

**Anthropic backend** (`summarize/llm.py`), checked against the current Claude
API reference.
- **Request:** `output_config.format` with a JSON schema, and `effort: "low"`
  *only where accepted*. Haiku 4.5 and Sonnet 4.5 reject `effort`, so
  `--model claude-haiku-4-5` failed on every request before this phase.
- **Fallbacks:** Opus 5 and Fable 5/5.1 go through `client.beta.messages.create`
  with `fallbacks="default"` and the `server-side-fallback-2026-07-01` beta, so a
  classifier refusal is retried on Anthropic's recommended fallback model
  server-side.
- **Thinking:** left at the model default (adaptive on Opus 5). `max_tokens` is
  16,000 because thinking counts against it.
- **Stop reasons:** `refusal` and `max_tokens` fail the batch instead of
  yielding unparseable JSON.
- **Errors:** authentication, permission, not-found and bad-request errors are
  fatal and stop the run at once. Rate-limit, 5xx and connection errors fail
  one batch. The client retries 5 times.
- **Pricing:** `claude-fable-5-1` added.
- **Not done:**
  - *Prompt caching.* The system prompts are about 150–250 tokens, below every
    current model's cacheable minimum (512 on Opus 5, 4,096 on Haiku 4.5), and
    caching the per-batch content would pay the write premium with no reads.
  - *Message Batches API* (50% cheaper, asynchronous up to 24 hours). A good fit
    for large one-off runs, but it changes the run's shape (submit, poll,
    resume) and is rejected with server-side `fallbacks`. Left as a follow-up
    `--batch` option.

**OpenAI backend.** Hosted OpenAI uses `response_format: json_schema` with
`strict: true` and `max_completion_tokens`. It has **no default model**: model
names couldn't be verified here, so `--model` is required. Local servers keep
the `json_object` path with the schema's shape spelled out in the prompt. HTTP
400/401/403/404 are fatal, and `finish_reason: length` fails the batch.

**Pipeline** (`summarize/__init__.py`, `summarize/rollup.py`,
`summarize/quality.py`).
- **Order:** symbols (with step lists) → significant edges → modules (those
  defining something, skipping test and docstring-summarized ones unless
  `--rewrite-docstrings`) → folders by depth, deepest first, each depth fetched
  after the one below was written → repo. Roll-up requests carry children's
  written summaries, or their generated outlines marked as such, plus READMEs,
  imports and `DEPENDS_ON`.
- **Step lists:** functions already summarized (e.g. by a docstring) are still
  queued *for their step list only*; their summary is left alone. Once a model
  has seen an outline and offered nothing that passes `check_flow`, the outline
  is stored as `heuristic-kept` and not sent again until the body changes.
  Without this, those functions were re-sent and billed on every run; a test
  caught it.
- **Quality:** the first rejection is asked again with the reason; a second is
  stored as `llm-lowconf`, and only `--retry-lowconf` requeues those.
- **Cost:** `estimate_plan` gives items and tokens per level. The run is
  refused if the estimate exceeds `max_cost_usd` (default $5), and stops between
  batches once the measured cost passes it. Unknown prices leave the cap
  unchecked, and the CLI says so. Thinking tokens are not in the estimate.
- **Staleness:** a folder or repo summary is written with `summary_basis` (child
  → summary hash), and the digest is recomputed so the next index sees it as
  current. `build_hierarchy` keeps it marked `summary_stale` while fewer than
  20% of children changed *relative to the basis*, so drift accumulates, and
  replaces it with the generated outline when a child is added or removed or
  the threshold is crossed. Schema v6 adds the two columns (no reparse).
- **Module summaries** still follow the file's content hash: editing the file
  queues the module again, which is one small request.

**Verification.** Every request shape, error class, mode rule, quality check,
the roll-up order and basis, the stale rule, the budget and fatal stops, and
the CLI are tested against fake clients (no network). The live run is
`tests/test_summary_modes.py::test_a_real_run_on_the_sample_repo` (marked
`llm`). It **has not been run**: this machine has no Anthropic credentials, and
it spends real (small) money.

---

## 7. Agent-written summaries

### 7.1 Why tools rather than MCP sampling
MCP `sampling/createMessage` would let the server borrow the agent's model
directly. Client support was always uneven, and protocol 2026-07-28 deprecates
Sampling (SEP-2577), so it is **not used at all**. *(Revised in phase 2; the
earlier plan used it as an enhancement.)* The path is a work queue the agent
processes with its own reasoning.

### 7.2 Tools

These tools are only listed when `mode = "agent"`, so they don't take up agent
context otherwise. When summaries are `off`, `summarize_repo` explains how to
enable them.

| Tool | Behaviour |
|---|---|
| `summary_work(limit=12, level?)` | Returns a batch of the highest-priority stale nodes: `{id, kind, signature, breadcrumb, code_skeleton or child_summaries, flow_outline?, lease}`. `flow_outline` (the heuristic step list, §5.5.2) is present only for functions that qualify for a flow summary, and asks for `flow` back. Order: symbols first (by fan-in), then modules, directories and repo, so roll-ups always see fresh children. The `lease` (body_hash plus expiry) prevents two sessions from doing the same work. Includes `remaining` and `session_budget_left`. |
| `submit_summaries(items)` | `items: [{id, summary, flow?, lease}]`. Validates each summary with the §6.3 quality guard, rejects stale leases, and stores accepted summaries with `summary_source="agent"` and `summary_model` taken from the MCP client's `clientInfo`. Returns per-item accepted or rejected with a reason. |
| `store_summary` | kept for opportunistic single writes after the agent reads code |

`max_agent_nodes_per_session` is enforced on the server side.

### 7.3 Prompts

- `summarize_repo`: "Summarize up to N pending nodes. Loop: call
  `summary_work`, write one-line summaries following these rules…, then
  `submit_summaries`, until `remaining == 0` or the budget is used up. Report
  progress." Clients that expose MCP prompts as slash commands show this as a
  one-click action (for example `/mcp__repo-insight__summarize_repo` in Claude
  Code).
- `onboard`: "Use `browse` from the root and give me a tour of this codebase."

`repo-insight summarize --mode agent` can't drive the agent itself. It prints
the queue size, the token estimate, and the exact prompt or slash command to run
in each detected agent.

### 7.4 As built (phase 7)

`summarize/agent.py`, plus two handlers in `mcp/service.py`, the tool and prompt
lists in `mcp/__init__.py`, and CLI guidance.

- **Offered only in agent mode.** `summary_work`, `submit_summaries` and the
  `summarize_repo` prompt are listed only when the server's repository has
  `summaries.mode = "agent"`. The mode is read when the server starts, so
  changing it means restarting the server (the CLI says so). `onboard` is always
  listed. Calling a hidden tool anyway returns an error with the command that
  enables it. The earlier plan had `summarize_repo` explain how to enable when
  off; it isn't listed at all instead.
- **Order.** Only the lowest level with work left is handed out: symbols
  (including functions needing only a step list, marked
  `summary_needed: false`), then modules, then folders one depth at a time,
  deepest first, then the repo. Folder items carry their modules' new
  summaries (tested). Each response includes the level's `rules`, `remaining`
  and `session_budget_left`. `breadcrumb` was dropped from items; `file` and the
  `contains` lists carry location instead.
- **Leases.**
  - Stored in the `summary_leases` table (`CREATE TABLE IF NOT EXISTS`, no
    schema bump), so separate server processes on one repo share them.
  - A lease lasts 15 minutes and records the body hash, or for a folder or the
    repo its children digest, at hand-out.
  - A summary for changed code is refused. An expired lease is re-issued to the
    next session and the old one refused.
  - When everything left at a level is leased elsewhere, `summary_work` returns
    `status: waiting` with `retry_after_seconds`.
- **Checks.** The same `check_summary` / `check_flow` as generated summaries. A
  rejected item keeps its lease and can be fixed and resubmitted. Submitting an
  item without `flow` marks its outline `heuristic-kept`, so it isn't offered
  again. Accepted summaries are stored with `summary_source = "agent"` and
  `summary_model` set to the client's self-reported name (from the initialize
  handshake, or per-request `clientInfo` metadata on 2026-07-28).
- **Budget.** `summaries.max_agent_nodes_per_session` (default 300), counted per
  server session. Items are capped to what is left, then `done` with the reason.
- **CLI.** `summarize --mode agent` shows the plan without edges (agents write
  nodes only), says whether agent mode is saved (exit 1 if not, since the server
  won't offer the tools), and prints how to start: `/mcp__repo-insight__summarize_repo`
  for Claude Code, a plain request sentence for other registered agents.
- **Verification.**
  - `tests/test_agent_summaries.py` (18 tests) walks an agent through the whole
    map via `dispatch`, bottom-up to the repo, and covers rejection and fix,
    invented steps, missing, stale and expired leases, two sessions, the session
    limit, and gating.
  - The real stdio server is tested showing tools and prompts only in agent
    mode, with a submission recorded under the client's name.
  - **Manual run in Claude Code (2026-09-18).** Claude Code drove the real
    server over MCP and wrote 20 summaries of this repository in two batches,
    stored as `agent` with `summary_model = "claude-code"`, including three
    step lists. Both checks fired on real submissions: a filler opening ("This
    function builds…") and a step list naming `param_types`, a field rather
    than a call — the rules say to name only calls from the outline. Both were
    fixed and accepted on resubmission with the same lease, and no leases were
    left outstanding.
  - **Found by that run:** a rejected item counted against the session budget
    anyway, when part of it (its summary) had been stored before its step list
    was rejected. Two fixes therefore cost 22 of a 20-item budget. Now only
    fully accepted items count, so a fix never costs budget twice.
  - **Not yet done:** a manual run in Codex (not installed on the build machine).

---

## 8. Storage and migration

*As built (phase 4):* **v4 → v5** adds the flow columns and `flow_sites`. Flow
can only come from the parser, so the migration clears every file's content hash
and index time. The next CLI index reparses everything, and a running MCP server
sees every file as changed. Symbol summaries and written step lists carry over
through the indexer's snapshots (tested). Embeddings of reparsed nodes are
rebuilt once. Migrations now add all missing columns before running any step,
because the v3 → v4 hierarchy build already writes v5 edge columns.

*As built (phase 3):* the store was already at schema **v3**, so the hierarchy
migration is **v3 → v4** (`store/__init__.py: _migrate_3_to_4`). It adds `depth`
and `child_count`, then runs `build_hierarchy` on the stored modules. No
reparse, so every summary and embedding is kept (tested). Any other old version
still asks for `--rebuild`. The columns below, other than those two, arrive
with their phases as further migrations.

- Planned: `meta.schema_version` goes 2 → 3.
- Migration on open: add node columns `depth`, `child_count`, `summary_stale`,
  `flow_summary`, `flow_source` and `flow_body_hash`; add edge columns
  `first_seq`, `conditional`, `in_loop` and `in_handler`; add tables
  `summary_leases(node_id, lease, expires_at)` and `flow_sites` (§5.5.1). Then
  run a **structural** reindex that adds directory and repo nodes and fills
  `flow_sites`. That means every file is reparsed once, since sites come from
  the parser. Existing symbol summaries and
  embeddings are kept because their body hashes are unchanged.
- An unknown future version gives a clear error and suggests
  `repo-insight index --rebuild`.

---

## 9. Package layout

```
src/repo_insight/
  agents/            __init__.py (registry, generic snippets), base.py (host, spec,
                     JSON/TOML formats, file connector), claude_code.py, codex.py,
                     editors.py (Cursor, VS Code, Gemini CLI, Windsurf)
  config.py          layered TOML config
  compute.py         hardware probe, model tiers, feasibility estimates
  hierarchy.py       directory/repo nodes, aggregate edges, depth and child counts
  flow.py            flow_sites → edge aggregates, heuristic step outlines, guard diffing
  parse/             python.py and javascript.py gain the context stack (§5.5.1)
  summarize/
    rollup.py        module / directory / repo summarization plus heuristic fallback
    local.py         LocalRuntime: Ollama manager, llama.cpp backend
    quality.py       summary validation
    work_queue.py    leases for agent mode
  init.py            interactive init / doctor flows
```

Optional extras become `js`, `embed`, `llm` (Anthropic and OpenAI SDKs),
`local` (llama.cpp and huggingface-hub), and `all`. Core dependencies gain only
`tomlkit`.

---

## 10. Delivery plan

Each phase is mergeable on its own, has tests, and leaves `pytest` green.

| # | Phase | Contents | Done when |
|---|---|---|---|
| 0 ✅ | Hygiene | Recreate venv; delete stale `.claude/settings.json` and `.claude/mcp.json`; fix `.mcp.json` command; add `.claude/` to `.gitignore` except shared files | 260 tests pass locally; the MCP server connects in Claude Code |
| 1 ✅ | Config + connectors | `config.py`; `agents/` with Claude Code, Codex, Cursor, VS Code, Gemini, Windsurf, generic; `connect` command; `install-mcp` prints generic config | Fixture tests for each connector's file merge; `connect --dry-run` diffs; manual check in Claude Code and Codex |
| 2 ✅ | Server robustness | Port to `mcp` 2.x and require `>=2.2,<3`; repo resolution (`repo` argument → `--repo` → start directory; Roots dropped as deprecated); index on first use; stale-index auto-refresh; server `instructions`; unpinned user entries | A fresh repo plus a user-scope registration answers `search_code` with no manual `index` |
| 3 ✅ | Hierarchy | directory and repo nodes; `DEPENDS_ON`; schema v3→v4 migration; heuristic roll-ups; module docstrings; `browse` (tool and CLI); scoped, `kind: directory`, breadcrumbed search; viewer folder zoom with packed folder layout | `browse()` from root reaches every symbol; migration keeps v2 summaries |
| 4 ✅ | Logic flow | parser context (Python, JS/TS, climbing from each site); `flow_sites`; edge aggregates; heuristic flow outlines; `logic_flow` tool; guards in `get_node` / `what_it_calls` / `path_between` / `explain_change`; guard-change detection in `diff_impact`; dashed conditional edges in viewer | Fixture tests for every construct in §5.5.1; a heuristic outline for every qualifying function after a plain `index` |
| 5 ✅ (live API run pending credentials) | Summary modes | layered `mode`; roll-up LLM summarization; LLM flow summaries in the same request; quality guard (including the flow callee check); OpenAI backend; ~~Haiku default~~ (kept Opus 5, estimate shown); `max_cost_usd` | `summarize --dry-run` gives estimates for every level including flow; API run completes on a fixture repo (marked `llm`) |
| 6 ✅ (real GPU run pending hardware) | Local runtime | `compute.py`; Ollama manager; llama.cpp backend; calibration; `[local]` extra | Mocked-HTTP tests for the Ollama lifecycle; one real run on a GPU machine (marked `slow`) |
| 7 ✅ (manual agent runs pending) | Agent summaries | `summary_work` / `submit_summaries` (including `flow`); leases; `summarize_repo` and `onboard` prompts | Round-trip test through `dispatch`; manual run in Claude Code and Codex |
| 8 ✅ | `init` + `doctor` + docs | interactive flow wiring phases 1–7; README rewrite around agent-neutral setup; CI matrix adds macOS and Windows | A new user completes pip install → init → an agent query in under 2 minutes |

Suggested order: 0 → 1 → 2 (usable by any agent) → 3 → 4 (the map, with free
logic flow) → 5 → 7 → 6 → 8. Logic flow comes before summary modes because its
heuristic layer needs no LLM, and LLM flow summaries build on its outlines.
Agent summaries come before local runtime because they need no hardware work and
reuse phase 5's queue and roll-ups.

---

## 11. Testing strategy

- **Connectors:** a temporary `HOME` and project directory with realistic
  existing configs (other servers, comments, and, for VS Code, JSON with
  comments). Assert merge, idempotence, removal and backup. CLI-path tests stub
  `shutil.which` and `subprocess.run`.
- **Hierarchy:** fixture trees for src layout, JS `index.ts` next to directories,
  single-child chains, and namespace packages. Assert ids, depth, collapse, and
  the `CONTAINS` closure.
- **Logic flow:** one fixture per construct in the §5.5.1 table, for both
  Python and TS. Assert guard text (including `else` negation and nested `and`
  joining), `context` order, `handler` type, `deferred` for callbacks, `seq`
  order, and the `conditional` aggregate when one callee has both guarded and
  unguarded sites. Golden-file tests for heuristic outlines. A `diff_impact`
  test where only a guard changes.
- **Roll-ups:** a fake backend records inputs. Assert bottom-up ordering, hash
  invalidation, and the 20% threshold.
- **Local runtime:** `compute.py` probes read captured command output from
  fixtures. The Ollama manager runs against an in-process fake HTTP server.
  llama.cpp tests are marked `slow` and skipped without the extra.
- **Agent queue:** lease expiry, stale lease rejection, budget ceiling, quality
  guard rejections.
- **Markers:** `llm` and `slow` stay out of default CI, which must remain
  network-free.

---

## 12. Risks and open questions

| Risk | Mitigation |
|---|---|
| Agent config formats change | Agent CLIs first; fixture tests; `doctor` checks registrations still parse; generic snippet as fallback |
| Local 3B–7B summaries are weak | Skeleton plus docstring context, grammar-constrained JSON (llama.cpp), quality guard, `llm-lowconf` source so a stronger backend can overwrite later |
| llama-cpp-python GPU builds fail in pip | Ollama is preferred under `auto`; documented `CMAKE_ARGS`; prebuilt-wheel index URLs in README |
| Agents read `seq` as guaranteed execution order | Documented as source order in tool descriptions; loop, handler and deferred context always returned alongside it |
| Guard text is long or unreadable (complex boolean expressions) | Truncated to 120 characters with `…`; flow summaries (LLM or agent) rephrase them; raw text stays available in `logic_flow` |
| LLM flow summaries invent steps | Heuristic outline as input; callee check against `flow_sites`; fall back to the outline on rejection |
| Roll-up cascades on every edit | 20% change threshold plus `summary_stale` marker |
| Agent mode burns tokens unexpectedly | Tools listed only in `agent` mode, per-session ceiling on the server, token estimate before starting |
| Large monorepos | Lazy per-subtree matrices; `sqlite-vec` escape hatch; `index` include/exclude globs in config |

**Open questions**
1. Should `init` add `.repo-insight/` to `.gitignore` by default, or offer to
   commit `graph.db` so teammates share summaries? Proposed default: ignore it,
   with `--share` to commit only summaries as a portable `summaries.jsonl`.
2. ~~Minimum Python~~: resolved. `tomlkit` handles TOML on 3.10, so 3.10 stays.
3. Telemetry: none is planned. Confirm.

---

## 13. As built: phase 8, and what is still unverified

**`init` and `doctor`** (`init.py`).
- `repo-insight init` indexes (with the hierarchy and logic flow), embeds when a
  backend exists, finds agents and registers the ones accepted, then asks who
  writes summaries. Every question has a flag (`--yes`, `--agents`,
  `--summaries`, `--model`). The default answer to the summaries question is
  `off`, and an unattended run with no `--summaries` saves no mode at all, so
  nothing that spends money or tokens is ever chosen for the user (tested).
  Running it twice changes nothing.
- The design's `init` showed a time estimate for `local` and a token estimate
  for `agent` in the menu. As built it shows the API cost only: the local
  estimate needs a loaded model to measure, and `summarize` shows both when run.
- `repo-insight doctor` reports the index (and files changed since), each
  agent's registration (including one pointing at an interpreter that no longer
  exists), search, and the summary mode's readiness (credentials for `api`, a
  runtime for `local`), each with the command that fixes it. Exit code 1 when
  anything needs attention. A registered agent is reported even when it is not
  installed on this machine; a test caught the first version hiding those.
- **Acceptance, measured:** fresh virtual environment → `pip install` (10 s, warm
  pip cache) → `init` (0.2 s) → first agent query over MCP (0.2 s). About 10
  seconds against a two-minute target; a cold network will be slower. It also
  confirmed a non-editable install ships `schema.sql` and the viewer template.
- **README** rewritten around `init`. It says the package is **not on PyPI**
  (checked: 404) and gives the git install instead of a command that would fail.
- **CI** adds macOS, and Windows as a non-gating job: Windows has never been run,
  so it reports without blocking until someone confirms it passes.

**Still unverified, in one place:**

| What | Why | How to close it |
|---|---|---|
| Hosted-API summaries against the real API | no Anthropic credentials on the build machine | `pytest -m llm` (a few cents) |
| Local runtime against a real model | **closed 2026-09-21** for Ollama on CPU (`qwen2.5-coder:3b`): `pytest -m slow` passes, and it found hardening findings 24 to 26. Still never run: a GPU that works, llama.cpp in-process, macOS | the same test on a machine with a working GPU; `pip install 'repo-insight[local]'` |
| Agent summaries in Codex | Codex not installed | run the `summary_work` loop there |
| Browser map's actual appearance | no browser in the build session; the page script was run in Node against stand-in objects | open `repo-insight ui .` |
| Windows | no machine | the non-gating CI job |
| OpenAI provider | model names could not be verified, so it has no default | run once with `--provider openai --model <id>` |

**Known follow-ups:** the parser misnames classes defined inside functions and
attributes calls in nested functions to the wrong name (worked around in the
hierarchy, §5.1); flow summaries are not yet searchable (§5.5.4); a `--batch`
option for the Message Batches API (§6.5); per-level vector matrices and
coarse-to-fine retrieval, which need an evaluation set first (§5.4).

