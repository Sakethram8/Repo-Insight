# Repo-Insight

A Graph-RAG map of a codebase: every function, class and module, the relationships
between them, and a one-line summary of what each one does and what flows across
each edge. Built for coding agents to query over MCP, and for people to read in a
browser.

A call graph tells you `login` calls `query`. This tells you *login authenticates
a user and returns them*, that it *reads DATABASE_URL from config*, *returns a
User*, *raises AuthError*, and that changing it puts `api.handler` and one test at
risk.

```
repo → tree-sitter → resolved graph → summaries → SQLite
                                                    ├── MCP server  (agents)
                                                    ├── CLI         (you, in a terminal)
                                                    └── HTML map    (you, in a browser)
```

**No infrastructure.** Storage is a single SQLite file inside the repo. No Docker,
no daemon, no vector database, no GPU. Search, the graph, the MCP server and the
browser map all work offline with no API keys; embeddings and LLM summaries are
optional upgrades.

---

## Install

Not on PyPI yet, so install from the repository:

```bash
pip install git+https://github.com/Sakethram8/Repo-Insight          # core: index, graph, search, MCP, browser map
pip install 'repo-insight[js] @ git+https://github.com/Sakethram8/Repo-Insight'   # + JavaScript / TypeScript
```

Other extras, added the same way: `embed` (semantic search: ONNX, ~150 MB, no
torch), `llm` (summaries from a hosted model), `local` (summaries from llama.cpp
on this machine), `all`. From a checkout: `pip install -e '.[js,dev]'`.

Python 3.10+. Works with any coding agent that speaks MCP.

## Set up a repository

```bash
cd my-project
repo-insight init
```

One command: it builds the map, finds the coding agents on your machine (Claude
Code, Codex, Cursor, VS Code, Gemini CLI, Windsurf) and offers to register with
them, then asks who should write summaries — where the free answer, *nobody*, is
the default. That's it; your agent can query the map.

```
Repo-Insight · my-project
  ✓ indexed 412 files · 3904 symbols · 11230 relationships (4.1s)
  found: Claude Code, Codex
  register Repo-Insight with them? [Y/n]
  ✓ Claude Code: created .mcp.json (project)
  ✓ Codex: created .codex/config.toml (project)

  Summaries (optional). 2871 things have no written summary; the map already
  has docstrings and generated outlines.
    off     keep those, write nothing                       free
    api     a hosted model (claude-opus-5)                  about $6.10
    local   a model on this machine                         free, slower
    agent   your coding agent writes them                   its tokens
  choose [off/api/local/agent [off]]
```

Unattended: `repo-insight init --yes --agents claude,codex --summaries off`.
Without `--summaries`, an unattended run never picks a mode that spends anything.

```bash
repo-insight doctor                     # what works, what doesn't, and the fix for each
repo-insight search "where are sessions validated"
repo-insight browse                     # walk the map from the top
repo-insight show app.auth.login        # summary, signature, every relationship
repo-insight ui .                       # interactive map in your browser
```

## Use it from a coding agent

`init` registers for you; `connect` is the same step on its own.

`connect` finds the coding agents on your machine and adds Repo-Insight to each
one's MCP configuration:

| Agent | Project scope | User scope |
|---|---|---|
| Claude Code | `.mcp.json` | `claude mcp add -s user` |
| Codex | `.codex/config.toml` | `~/.codex/config.toml` |
| Cursor | `.cursor/mcp.json` | `~/.cursor/mcp.json` |
| VS Code | `.vscode/mcp.json` | user `mcp.json` |
| Gemini CLI | `.gemini/settings.json` | `~/.gemini/settings.json` |
| Windsurf | — | `~/.codeium/windsurf/mcp_config.json` |

```bash
repo-insight connect --dry-run                  # show the diff first
repo-insight connect --agent codex --scope user
repo-insight connect --list                     # what is installed and registered where
repo-insight connect --agent cursor --remove
```

It merges into existing files without touching other servers or settings,
keeps TOML comments, backs up each file once (`*.repo-insight.bak`), and never
rewrites a JSON file that contains comments. For those, it prints the entry to
paste instead. Set a default scope with `agents.scope` in
`.repo-insight/config.toml` or `~/.config/repo-insight/config.toml`.

For any other MCP client, `repo-insight install-mcp` prints the stdio config as
JSON and TOML.

**No setup per repository.** A user-scope entry works in every project:

- **Which repository.** The server uses the project it was started in (the
  nearest indexed directory or git checkout). An agent can also name another
  one with the `repo` argument that every tool accepts, as long as you have set
  that repository up (`repo-insight init` there) or listed its parent folder
  under `server.allowed_roots` in `~/.config/repo-insight/config.toml`. The
  server won't index or read a directory just because an agent asked.
- **First use.** If there's no index yet, the first call builds it. Small
  repositories answer straight away; larger ones return
  `"status": "indexing"` until the map is ready.
- **Staying current.** When files change, the map refreshes itself in the
  background. `reindex` is rarely needed.

Sixteen tools, chosen so an agent rarely needs two calls where one would do:

| Tool | Answers |
|---|---|
| `browse` | "how is this organised?" — walk from the repo root into folders, files and classes, each with a summary |
| `search_code` | "where is X handled?" — hybrid semantic + keyword, returns summaries and where each hit lives; `scope` narrows it to a folder or file |
| `get_node` | everything about one symbol, including every relationship and what flows across it |
| `get_source` | the code, by name — no file or line numbers needed |
| `who_calls` | blast radius with call chains: what breaks if this changes |
| `what_it_calls` | dependency radius: what this actually does underneath |
| `data_flow` | values read, written, accepted, returned, raised — and who consumes the output |
| `logic_flow` | how a function proceeds, step by step: each call, write, raise and early return with the condition it runs under, and whether it is in a loop, a handler or a callback |
| `path_between` | how does the request reach the database? |
| `module_map` | architecture: modules, their summaries, their dependencies |
| `explain_change` | pre-edit briefing: what it does, what breaks, which tests cover it, risk |
| `find_tests` | which tests exercise this, directly or transitively |
| `diff_impact` | what the current diff touches — precise to changed line ranges — and which edits change behaviour: a call added or removed, a condition changed, steps reordered |
| `index_status` | what's indexed, how much is summarized |
| `reindex` | force a refresh now (the map also refreshes itself when files change) |
| `store_summary` | agent writes back what it learnt; cached for every future session |

The server also offers an `onboard` prompt (a guided tour of the codebase from the
map), and in `agent` summary mode two more tools and a `summarize_repo` prompt
(see [Summaries](#summaries)).

## What's in the graph

**Nodes**, nested:

```
repo                  <repo>
└─ folder             dir:src/app        (a folder with only one subfolder is folded into it)
   └─ module          app.auth
      └─ class        app.auth.Session
         └─ method    app.auth.Session.check
```

Module, class and function ids match what you would actually import — a `src/`
layout yields `pkg.mod.fn`, not `src.pkg.mod.fn`.

Every level has a summary from the start: docstrings where they exist, and
otherwise a generated outline of what a module, folder or repository holds and
what in it is most used. LLM or agent-written summaries replace these later.

**Edges**:

| Kind | Meaning |
|---|---|
| `CALLS` | control flow |
| `IMPORTS` | module → module |
| `INHERITS` | class → base class |
| `CONTAINS` | repo → folder → module → class → method |
| `READS` | a function reads a value owned by another module |
| `MUTATES` | a function writes a value owned by another module |
| `ACCEPTS` | an in-repo type flows in through a parameter |
| `RETURNS` | an in-repo type flows out |
| `RAISES` | an in-repo exception escapes |
| `DEPENDS_ON` | folder → sibling folder, weighted by the imports and calls between them |

`READS` through `RAISES` are the data-flow layer — what a call graph alone
cannot tell you.

**Logic flow.** A call graph says `login` calls `query`; it can't say *when*.
Every call, state write, raise and conditional return inside a function is also
kept in source order with what surrounds it:

```
$ repo-insight flow app.sync.sync
app.sync.sync
  Push every name, retrying on failure
  if not names: returns None → each: query → each on AuthError: connect → query, sets config.DEBUG

  steps  (source order)
    0 RETURNS_EARLY return None  [if not names]
    1 CALLS         app.db.query  [loop; try]
    2 CALLS         app.db.connect  [on AuthError; loop]
    3 CALLS         app.db.query
    4 MUTATES       app.config
```

Conditions are the source text (`if`/`elif`/`else`, ternaries, `and`/`or`,
`&&`/`||`/`??`, optional chaining, `match` and `switch`), and blocks are loops
(including comprehensions and `.map`/`.forEach` callbacks), `try`, exception
handlers with the caught type, `finally` and `with`. Awaited calls and calls
deferred into lambdas or callbacks are marked. Calls that only happen under some
condition are marked `conditional` on their edge and drawn dashed in the map.
Order is source order, which loops and early returns can make differ from
execution order.

## Summaries

Every level has a free summary from the moment it is indexed: docstrings where
they exist, and generated outlines everywhere else. Written summaries are
optional, and **you choose who writes them** — nothing is sent anywhere until you
do, whatever API keys happen to be set.

| Mode | Who writes them | Cost |
|---|---|---|
| `off` | nobody: docstrings and generated outlines only | free |
| `api` | a hosted model: Anthropic (default `claude-opus-5`), OpenAI, or any OpenAI-compatible service | estimated before it runs, capped |
| `local` | a model server on this machine: Ollama, LM Studio, llama.cpp, vLLM | nothing leaves the machine |
| `agent` | your coding agent, through the MCP server | the agent's tokens |

```bash
repo-insight summarize .                                   # shows what each level would cost; sends nothing
repo-insight summarize . --mode api --dry-run              # the estimate for the default model
repo-insight summarize . --mode api                        # run it (refused if over the cost cap)
repo-insight summarize . --mode api --model claude-haiku-4-5 --levels symbols
repo-insight config set summaries.mode api                 # remember the choice for this repo
```

A run works bottom-up: functions and classes (with a written version of each
function's step list), the most significant relationships, modules, folders
from the deepest up, and the repository — each level summarized from the
summaries one level below, so the cost follows the number of units rather than
the amount of code. Everything is cached against what it describes: a function
is paid for once per version of its body, and a folder's summary is kept (marked
stale) until more than a fifth of what's inside it has changed.

Every written summary is checked before it is stored — empty, too long, filler
("This function…"), or only restating the name is rejected and asked for again;
a step list naming a call the function doesn't make is dropped in favour of the
generated one. A summary rejected twice is kept as `llm-lowconf`;
`--retry-lowconf` redoes those later, perhaps with a stronger model.

The estimate is printed before any request. `summaries.max_cost_usd` (default 5,
or `--max-cost`) refuses a run estimated above it and stops one whose measured
spend passes it. Estimates don't include thinking tokens.

With Anthropic, `claude-opus-5` runs at low effort with server-side refusal
fallbacks; bad credentials or an unknown model stop the run at the first
request. OpenAI needs `--provider openai --model <id>` and `OPENAI_API_KEY`.

**A model on your own machine.** `--mode local` looks at what the machine has
(NVIDIA, AMD or Apple unified memory, otherwise RAM and cores), picks a model
that fits, and runs it — nothing leaves the machine and nothing is billed:

```bash
repo-insight summarize . --mode local        # asks before downloading anything
```

| Memory | Model | Download |
|---|---|---|
| 22 GB+ | `qwen3-coder:30b` | 19 GB |
| 11 GB+ | `qwen2.5-coder:14b` | 9 GB |
| 6 GB+ | `qwen2.5-coder:7b` | 4.7 GB |
| CPU only | `qwen2.5-coder:3b` | 1.9 GB |

It uses, in order: a server you already run (`summaries.local.url`); **Ollama**,
started if installed but not running, with the model pulled if missing, held in
memory for the run, then unloaded (a server it started is stopped again); or
**llama.cpp** in-process with a GGUF from Hugging Face
(`pip install 'repo-insight[local]'`; for GPU builds see the comment in
`pyproject.toml`). llama.cpp's grammar enforces the JSON schema, which local
models otherwise tend to ignore.

Once the model is loaded its real speed is measured with a request the size of
a real batch, and the run is refused if it would take longer than
`summaries.local.max_minutes` (60) — pass `--yes`, or narrow it with
`--levels`/`--limit`.

A GPU the runtime can see is not always one that can run a model: on one AMD
RX 5600M, Ollama loaded the model through Vulkan and the driver then hung on
every full batch. If that first request crashes the GPU, the run carries on with
the CPU (a smaller model, and a copy of it that never touches the GPU) and
saves `summaries.local.gpu = "off"` in your user config so later runs skip it.
`repo-insight config set --user summaries.local.gpu auto` tries the GPU again.
NVIDIA cards are found with `nvidia-smi`; AMD ones with `rocm-smi`, or from
`/sys/class/drm` when ROCm isn't installed. Choose the model or runtime yourself
with `summaries.local.model`, `summaries.local.runtime` (`ollama` or
`llamacpp`) or `summaries.local.model_path` for a GGUF you already have.

**Your coding agent as the writer.** In `agent` mode there's no API key at all:
the MCP server hands your agent the work, checks what it writes, and stores it.

```bash
repo-insight config set summaries.mode agent    # then restart the agent's MCP server
repo-insight summarize .                        # the size of the job, and how to start it
```

In Claude Code, run `/mcp__repo-insight__summarize_repo`; in other agents, ask it
to use the `summary_work` and `submit_summaries` tools. Work goes bottom-up
(functions, modules, folders, repository). Each item is leased, so two sessions
never write the same summary, and a summary of code that changed in the meantime
is refused. A session stops after `summaries.max_agent_nodes_per_session` (300).
The summary tools only appear in agent mode, so they cost other users nothing.

Agents can also write back what they learnt at any time with the `store_summary`
tool, and every later session gets it for free.

## Search

Hybrid retrieval, fused with reciprocal rank fusion:

- **vector** — exact cosine over an in-memory float32 matrix. Exact, not
  approximate: at repo scale (10k–50k symbols) a matmul takes single-digit
  milliseconds and loses no recall, with no index to rebuild on every edit.
- **lexical** — SQLite FTS5 BM25 over names, docstrings and summaries.
- **graph** — a nudge toward well-connected symbols.

Without an embedding backend, search degrades to BM25 and says so. With one:

```bash
pip install 'repo-insight[embed]'                     # ONNX bge-small, no torch
# or reuse a local server you already run:
export REPO_INSIGHT_EMBED_URL=http://localhost:11434/v1
```

## The browser map

```bash
repo-insight ui .
```

One self-contained HTML file — no server, no CDN, nothing fetched. The layout
follows the folder tree: functions sit inside their module, modules inside their
folder, and each folder is a disc packed next to the folders it works with.
Zoomed out you see folders and the dependencies between them; zoom in for
modules, functions and calls. Click a folder or node for its summary and
relationships; toggle edge kinds; `/` to search. Layout is computed at build
time, so it opens instantly and stays smooth.

## CLI

```bash
repo-insight init [path] [--yes] [--agents LIST] [--summaries MODE] [--model M] [--rebuild]
repo-insight doctor [path]
repo-insight index [path] [--rebuild] [--no-embed] [--summarize]
repo-insight summarize [path] [--mode off|api|local|agent] [--provider P] [--model M] [--max-cost USD]
                       [--levels symbols,edges,modules,folders,repo] [--limit N] [--dry-run]
                       [--rewrite-docstrings] [--retry-lowconf]
repo-insight config get|set KEY [VALUE] [--user]
repo-insight search QUERY [-k N] [--kind function|class|module]
repo-insight show FQN [--source]
repo-insight flow FQN
repo-insight browse [PATH]
repo-insight map [MODULE]
repo-insight impact [REF]
repo-insight ui [path] [--out FILE]
repo-insight status [path]
repo-insight serve [path]
repo-insight connect [path] [--agent NAME] [--scope project|user] [--remove] [--dry-run] [--list]
repo-insight install-mcp [path]
```

`-C PATH` sets the repository for any command.

## Re-indexing is incremental

Files are diffed by content hash; unchanged files are never reparsed. Summaries
and embeddings survive, including for untouched functions in a file you edited.
The MCP server notices changed files on its own and refreshes in the
background, so agents don't need to call `reindex`.

## Configuration

Everything optional. See `.env.example`.

| Variable | Purpose |
|---|---|
| `REPO_INSIGHT_EMBED_BACKEND` | `auto` (default), `fastembed`, `remote`, `none` |
| `REPO_INSIGHT_EMBED_URL` / `_MODEL` / `_KEY` | OpenAI-compatible embeddings endpoint |
| `REPO_INSIGHT_SUMMARY_MODEL` | summary model, overriding config |
| `REPO_INSIGHT_SUMMARY_URL` / `_KEY` | a local or OpenAI-compatible chat endpoint (implies `local` when no mode is set) |
| `REPO_INSIGHT_SUMMARY_BACKEND` | older switch, still honoured: `anthropic` → `api`, `openai` → `local`, `none` → `off` |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | credentials only — they never choose a mode (`ant auth login` works too) |

Settings live in `.repo-insight/config.toml` (this repo) and
`~/.config/repo-insight/config.toml` (every repo); `repo-insight config get|set`
reads and writes them. Command-line flags win, then environment, then the repo
file, then the user file. API keys are never written to config.

```toml
[summaries]
mode = "api"               # off | api | local | agent
max_cost_usd = 5.0
[summaries.api]
provider = "anthropic"     # anthropic | openai | openai-compatible
model = "claude-opus-5"
[summaries.local]
url = "http://localhost:11434/v1"
model = "qwen2.5-coder"
```

## Limits worth knowing

- **Languages**: Python, JavaScript, TypeScript. Python resolution is the most
  complete (star imports, re-exports, aliases); JS/TS resolves relative specifiers
  and `require`, but not path aliases from `tsconfig.json`.
- **Dynamic dispatch**: calls through variables, registries or `getattr` are not
  resolved. Unresolvable calls are kept as external references rather than guessed.
- **Type edges** come from annotations. Unannotated code yields no `ACCEPTS` or
  `RETURNS` edges.
- **Summaries are generated text.** They are a map legend, not a specification;
  `get_source` is one call away.
- **Large files are skipped:** anything over 2 MB (`REPO_INSIGHT_MAX_FILE_BYTES`)
  or named `*.min.*`. The index report names what it skipped.
- **Size on large repositories:** Django indexes in about 20 s into a map file of
  roughly 180 MB; sympy's is about 270 MB. See `docs/hardening.md`.

## Development

```bash
pytest                      # 757 tests, ~25s, no network, never spends money
pytest -m scale             # timing and memory budgets on generated repositories
pytest -m slow              # a real local model run (needs Ollama or llama.cpp)
pytest -m llm               # a real hosted-API run (needs credentials, costs cents)

python -m benchmarks.corpus                 # clone six pinned real repositories
python -m benchmarks.scale PATH [PATH ...]  # index time, memory, tool response times
python -m benchmarks.agent --help           # agent benchmark: with the map against without
```

`docs/hardening.md` records the security, robustness, memory and performance
findings and their fixes, with measurements on Django, sympy, scikit-learn and
others. `docs/benchmark-plan.md` is the plan for measuring what Repo-Insight is
worth to a coding agent, and describes the harness in `benchmarks/agent/`. That
harness never starts a paid agent run without a spending ceiling on the command
line.

## License

MIT
