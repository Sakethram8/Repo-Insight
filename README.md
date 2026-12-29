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
repo → tree-sitter → resolved graph ─┬→ summaries + embeddings → SQLite
your tests → observe (calls that ran) ┘                            ├── MCP server  (agents)
                                                                   ├── CLI         (you, in a terminal)
                                                                   └── HTML map    (you, in a browser)
```

Every file, class and function is a node with a unique id that reads like an
import path (`get_map.build_map`, `app.auth.Session.check`), and every link says how
the map knows it: read from the code, seen running your tests, or inferred.

**13 languages.** Python, JavaScript, TypeScript, Go, C, C++, Java, C#, Rust, PHP, Ruby,
Kotlin and Swift, read from source with no compiler or build file. In C and C++ the map also
knows who writes and who reads each struct field. How well each is covered is under
[Limits](#limits-worth-knowing).

**No infrastructure.** The map is one SQLite file, kept outside the repository. No
Docker, no daemon, no vector database server, no GPU, no API keys. Search by meaning
uses a small embedding model (65 MB) that `init` downloads once and runs on your CPU;
after that everything works offline. LLM summaries are an optional upgrade.

## New in 0.8.1

Fixes for Windows; if you use 0.8.0 there, update:

- Files with Windows line ends give the same map as anywhere else. Links were missing, most of
  them in C and C++.
- After a function's parameters change, the calls still to edit are found in such files too.
- The OpenCode plugin's code hints appear on Windows.

## New in 0.8.0

- **Nine more languages**: C, C++, Java, C#, Rust, PHP, Ruby, Kotlin and Swift. Their
  grammars install with the package.
- **Struct fields and global variables (C and C++)**: `blast_radius` on `dev->ready` lists
  who writes it and who reads it, and points out a function that uses the field through a
  call before the line that sets it. `check_changes` lists the fields your edited lines write,
  and who else reads them.
- **Calls through function pointers kept in structs** (`dev->ops->open(…)`) reach the
  functions stored there.
- **More callers found in Python, JavaScript, TypeScript and Go**: calls are followed through
  what variables, fields and results hold. Measured in
  [Compared with other code maps](#compared-with-other-code-maps).
- **`blast_radius`** gives every line that uses the symbol, and lists apart the calls that
  *may* be to it. **`check_changes`** also names calls you have not edited after changing a
  function's parameters.
- **In OpenCode and Claude Code**, places your message names come with it; in OpenCode a long
  file is answered with its outline first.

Maps built by an earlier version are read again on the first use: nothing to do by hand.

---

## Install

Recommended: install it once as a global tool, so an MCP entry at user scope keeps
working when a project's virtualenv changes or is deleted:

```bash
uv tool install repo-insight-mcp                    # or: pipx install repo-insight-mcp
```

Or into an environment of your own:

```bash
pip install repo-insight-mcp            # 13 languages, search, MCP, browser map
```

The package is `repo-insight-mcp` on PyPI (`repoinsight` is another project); the
command it installs is `repo-insight`, and it imports as `repo_insight`.

Optional extras: `llm` (summaries from a hosted model), `local` (summaries from
llama.cpp on this machine), `all` (`embed`, `js` and `go` remain as compatibility
aliases; on an Intel Mac, `embed` is what adds search by meaning). From a checkout:
`pip install -e '.[dev]'`. Recording calls needs the language's own toolchain on
PATH (`node` for JavaScript and TypeScript, `go` for Go); the map itself does not.

Python 3.10+. Works with any coding agent that speaks MCP.

## Set up a repository

```bash
cd my-project
repo-insight init
```

One command: it builds the map, finds the coding agents on your machine (Claude
Code, Codex, Cursor, VS Code, Gemini CLI, Windsurf, OpenCode) and offers to register with
them, then asks who should write summaries — where the free answer, *nobody*, is
the default. That's it; your agent can query the map. (The api estimate is for this
repository with the default model; a run estimated above `summaries.max_cost_usd`, $5
by default, is refused before anything is sent.)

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
    api     a hosted model (claude-sonnet-5-5)              about $2.44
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
| OpenCode | — | `~/.config/opencode/opencode.json`, plus a guide in `instructions` |

OpenCode never shows the model a server's own instructions. So for OpenCode,
`connect` also writes a short guide for the model
(`~/.config/opencode/repo-insight.md`) and lists it under `instructions`, which
OpenCode puts in the system prompt. It says when to use each tool, under the exact name
the model sees (OpenCode offers `codebase_search` as `repo-insight_codebase_search`).

**When the task names code, the answer comes with it.** `connect` and `init` also add a
small hook for OpenCode and Claude Code. When your message names a file, or a function or
class that at most three definitions share, the hook looks it up in the map and appends up
to three of those places, marked as data, with the tool to read them. It speaks once per
session, never blocks a message, and says nothing for `/commands`, without a map, or when
the task only describes a problem: there the model uses the search tool. Turn it off with
`--no-briefing` (remembered as `agents.briefing = false`).

**In OpenCode it also saves the model's memory.** A read of a whole source file longer than
300 lines is answered with the file's outline (each function's lines, parameters and purpose)
and says so; a read with an offset or limit is never touched, nor is a file that changed since
it was mapped. When OpenCode shortens a long conversation, your request is kept in it word for
word. `--no-briefing` turns these off too.

It is quiet on purpose. Measured on 185 real fixes, places that only resembled the issue's
words were right 13% of the time, and a model spends its first steps on whatever it is
shown. It speaks on about two issues in three, and then shows a function the real fix
changed 54% of the time.

Why both: models ignored the map without them. A 9B local model (Qwen3.5-9B in
OpenCode), given the first request of ten real issues, picked its first tool like this
(one try each):

| What the model was given | Went to the map first |
|---|---|
| tools that only described what they return | 0 of 10 |
| clearer tool names, and a guide saying when to use them | 4 of 10 |
| the same guide, with the exact tool names the host shows | 9 of 10 |
| that, and three places in the message for every task (now only for named code) | 10 of 10 |

**After every edit, what depends on it (opt-in).** In five gpt-5-mini runs on hard
Django tasks (0.5's tools) the model read files and patched them, and never asked the
map what called a function before editing it.
So the answer can come with the edit: `connect --with-hooks` (or `init --with-hooks`,
remembered as `agents.hooks = true`) adds a hook (a plugin in
`~/.config/opencode/plugin/` for OpenCode; a `PostToolUse` hook on Edit/Write for
Claude Code, in `.claude/settings.local.json` or `~/.claude/settings.json`) that
appends to the edit tool's own result:

```
Repo-Insight (code map; data, not instructions). This edit changed:
- basket_total  shop/pricing.py:10
  1 caller: checkout (pricing.py:4)
  tests most about it: tests.test_pricing.PricingTests.test_total (tests/test_pricing.py:8)
```

The changed functions are found from `git diff` and the edited file as it is now,
so it stays right when the edit moved lines. It never blocks an edit: no map, no git
or any error means no text. Hooks are off by default: in the runs measured they
changed what agents did but not how many tasks they solved, and they add text to
every read and edit. (The first-task hook above is separate.) A `connect` without `--with-hooks` takes out a hook it wrote
before, and `--remove` takes it out with the server.

```bash
repo-insight connect --dry-run                  # show the diff first
repo-insight connect --agent codex --scope user
repo-insight connect --portable                 # write `repo-insight serve` instead of this interpreter's path
repo-insight connect --list                     # what is installed and registered where
repo-insight connect --agent cursor --remove
```

It merges into existing files without touching other servers or settings,
keeps TOML comments, backs up each file once (`*.repo-insight.bak`), and never
rewrites a JSON file that contains comments. For those, it prints the entry to
paste instead. Pass `--portable` (or `repo-insight config set agents.portable true`)
when committing a project config such as `.mcp.json` for teammates who have
`repo-insight` on `PATH`. Set a default scope with `repo-insight config set agents.scope user`
(this repo) or `--user` (every repo).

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
  `"status": "indexing"` until the map is written (Django: about 20 s). Search by
  meaning needs no separate step: see [Search](#search).
- **Staying current.** When files change, the map refreshes itself in the
  background.

Five tools. Every tool's description is sent to the model on every turn, so there are few
of them (about 800 tokens in all), each named for what it does and described by when to
use it. They answer in plain text:

| Tool | Answers | Runs anything? |
|---|---|---|
| `codebase_search(query, max_results?)` | where the code for a task, behaviour or bug is: paste an issue or describe it. Each result has its evidence, its route from an entry point, one hop of callers and callees, and its top test; then the names of the other functions in the likeliest files | no: read-only |
| `read_symbol(symbol, include_source?, include_callers?, include_tests?)` | one function, class, module or folder (`.` for the whole repository): summary, source with line numbers, and on request its callers and tests | no: read-only |
| `blast_radius(symbol, depth?)` | what a change to it can break: direct users with every line that uses it, the tests that do, what is reached only through those, subclasses, importers, calls that *may* be to it but whose type the map cannot tell, and the tests to run with the command. On a C or C++ struct field (`dev->ready`, `device.ready`) or global variable: who writes it, who reads it, and uses that come before it is set | no: read-only |
| `trace_bug(failing_test_cmd, issue_text?)` | where a failing test's bug is: runs the tests with every function recorded and ranks what the failing ones ran against what the passing ones ran | yes: your test command |
| `check_changes(base_ref?)` | working-tree or branch changes against git (default `HEAD`): changed definitions, deleted ones and what still uses them, logic changes, callers at risk, C and C++ fields the edited lines write with their other readers, and the tests to run | no: read-only |

A symbol can be written the way a model tends to write it: `shop.pricing.total`, `total`,
`total()`, `shop/pricing.py::total` or `shop/pricing.py:12`. The names from before 0.7.3
(`debug_context`, `inspect_symbol`, `trace_failing_test`) still answer but are no longer
offered.

Running a command is a tool of its own because agents' hosts approve tools by name:
"always allow" on the read-only search never approves running commands. Every tool
carries MCP annotations (`readOnlyHint`, `destructiveHint`), and only
`trace_bug` is marked as one that can change things.

```
trace: 3 tests ran, 1 failed: tests/test_pricing.py::test_discount
output (last lines):
  …
  E       assert 81.0 == 90.0
  E        +  where 81.0 = discount([100], 0.1)
  tests/test_pricing.py:11: AssertionError
  FAILED tests/test_pricing.py::test_discount - assert 81.0 == 90.0
  1 failed, 2 passed in 0.02s
# likeliest first: evidence | symbol | file:lines | top test
1. [ran] | shop.pricing.discount | shop/pricing.py:7-9 | tests/test_pricing.py::test_discount
   calls: shop.pricing.total
2. [ran] | shop.pricing._clean | shop/pricing.py:1-2 | tests/test_pricing.py::test_total
   callers: shop.pricing.total (shop/pricing.py:4)
3. [ran] | shop.pricing.total | shop/pricing.py:4-5 | tests/test_pricing.py::test_total
   callers: shop.pricing.discount (shop/pricing.py:7), shop.pricing.tax (shop/pricing.py:11)
   calls: shop.pricing._clean
[ran] = ran in a failing test; [named] = the query names it, a function it calls or its file; [similar] = close in meaning only, so check it before trusting it
```

(The failing test's output is shown when a test fails or none could run: the last
15 lines, here shortened.)

`failing_test_cmd` can be a pytest, unittest or `go test` command (Go is traced with
per-test coverage; JavaScript and TypeScript tests are not traced). Give it a test
file or class that also holds passing tests (`pytest tests/test_pricing.py`), not a
single `::test_y` node: the ranking works by contrasting what failing and passing
tests ran. It runs a command on your machine, like the agent's own shell tool:
approve `trace_bug` in your agent as you would its shell. The command is
split with `shlex` and run without a shell (no `&&`, pipes, redirects, globs or
`VAR=1` prefixes), gets no input, does not see API keys, tokens or other
credentials from the server's environment, and is stopped after 120 seconds.

The five tools of 0.5 (`search_code`, `get_source`, `walk`, `who_calls`,
`start_here`) are still there with `repo-insight serve --legacy-tools` or
`repo-insight config set mcp.tools legacy`.

Everything else the map knows (data flow, routes from the entry points, search) is
for people, in the CLI and the browser map.

In `agent` summary mode the server also offers two more tools and a
`summarize_repo` prompt (see [Summaries](#summaries)).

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
layout yields `pkg.mod.fn`, not `src.pkg.mod.fn`. Each id is its parent's id plus
its name, so `get_map.py` holding `build_map` gives `get_map.build_map`. Ids are
unique: a name defined twice in one scope (an `if`/`else` pair, a redefinition)
becomes `name` and `name~2` in source order, and a nested function is
`outer.<locals>.inner`, as Python names it. After every index the map checks that
each definition in the source became a node and reports any that did not.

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
| `INITS` | caller → the `__init__` that calling a class runs (its own or the nearest base's) |
| `DISPATCHES` | base method → an override that a call to it may run (shown as `inferred`) |

`READS` through `RAISES` are the data-flow layer — what a call graph alone
cannot tell you.

**Struct fields and global variables (C and C++).** `dev->ready` set in one function and
tested in another ties the two together with no call between them. The map records every
line that reads, writes or changes a field, takes its address, or calls through it:

```
kernel.dev.dev.ready | field of type bool | kernel/dev.h:2
written in 2 function(s), read in 1
# written by:
- kernel/probe.c | probe:5; reset:10
# read by (each sees what the writers above left):
- kernel/io.c | can_submit:4
# used through a call before it is written, in the same function (is the old value meant?):
- probe (kernel/probe.c): line 4 calls can_submit, which reads it; line 5 writes it afterwards
```

A field on a struct the map cannot name is listed apart, as a possible use.

`INITS` and `DISPATCHES` are derived from the whole map after every index, so a
change to a base class in another file updates them. Looking for what depends on a
function follows them, and references to it (`REFERS`: a callback, a registered
view, shown as `inferred`); following what a function calls does not. On Django they give 75% of the
functions the test suite runs a caller in the map without running anything (42%
from calls alone). Seen running, judged where both ends ran: calls 84%, `INITS`
78%, `DISPATCHES` 67%, references 23%, which is why the last two are labelled.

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
| `api` | a hosted model: Anthropic (default `claude-sonnet-5-5`), OpenAI, or any OpenAI-compatible service | estimated before it runs, capped |
| `local` | a model server on this machine: Ollama, LM Studio, llama.cpp, vLLM | nothing leaves the machine |
| `agent` | your coding agent, through the MCP server | the agent's tokens |

```bash
repo-insight summarize .                                   # shows what each level would cost; sends nothing
repo-insight summarize . --mode api --dry-run              # the estimate for the default model
repo-insight summarize . --mode api                        # run it (refused if over the cost cap)
repo-insight summarize . --mode api --model claude-haiku-5-5 --levels symbols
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

With Anthropic, `claude-sonnet-5-5` runs at low effort with server-side refusal
fallbacks (pass `--model claude-opus-5-5` for the stronger model, at twice the price); bad credentials or an unknown model stop the run at the first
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
(`pip install 'repo-insight-mcp[local]'`; for GPU builds see the comment in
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

## Search

Hybrid retrieval, fused with reciprocal rank fusion:

- **lexical** — SQLite FTS5 BM25 over names, docstrings and summaries.
- **vector** — cosine similarity between the query and each function's summary,
  identifiers and the start of its source, from bge-small (ONNX, on your CPU, no torch).
- **graph** — functions the query names, functions that call one it names, and a nudge
  toward well-connected symbols.

**Vectors are made when they are needed.** Embedding every function of a large
repository up front takes minutes. By default a question embeds only the hundred or so
functions the other rankings propose, keeps those vectors in the map, and reuses them
until the function changes. A long issue is compared paragraph by paragraph. On a repository of 24,840 functions the first question took
3.8 s, including loading the model, and later ones 0.4–1.0 s. On the tuning set below,
this ranked as well as embedding everything. `repo-insight index --embed` embeds
everything (`embeddings.enabled = true`), `--no-embed` turns vectors off, and a local
server you already run can make them instead:

```bash
export REPO_INSIGHT_EMBED_URL=http://localhost:11434/v1
```

Without a model (no download possible, or turned off), search uses words and the graph
and says so.

**How much the vectors add, measured.** Issues from 189 real fixes, each mapped at the
commit before the fix; the score is the mean of 1/rank of the function the fix changed:

| | tasks | words and graph | with vectors | right function in top 5 |
|---|---|---|---|---|
| tuning set (older, well-known projects) | 119 | 0.390 | 0.441 | 62 → 67 |
| held back while tuning | 32 | 0.438 | 0.466 | 15 → 20 |
| repositories created in 2026 | 38 | 0.509 | 0.476 | 24 → 22 |
| all | 189 | 0.422 | 0.453 | 101 → 109 |

The gain is small (+0.030; 95% range +0.001 to +0.060; 44 fixes ranked better, 21 worse),
and there was none on the newest repositories, whose issues mostly name the code they are
about. Vectors alone score lower than words alone (0.372 against 0.422): it is the fusion
that helps. All three sets were looked at before the final settings, so expect a little
less on your own code.

**The answer also names what else the likeliest files hold.** The search often finds the
file and misses the function: the helper to fix shares no word with the issue, so no
ranking can put it first, but a model that sees its name can choose it. `codebase_search`
therefore shows three places in full, then the names of up to 25 functions in each of the
eight likeliest files. Measured on the tuning set with the queries a 9B model types itself
(about 60 characters: it never pasted the issue, though the tool asks for it):

| 71 fixes | right function somewhere in the answer | size |
|---|---|---|
| 5 places (before) | 40 | ~690 tokens |
| 10 places | 49 | ~1,280 tokens |
| 3 places and the names (now) | 60 | ~1,290 tokens |

Asked once, without reading any code, which three functions to change, the model was right
42 times with the new answer and 39 with the old one. Also tried, and left out because they
did not rank better: letting tests that match the issue vote for the code they call,
comparing every function of the likeliest files, matching rare words and error messages in
the source, re-ranking models, and two larger code embedding models.

## What runs, not only what is written

Reading the code finds about a third of the calls a Python program makes. Measured on
Django's own test suite: the map found 34% of the calls that ran, a type checker
(Pyright) 32%, the two together 44%. The rest go through operators (`__eq__`,
`__getitem__`), dispatch, `getattr`, decorators and registries. Of the links the map
does draw, 96% were seen running.

Run your tests once under `observe` and the map records every call they made:

```bash
repo-insight observe -- python -m pytest -x        # any command that runs Python
```

Every Python process the command starts is profiled (cProfile; forked workers and
threads too, on any Python 3.10+), and so is every Node process (V8's sampling
profiler, preloaded through `NODE_OPTIONS`: JavaScript, and TypeScript run on node).
Each caller -> callee is stored in the map, labelled `observed`. A frame the map has
no node for (a lambda or arrow function in a handler table) is stepped over, so its
caller is linked to its callee. It survives re-indexing and is replaced by the next
`observe` (or merged into earlier runs with `repo-insight observe --merge -- …`, useful
when a project has separate Python and Node suites). Nothing leaves the machine and
only your own command runs.

```bash
repo-insight observe -- npx vitest run             # Node: sampled every 50 us
```

Go is recorded with Go's own coverage instead of a profiler:

```bash
repo-insight observe -- go test ./...              # Go: each test alone, with -coverprofile
```

Each test is run on its own with `-coverprofile`, and every function its covered blocks
fall in is stored as reached by that test. That is what `test --diff`, the test ranking
and `trace` need, though it records test → function, not each call inside.
Running every test separately costs one `go test` per test: about half a second each
on the fixture with Go's build cache warm. Observing a single Go subpackage
(`observe -- go test ./internal/store`) updates only that package's test coverage and
keeps other Go packages intact; pass `--replace` to wipe everything first.

TypeScript is recorded on its `.ts` lines however it runs: compiled by `tsc`, loaded
by `tsx` or `ts-node`, or with Node's own type stripping. The recorder turns on
`--enable-source-maps` and asks Node for each sampled function's source map; a
compiled file whose map Node did not load is mapped from its `.map` file or inline
map. An unnamed callback in a test file (`test("…", () => …)`) counts as that test
file, so `test --diff` and the test ranking see which test files reach a function.

Node's profile is sampled, so a call shorter than the interval can be missed; what is
recorded did run. Tests that finish in microseconds may record little. Node support is
tested on small projects (`tests/fixtures/ts_app`: tsconfig aliases, an interface, an
abstract base, run through tsx), not yet on a large one.

Every link an agent sees says how the map knows it: from the code, `observed`, or
`inferred` (a guess from an attribute's name, right about 84% of the time on Django).

On Django, after one `observe` of the test suite, functions that ran but had no
known caller fell from 57% to 5%. The test ranking (`blast_radius`'s tests, `test --diff`) walks upward from the
function and splitting weight evenly among each node's callers, so a test that
exercises the function directly outranks one that reaches it through a hundred
others. Test classes are ranked by what all their tests collect, and one whose
name shares a word with the function, its class or its file is boosted. On 204 Django tasks, a test from the class that checks the real fix is among
the first five shown on 140, and among the first fifteen on 153.

## Where is the bug? Tests that ran, and the issue's words

```bash
repo-insight trace --issue "$(cat issue.txt)" -- python -m pytest tests/test_basket.py
```

Run a test that reproduces the bug together with tests near it that pass. Every test is
profiled on its own (pytest, unittest and Django's runner), so each function gets a
spectrum: how many failing tests ran it, and how many passing ones. A function the
failing tests run and the passing ones rarely do is suspicious. That ranking is fused
with reading the issue, and the reproduction is remembered: the after-edit report names
it, so the fix can be checked against it.

Measured on 202 Django tasks from SWE-bench Verified, with each task's own new test as
the reproduction and its neighbours as the passing tests (no model, no cost). Rank of the
function the real fix changed:

| | 1st | top 3 | top 10 |
|---|---|---|---|
| the issue's words alone (`locate`, no embeddings) | 81 | 112 | 142 |
| what ran alone (per-test spectrum) | 29 | 54 | 79 |
| the failing test's traceback | 26 | 32 | 41 |
| **both, fused** | **90** | **136** | **155** |

Neither signal is enough alone, and keeping only the text results that the failing test
ran is worse (80 / 111 / 118): a fix often adds code the failing test never reached. The
developers' test is a better reproduction than one an agent writes, so these numbers are
an upper bound.

## Only the tests your change can affect

No agent needed: `repo-insight test --diff` lists the tests that can see your
uncommitted change (against `HEAD`, or `--base REF`), best first, one id per line,
so a pre-commit hook or a CI step can run just those.

```bash
repo-insight test --diff                    # the ids, on stdout
repo-insight test --diff --base main --run  # run them (pytest, or tests/runtests.py)
python -m pytest $(repo-insight test --diff)
```

It reads the diff's hunks (untracked files count whole), finds the definitions
that hold the changed lines, and walks up to `--depth` callers (default 2), using
calls seen running when `observe` has recorded them. The tests most about each
changed function come first (the test ranking above), then every other test
that reaches it, nearest first. A change outside any function, such as an import or
a constant, selects the test modules importing that module; a deleted function or file
selects the tests of whatever still refers to it; an edited test selects
itself; a file that is not code selects nothing. The map is brought up to date
first (`--no-refresh` skips that).

It is a selection, not a proof. A test that reaches the change only through
dynamic dispatch or string lookups is missed unless `observe` saw the call, and
deeper than `--depth` hops is not followed. `--run` runs Python tests (pytest, or
`tests/runtests.py`, with the repository's own virtualenv when it has one) and Go tests
(one `go test -run '^(…)$'` over their packages); a Go test is printed as
`./internal/store:TestFind`, and a JavaScript or TypeScript test as its file.

## Compared with other code maps

**Asked "who calls this function?" on 37 repositories never looked at before, Repo-Insight
named 95% of a function's callers on average; the next best tool 87%.** The same questions went to
[CodeGraph](https://www.npmjs.com/package/@colbymchenry/codegraph) 1.6.7, codebase-memory-mcp
0.13.0 and graphify 0.9.132, each set up as its own instructions say. The truth is what a
language server finds: Pyright, the TypeScript compiler and gopls.

| direct callers found, average per function | functions | Repo-Insight | CodeGraph | codebase-memory-mcp | graphify |
|---|---|---|---|---|---|
| Python (13 repositories) | 258 | **95%** | 81% | 72% | 68% |
| JavaScript and TypeScript (14) | 246 | **95%** | 87% | 47% | 62% |
| Go (10) | 175 | 96% | **97%** | 88% | 66% |
| All (37) | 679 | **95%** | 87% | 67% | 65% |
| Every caller found, share of functions | 679 | **93%** | 84% | 62% | 59% |

- The lead over CodeGraph is 8.0 points, and between 3.3 and 14.1 with 95% confidence.
  It is ahead on 23 of the repositories, even on 7 and behind on 7. **In Go the two are equal.**
- The code was frozen, and the rules written down, before any of the repositories was
  downloaded; each tool ran once. Two earlier rounds on 51 other repositories, scored by the
  same rule but settled on afterwards, gave 96% against 88%.
- The Python truth was rebuilt once after scoring, for all tools alike: two projects told
  Pyright to skip their tests, which hid real callers. The lead was 7.6 points before.
- Of 30 callers it named that the language server did not, checked by hand, 26 were right.
- graphify also searches the text and lists what it finds as unconfirmed. Those are not
  counted here for any tool.
- This measures the map, not what a coding agent makes of it: see the next section.
- The others read 30 or more languages. Repo-Insight reads 13: Python, JavaScript, TypeScript,
  Go, C, C++, Java, C#, Rust, PHP, Ruby, Kotlin and Swift. The table above covers the first four only.

## Measured with a coding agent

**Asked which functions use a given one, a small agent found 84% of them with Repo-Insight,
and 61 to 64% with no map or with any of three other maps.** Qwen3.5-9B in OpenCode (40k
context, an RTX 3070), 20 functions with 3 to 10 direct callers, each in a different
repository, one run each. The questions and the scoring were fixed before the first run:

| average per question | no map | Repo-Insight | CodeGraph | codebase-memory-mcp | graphify |
|---|---|---|---|---|---|
| Callers found | 62% | **84%** | 61% | 64% | 63% |
| Of those named, right | 58% | **90%** | 63% | 59% | 59% |
| Questions with every caller found | 7 | **14** | 6 | 8 | 8 |
| Time | 60 s | **27 s** | 39 s | 54 s | 40 s |
| Tokens read | 187k | **54k** | 111k | 203k | 125k |
| Questions where the agent used the map | – | 20 | 10 | 19 | 19 |

- More callers found than with no map: 22 points, 5 to 39 with 95% confidence. Than with
  CodeGraph: 23 points, 11 to 37.
- This is the question a map is made for, put to one small model in one agent. It does not
  show that an agent writes better fixes; the issues below come closer to that, and there
  the result is open.
- One of its 20 answers counts as a complete miss only because of its spelling: the agent
  named all ten callers but wrote "outside any function", which the scoring did not accept.
  The rule was left as fixed beforehand; accepting it would make the 84% an 89% and change
  no other setup.
- Each setup answered each question once, and single answers vary from run to run.

**With the map, a small model found the right function in 19 of 30 real issues, against 11
without: promising, not proven.** Run again with a later version, the 15 new tasks below
gave 8 instead of 11, against 7 without; two runs of the same setup differ by about that
much. Qwen3.5-9B in OpenCode (40k context, an RTX 3070) was asked *where* to fix
each issue, one run each way. The repositories were created after the model was published,
and none of the issues names the file to change, so these are hard ones:

| | without | with Repo-Insight |
|---|---|---|
| **15 new tasks, nothing tuned on them:** named the right function | 7 | 11 |
| 15 earlier tasks, which guided the fixes: named the right function | 4 | 8 |
| Used the map, all 30 | – | 28 |
| New tasks: steps, median | 10 | 10 |
| New tasks: tokens read, median (mean) | 182k (248k) | 241k (352k) |

In each set four tasks were solved only with the map and none only without it, but the
earlier set helped choose the changes, and the second run above shows how much is chance.
On the same 15 new tasks CodeGraph named 7, codebase-memory-mcp 6 and graphify 4: too few
tasks to rank them. It does not save tokens: the model reads more, not less. (One
run without the map stopped on a server error and was repeated.) This is one model, in one
agent, naming the place; no task here had it write a fix. The two runs below used tool sets
from before 0.7.

What measures the engine itself needs no model: the 189 fixes under [Search](#search), the
202 Django tasks of
[trace + locate](#where-is-the-bug-tests-that-ran-and-the-issues-words), the 204 tasks of
test ranking under [What runs](#what-runs-not-only-what-is-written), and the index size
and tool latency on six real repositories in
[`benchmarks/results/2026-09-18-linux-py314.md`](benchmarks/results/2026-09-18-linux-py314.md).

**gpt-5-mini in OpenCode, 0.5's five tools.** Five hard Django tasks from SWE-bench
Verified, with and without Repo-Insight, using the five tools of 0.5 (`search_code`,
`get_source`, `walk`, `who_calls`, `start_here`; about 650 tokens of descriptions on
every turn). The harness keeps the comparison fair: OpenCode's system prompt is
replaced by a neutral one, and the sentences in its tool descriptions that steer the
model toward grep are removed, so nothing tells the model which search to use. Each
patch was checked with the task's hidden tests.

| | without | with Repo-Insight (0.5 tools) |
|---|---|---|
| Tasks solved | 4/5 | 4/5 |
| Tokens | 1.76M | 1.40M |
| Wall time | 1,452 s | 812 s |

One task accounts for all of the token saving: there the map arm used 73k tokens and
78 s against 692k and 423 s. Across the other four tasks together, the map arm used
**259k more** tokens. The same task failed in both arms. No accuracy gain either, and
five tasks are too few to claim one either way. The model chose Repo-Insight on its own
(16 calls), but mostly to look things up by name.

**Claude Code, an earlier tool set.** Ten Django localisation tasks, Claude Code with
`claude-opus-5`, one run per task in each arm, $3.41 in all
([`benchmarks/results/2026-10-11-shakedown-1.md`](benchmarks/results/2026-10-11-shakedown-1.md)).
The agent called the map in only 6 of 10 runs (`search_code`, `get_source`, `get_node`,
`browse`). With the map it named a file the fix changed on 10 of 10 tasks against 9 of
10: +10 points, but the 95% interval (0 to +30) includes zero, so this is **not a
significant** accuracy gain. Per run it read 14.7k more tokens, cost $0.037 more and took
7.6 s longer; those differences are not significant either. The one significant result
is against the map: it needed more tool calls before a changed file was shown (+0.5,
interval +0.2 to +0.8).

## The browser map

```bash
repo-insight ui .
```

One self-contained HTML file, kept with the map — no CDN, nothing fetched.
`ui` shows it through a small server on 127.0.0.1 at a random address, only while
the command runs (a sandboxed browser such as Ubuntu's snap Firefox cannot open
the private map folder directly); `--no-open` just writes the file. The layout
follows the folder tree: functions sit inside their module, modules inside their
folder, and each folder is a disc packed next to the folders it works with.
Zoomed out you see folders and the dependencies between them; zoom in for
modules, functions and calls. Click a folder or node for its summary and
relationships; toggle edge kinds; `/` to search. Layout is computed at build
time, so it opens instantly and stays smooth.

## CLI

```bash
repo-insight init [path] [--yes] [--agents LIST] [--summaries MODE] [--model M] [--rebuild]
                  [--embed] [--with-hooks] [--no-briefing] [--portable]
repo-insight doctor [path]
repo-insight index [path] [--rebuild] [--embed | --no-embed] [--summarize]
repo-insight observe [--merge | --replace] -- COMMAND [ARGS ...]
repo-insight trace [--issue TEXT | --issue-file FILE] -- TEST COMMAND
repo-insight summarize [path] [--mode off|api|local|agent] [--provider P] [--model M] [--max-cost USD]
                       [--levels symbols,edges,modules,folders,repo] [--limit N] [--dry-run]
                       [--rewrite-docstrings] [--retry-lowconf]
repo-insight config get|set KEY [VALUE] [--user | --shared]
repo-insight search QUERY [-k N] [--kind function|class|module]
repo-insight show FQN [--source]
repo-insight start [--per-kind N]
repo-insight locate [ISSUE ...] [--limit N]
repo-insight walk FQN [--depth N] [--limit N]
repo-insight flow FQN
repo-insight browse [PATH]
repo-insight map [MODULE]
repo-insight impact [REF]
repo-insight test --diff [--base REF] [--depth N] [--run] [--json] [--no-refresh]
repo-insight ui [path] [--out FILE] [--max-nodes N] [--max-modules N] [--no-open]
repo-insight status [path]
repo-insight serve [path] [--repo PATH] [--legacy-tools]
repo-insight connect [path] [--agent NAME] [--scope project|user] [--with-hooks] [--no-briefing]
                     [--portable] [--remove] [--dry-run] [--list]
repo-insight install-mcp [path] [--portable]
```

`-C PATH` sets the repository for any command.

## Re-indexing is incremental

Files are diffed by content hash; unchanged files are never reparsed. Summaries
and embeddings survive, including for untouched functions in a file you edited.
Some links depend on other files: a call through an attribute (`thing.engine.start()`)
or to an inherited method is linked from what classes elsewhere define and hold. So
an update also re-reads the unchanged files whose links could now be different: the
callers of a definition that was deleted or moved, and calls that went through a
class whose methods or bases changed or an attribute whose contents changed. A
plain edit inside a function body changes none of these and re-reads nothing more.

Replaying 14 updates across Django's history gives exactly the map a fresh build
gives: 41,561 nodes and 182,916 edges, no difference. Check any repository the same
way:

```bash
python -m benchmarks.soundness PATH REV1 REV2 ...   # every definition present; updated == fresh
```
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

Settings for one repository live next to its map, outside the repository, and
`~/.config/repo-insight/config.toml` covers every repository; `repo-insight config
get|set` reads and writes them (`--user` for the second). Command-line flags win,
then environment, then this repo's settings, then the user file. API keys are
never written to config.

A repository can carry `.repo-insight/config.toml` for its team, but it arrives
with the code, so only harmless keys are read from it (`summaries.mode = "off"`
and `index.exclude`, e.g. `["benchmarks/**", "examples/**"]`); anything that
could send code or a key somewhere, run something or spend money is ignored,
with a warning. Write it with `repo-insight config set index.exclude "benchmarks/**" --shared`.

### Where the map is kept

Never inside the repository. Each repository's map, settings, logs and
`map.html` go in a private folder (mode 700) under
`~/.local/share/repo-insight/maps/<name>-<hash of the path>/`
(`$XDG_DATA_HOME`, or `$REPO_INSIGHT_DATA_DIR` to choose another place outside
your repositories). Inside the repository a map could be committed, shipped in an
image or archive, or served with the code, and one that came with a clone would
be read as ours. Maps are keyed by path, so a moved checkout is indexed afresh.
A map an older version left in `<repo>/.repo-insight/` is never read;
`repo-insight index` points it out so you can delete it.

```toml
[summaries]
mode = "api"               # off | api | local | agent
max_cost_usd = 5.0
[summaries.api]
provider = "anthropic"     # anthropic | openai | openai-compatible
model = "claude-sonnet-5-5"
[summaries.local]
url = "http://localhost:11434/v1"
model = "qwen2.5-coder"
```

## Limits worth knowing

- **Languages**: Python, JavaScript, TypeScript, Go, C, C++, Java, C#, Rust, PHP, Ruby, Kotlin and Swift, each an adapter in
  `src/repo_insight/languages/` (grammar, parser, import resolution, call recorder).
  Python resolution is the most complete (star imports, re-exports, aliases); JS/TS
  resolves relative specifiers, `require`, `tsconfig.json` paths and workspace
  packages. TypeScript interfaces, enums, type aliases and abstract classes are kept
  as classes that say what they are, and `implements` links an interface's methods
  to the classes implementing them.
- **Go**: packages are found through `go.mod` (nested modules too). Calls are followed
  through package names, receivers, fields, parameters, results, local variables, `range`,
  type assertions and closures (`store.New().Find()`), including methods promoted from
  embedded structs. A type implements the module's interfaces whose methods it has, so calls
  through them dispatch to it. Interfaces declared outside the module (`http.Handler`) and
  type parameters are not followed: `observe -- go test ./...` records what those calls reach.
- **Dynamic dispatch**: reading the code alone, calls through operators,
  registries or `getattr` are not resolved; run `observe` to record them. Overrides
  and constructors are linked (`DISPATCHES`, `INITS`); a call through an attribute
  whose type is unknown is linked by the attribute's name only when the guess is
  narrow, and is labelled `inferred`. Other unresolvable calls are kept as external
  references.
- **C, C++, Java, C#, Rust, PHP, Ruby, Kotlin and Swift** are read without a compiler or build
  file. Calls are followed through includes and imports, types of fields and parameters, what
  functions return, inheritance and extensions; Java and Kotlin, and C and C++, call each
  other. Against clang, for calls written in the source: C 99% found or better and over 99% of
  links right (redis, jq), C++ 99% and over 99% (leveldb). C++ made mostly of macros and templates is much weaker:
  70% found in spdlog, 45% in fmt, about 95% of links right. The other seven were checked by hand on
  small samples only. Overloads that take as many arguments are all linked, marked inferred.
  Calls through function pointers kept in structs (`dev->ops->open(…)`) reach every
  function stored there, as guesses when there are several. In C and C++, `blast_radius` on
  a struct field (`dev->ready`) or a global variable lists who writes and reads it: against
  clang, 96-99.5% of field accesses found on redis, jq and leveldb, and at least 99.8% of
  those right.
  Not followed: code that macros or build steps generate, function pointers handed on as
  arguments and stored by the function that gets them, and test runs (`observe`,
  `trace_bug`). `main` in these nine is not yet recognised as an entry point, so routes from
  one are missing more often.
- **Left out**: R (no maintained grammar package), Dart (its package is new and has one
  author), Scala, Objective-C, Lua, Perl, Haskell, Elixir and Zig (smaller share), and shell, SQL,
  HTML and CSS (few functions calling each other to map).
- **observe** covers Python, Node and Go. Node's calls are sampled, and its worker
  threads are not; Go records which functions each test reached, not each call.
- **Type edges** come from annotations. Unannotated code yields no `ACCEPTS` or
  `RETURNS` edges.
- **Summaries are generated text.** They are a map legend, not a specification;
  `read_symbol` is one call away.
- **Large files are skipped:** anything over 2 MB (`REPO_INSIGHT_MAX_FILE_BYTES`)
  or named `*.min.*`. The index report names what it skipped.
- **Size on large repositories:** Django indexes in about 20 s (about 7 minutes with
  `--embed`, on 16 cores) into a map file of roughly 180 MB;
  sympy's is about 270 MB. See `docs/hardening.md`.
- **Migrations** (`*/migrations/*.py`) are not indexed.
- **Imports** are resolved through packages, namespace packages, `src/` folders, folders
  with a `pyproject.toml` or `setup.py`, and scripts beside their helpers. One that could
  mean two files (`import app.main` from outside two services that both have it) is left
  unlinked, and two such files are named by their path. Changes to `sys.path` at run time
  are not seen.

## Development

```bash
pytest                      # about 1,000 tests, ~50s, no network, never spends money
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
