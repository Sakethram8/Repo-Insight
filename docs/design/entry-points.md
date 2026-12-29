# Entry points, exit points and the reading tree: design

Status: **in progress** (2026-11-03). Steps 1–6 done (see §12); step 7 next.

## 1. Why

Books, films and even maps have a place to start: page one, the opening scene, the
"you are here" marker. A codebase has none. Someone handed a large repository —
a person or a coding agent — doesn't know where to begin reading, and fuzzy text
search only helps when the issue happens to contain a word the code also uses.

Repo-Insight exists to give every reader that starting point. It builds a complete
map of the codebase and then turns the map into a **tree with definite entry points
(where control arrives from outside) and exit points (where it leaves)**, so that
both a coding agent (through graph-RAG over MCP) and a person (through the visual
map) can follow the code the way they would follow a story.

### How agents read code today, and what that means

From the stage 0 shakedown transcripts (Claude, 10 SWE-bench Verified tasks, no map):

- 8 of 10 runs started with a text search for words lifted from the issue; the other
  two opened a file the issue named. 24 of 24 searches asked for matching lines,
  using search as a reader. 18 of 21 file reads were slices around a hit.
- No run ever looked at structure, entry points or a reading order. A hit carries no
  sense of place: whether it is central, who calls it, how execution reaches it.
- With the map, Claude used it first in 4 of 10 runs and searched far less in those
  runs. It skipped the map when the issue contained a distinctive string to search
  for. A local open model (Qwen3-Coder-30B) never chose the map at all, even once
  told what it was for.

So the map should not compete with search; it should supply what search lacks: a
way in when the issue has no searchable word, and a sense of place for every hit.
Agents follow habits, so this goes *into* the answers they already ask for (every
`search_code` hit carries its route) as well as into dedicated tools.

## 2. Where we start from

| Part | Today | Missing |
|---|---|---|
| Building the map | Python and JS/TS parsed into functions, classes and calls; names resolved; unchanged files skipped on re-index | Parsing is serial on one core; never measured on a large codebase |
| Graph | `CALLS`, `INHERITS`, `IMPORTS`, data flow, call-site order (logic flow); calls into third-party code flagged `external` | Nothing says where execution enters or leaves |
| Vectors | Embeddings in SQLite, exact cosine with numpy, fused with BM25 and a connectivity boost | — (see §6) |
| Tree | Containment: repo → folder → module → class → function | A tree of how the code *runs* — where to read, not where it lives |
| Visual map | Nested discs by folder | A route to step along |

## 3. Entry points

**An entry point is where control arrives from outside the codebase.** Each is
recorded with its kind and the evidence that made it one, so a reader can judge it.

| Kind | Detected from |
|---|---|
| `script` | `if __name__ == "__main__":` blocks; `__main__.py` modules |
| `console` | `[project.scripts]` / `[project.gui-scripts]` in `pyproject.toml`, `console_scripts` in `setup.cfg` / `setup.py`; `bin` in `package.json` |
| `cli` | functions decorated as commands (`click`, `typer`); Django management `Command.handle` |
| `route` | `@app.route`/`@bp.get` (Flask), FastAPI router decorators, Django `urls.py` `path()`/`re_path()` targets, Express `app.get(...)` |
| `handler` | Celery `@task`, Django signal `@receiver`, framework hooks such as Home Assistant `async_setup_entry` |
| `api` | a package's public surface: names in `__all__`, names re-exported by a package `__init__`; `main`/`exports` in `package.json` |
| `test` | test functions; kept separate so they never swamp the real entry points |
| `probable` | fallback: first-party functions nothing in the repo calls that reach a large part of the code |

Detection runs inside the parser and indexer pass that already reads every file;
config files (`pyproject.toml`, `setup.cfg`, `package.json`) are read once.

## 4. Exit points

**An exit point is where control or data leaves the codebase.** Calls into code
outside the repository are already edges with `external = true`; they are now
classified by a small table of known modules, with anything unknown kept as
`library`.

| Kind | Examples |
|---|---|
| `network` | `socket`, `http.client`, `urllib`, `urllib3`, `requests`, `httpx`, `aiohttp` |
| `database` | `sqlite3`, `psycopg`, `psycopg2`, `pymysql`, `sqlalchemy`, `redis`, `pymongo` |
| `filesystem` | `open`, `os`/`shutil`/`pathlib` file operations, `tempfile` |
| `process` | `subprocess`, `os.system`, `os.exec*`, `multiprocessing` |
| `output` | `print`, `sys.stdout`/`sys.stderr`, `logging` |
| `library` | any other external call |

Errors that escape an entry point (`RAISES` not handled on the way) and values an
entry point returns are exits too; they come with the tree (§5), since they need
to know which entry point is being followed.

## 5. The reading tree

A call graph has loops and shared helpers, so it isn't a tree. It becomes one with
the **dominator tree**, the standard compiler construction:

> B sits under A when **every path from an entry point to B passes through A**.

A virtual root links to every entry point. Then:

- feature code nests under its feature (only reachable through `Session.request` →
  sits under `Session.request`);
- shared helpers rise to where paths converge, onto a "shared" shelf near the root —
  the way a person explains a codebase: these are the features, these are the
  utilities they share;
- cycles and recursion stop mattering; every function has exactly one parent;
- it is near-linear to compute (Cooper–Harvey–Kennedy), so it is rebuilt in full on
  every index run and cannot drift.

**Reading order**: siblings are ordered by where their call sites appear in the
parent (logic flow already numbers them), so each entry point reads as a story:
`requests.get → api.request → Session.request → prepare_request → send → (exit:
network via urllib3)`.

**Unreached code** goes into its own bucket, labelled with the likely reason
(no callers at all; only called dynamically; only reached from tests).

Per-entry trees (dominators from one entry point) back the walk-through; the
whole-repo tree backs "you are here".

## 6. Storage

The tree is structure, so it lives in the graph store: a `tree_parent` and
`read_order` per node and an `entry_kind`/`exit_kind` per node or edge.

Vectors stay as today — exact cosine over numpy matrices loaded from SQLite — behind
the `Searcher` interface. About 50k functions is ~77 MB and a millisecond per query
with no server to run. For very large repositories (roughly 200k+ functions) an
embedded vector database (`sqlite-vec` or LanceDB: a file, no server) plugs in
behind the same interface. Step 1 measures where the real limits are before that
choice is made.

## 7. Building efficiently

1. Parse files in parallel across cores (each file is independent).
2. Re-resolve only changed files and the files that import them.
3. Detect entry and exit points during that same parse.
4. Rebuild the dominator tree and reading order in full each run (cheap).
5. Embed only functions whose body changed (already the case).
6. Write opt-in summaries top of tree first — entry points and the functions that
   dominate large subtrees — so a partial budget covers what readers need most.
7. Keep the map fresh with a git hook or watcher.

## 8. For the agent: graph-RAG with a "you are here"

- Every `search_code` hit carries its route: *you are here: `requests.get →
  api.request → Session.request`, line 428; leads to: network exit via urllib3*.
- `start_here`: entry points ranked by how much code they reach, with summaries —
  the table of contents.
- `locate(issue)`: for an issue with no searchable word, the 2–3 likeliest starting
  functions, each with its route from an entry point.
- `walk(entry)`: one entry point's story in reading order, a page at a time, ending
  at its exits.

Results look like what agents already consume: paths with line numbers and short
slices.

## 9. For people: the walk-through

The browser map gains a second view:

- **Atlas** (today): nested discs by folder — where code lives.
- **Route**: pick an entry point; the tree unfolds in reading order with
  next/previous steps; exits end the route, marked network, database, files…;
  shared helpers show where other routes join.

## 10. Hard parts

- **Dynamic code**: plugins, dependency injection, `getattr`, signals hide edges.
  Framework rules (§3) cover the common cases; the rest is labelled, not hidden.
- **Resolution errors** put a function under the wrong parent. The resolver's tests
  matter more once the tree depends on them.
- **Languages**: written when the map read Python and JS/TS only. Go followed, and 0.8.0
  added C, C++, Java, C#, Rust, PHP, Ruby, Kotlin and Swift. Entry rules for these
  nine (`main`; for C also syscalls, `module_init`, `EXPORT_SYMBOL`) are still a later step.

## 11. Build order and checks

1. **Measure** today's indexer on large repositories (time per stage, memory).
2. **Entry and exit detection**, checked against repositories whose entry points
   are known: `requests` (public API), Flask (`flask` CLI, routes), Django
   (management commands, `django-admin`), Home Assistant (integration setup hooks).
3. Dominator tree and reading order, with route checks on the same repositories.
4. Routes in `search_code` results; `start_here`, `locate`, `walk`.
5. Faster building: parallel parse, incremental resolve.
6. Route view in the browser map.
7. Agent re-test on SWE-bench tasks whose issues do not name the file.

## 12. Results

### Step 1: today's indexer at scale (2026-11-03)

Full index from scratch, no embeddings, one laptop CPU (16 cores, only one used),
shallow clones. Times vary by ±10–20% between runs (disk cache), so read them as
sizes, not benchmarks.

| Repository | Python files | Lines | Functions + classes | Edges | Time | Peak memory |
|---|---|---|---|---|---|---|
| requests | 37 | 12k | 820 | 3.7k | 0.5 s | 0.05 GB |
| Flask | 83 | 18k | 1.6k | 5.2k | 0.8 s | 0.05 GB |
| Django | 2,852 | 531k | 45k | 200k | 28 s | 0.4 GB |
| Home Assistant | 20,390 | 4.2M | 179k | 1.3M | 2.4–2.9 min | 1.8 GB |

Where the time goes (Home Assistant, first run): parse 76 s (54%), write to SQLite
30 s (21%), edges 8 s, docstrings 7 s, hierarchy 6 s, resolve 3 s. Cost grows
roughly linearly with size (Home Assistant is ~8× Django's code and ~6× its time).

- **Parsing is the bottleneck, and it runs on one core.** Parallel parsing (§7.1) is
  the first optimisation.
- **Writing is second.** Worth a look once parsing is parallel.
- Memory is no constraint at this size: 1.8 GB for 4.2 million lines.
- Embeddings were not measured yet (179k nodes through a CPU embedding model is its
  own question; the vector store choice in §6 waits on it).

### Step 2: entry and exit points (2026-11-03)

Built in `src/repo_insight/boundaries.py`, stored in a new `boundaries` table
(schema v9), rebuilt after every index run. Tests: `tests/test_boundaries.py`.

| Repository | Found | Matches what the project documents |
|---|---|---|
| requests | 23 API, 2 scripts | `requests.get/post/put/…/request`, `Session`, the exceptions; `python -m requests.help` |
| Flask | `flask` console script, 4 CLI commands, 15 routes, 28 API | `flask.cli.main`; `run`, `routes`, `shell`, the tutorial's `init-db`; the tutorial's `login`, `register`, `create`…; `Flask`, `Blueprint`, `request`… |
| Django | `django-admin`, 31 management commands, 18 routes, 8 handlers, 4 API | `execute_from_command_line`; `migrate`, `createsuperuser`, `collectstatic`…; the admindocs and auth views; `AppConfig.ready`; `django.setup` |
| Home Assistant | `hass`, 6,704 integration hooks, 34 scripts | `homeassistant.__main__.main`; `async_setup`/`async_setup_entry`/`async_unload_entry` in every integration |

Exits found (non-test code): Django 30 database, 13 network, 15 process, 204
filesystem; Home Assistant 1,090 database, 397 network, 33 process, 391 filesystem,
9,591 logging/output.

Fixed on the way, because the tree depends on them:

- **Resolver: name mangling.** A function-local `from django.apps import apps` in
  `django/__init__.py` was taken as a package re-export, so "django.apps" meant
  "django.apps.apps" and names under it grew round after round
  (`django.apps.registry.apps.registry…`). A re-export can no longer rename a real
  module. 33 mangled ids → 0.
- **Resolver: star re-exports.** `from .fields import *` in a package `__init__`
  now re-exports the module's public names (its `__all__` when present). Calls to
  Django's own code that were marked external fell from ~16.8k to ~10.4k; the rest
  are mostly methods on untyped objects (`connection.cursor()`), which static
  parsing cannot resolve.
- **Parser: module-level code.** Calls outside functions now keep their guard
  (`if __name__ == "__main__":`), and names used outside functions are recorded.
  Names inside import statements and assignment targets are no longer counted as
  reads.
- **New edge kind `REFERS`**: a function or class used as a value, not called — a
  view in `urlpatterns`, a callback handed to a registry. This is how dynamic code
  wires itself up; Home Assistant has 143k of them, Django 4.7k. The reading tree
  (step 3) can follow them.

Known gaps:

- Home Assistant's own HTTP views (`HomeAssistantView` subclasses registered with
  `hass.http.register_view`) and service handlers are not routes/handlers yet.
- Network/database exits are classified by module, so `urllib3.util.parse_url`
  counts as network though it only parses a string.
- JavaScript/TypeScript: only `package.json` `bin`/`main`; no Express routes yet.
- "Probable" entry points (code nothing else reaches) come with the tree in step 3.
  *(Done there.)*

### Step 3: the reading tree (2026-11-03)

Built in `src/repo_insight/reading_tree.py`; tables `reading_tree` and `tree_links`
(schema v11); rebuilt after every index run. Tests: `tests/test_reading_tree.py`.

What it stores for every non-test function and class:

- **Tree parent** — its immediate dominator: what every route to it passes through.
  Entry points hang from `<root>`; code several entry points reach with nothing in
  common sits on `<shared>`; code no entry point reaches under `<unreached>`, below
  "probable" entry points with a reason ("nothing in the code calls it", "only tests
  call it").
- **Reading order** — position in a depth-first walk that takes calls in source order.
- **Route** — the shortest path from a real entry point (`via`, `hops`), and how each
  step is linked: a call in the code, or implied — and if implied, how (a name match
  is shown as a guess).

Three views read from it (`place`, `children`, `walk`):

- **Where am I** (`place`): Django's `BaseHandler.get_response` →
  `runserver Command.handle → run → inner_run → get_handler →
  get_internal_wsgi_application → get_wsgi_application → WSGIHandler →
  WSGIHandler.__call__ [instance call] → BaseHandler.get_response`. Home Assistant's
  `bootstrap.async_setup_hass` → `__main__.main → runner.run → setup_and_run_hass →
  async_setup_hass`.
- **The tree** (`children`): structure and "must pass through".
- **The story** (`walk`): what happens from a function, following its calls (and
  labelled implied links) in source order, each function told once. Flask's
  `wsgi_app` reads `request_context → full_dispatch_request → preprocess_request →
  dispatch_request → handle_user_exception → finalize_request → make_response →
  process_response`. The walk follows calls rather than the dominator tree because
  heavily shared code has no subtree of its own (every Django management command runs
  through `BaseCommand`), yet a reader asking what `runserver` does wants its calls.

Links the code implies, added because the call graph alone left most code unreached:

| Link | Why | Django | Home Assistant |
|---|---|---|---|
| class → `__init__`/`__new__`/`__post_init__` | calling a class runs them | 739 | 6,850 |
| class → `__call__` | calling an instance runs it | 29 | 86 |
| base method → overrides | a call may land in any | 1,781 | 16,741 |
| class → other dunder methods | `str()`, `==`, `with` run them | 732 | 318 |
| untyped `x.name()` → methods called `name` (≤ 3 of them) | a labelled guess | 5,066 | 31,369 |
| entry-point class → its public methods | the framework calls them | 1,266 | 4,334 |

Resolver fixes made on the way (they change the graph itself, so every tool gains):

- **Inherited methods**: `self.get_response()` in `WSGIHandler` now reaches
  `BaseHandler.get_response`; before, it looked external and the whole request path
  was unreached.
- **Methods on a new object**: `Notifier().send()`, `sessions.Session(cfg).request()`.
- **API in subpackages**: names any non-test package re-exports are API entry points
  (`django.db.models` → `QuerySet`, `Model`).

Coverage (share of non-test functions and classes no entry point reaches):

| | Before the fixes | After |
|---|---|---|
| requests | 55% | 32% |
| Flask | 70% | 58% |
| Django | 95% | 55% |
| Home Assistant | 75% | 51% |

Building the tree takes 0.5 s for Django and ~4 s for Home Assistant (179k nodes).

What remains unreached, and why (from the breakdown before the last fixes):

- **Calls on objects whose type the parser cannot see**, when more than three methods
  share the name. requests' `HTTPAdapter.send` is the example: `adapter =
  self.get_adapter(url)` then `adapter.send(...)`, and four methods are called `send`.
  **Next resolver step: local variable types** — from a constructor
  (`x = Foo()`), a `with Foo() as x`, an annotation (`x: Foo`), or a call whose return
  type is annotated (`get_adapter(...) -> BaseAdapter`).
- **Code reached by string**: Home Assistant's config-flow steps are dispatched by
  `getattr(self, f"async_step_{step_id}")` (its biggest unreached subtrees); Django's
  system checks through registries. Framework rules can name these, as for hooks.
- **Genuinely unused code**, and code only tests call (labelled as such).

### Step 4: the tree for agents (2026-11-03)

Built in `src/repo_insight/mcp/reading.py`; CLI `repo-insight start | locate | walk`.
Tests: `tests/test_mcp_reading.py`.

| Tool | Answers | Typical size |
|---|---|---|
| `start_here` | entry points by kind, ranked by how much code each route leads to; the shared shelf; what nothing reaches; exit counts | 650 tokens (requests) – 2,000 (Django) |
| `locate` | issue text → three places to start, each with its route | ~300 tokens |
| `walk` | what happens from a function: calls in source order, indented, `[if]`/`[guess]` marked, exits (`⇥ database: …`) where they happen | ~300 tokens for 25 steps |
| `search_code`, `get_node` | every function or class result carries `you_are_here`: `[cli] runserver.Command.handle → Command.run → … → BaseHandler.get_response`; `get_node` also its exits | +1 line per result |

The tool list grew from 16 to 19 tools: about 2,010 tokens with the instructions
(was ~1,650).

**Does `locate` beat search?** 80 SWE-bench Verified tasks (seeded, spread over the
12 projects), each mapped at its base commit, no embeddings:

| Top three holds… | `locate` | `search_code` |
|---|---|---|
| a file the real fix changed | **49 / 80** | 38 / 80 |
| a function the real fix changed | **22 / 80** | 13 / 80 |

Task by task, files: `locate` alone 15, search alone 4 (sign test p = 0.02);
functions: 12 against 3 (p = 0.04). What made the difference is reading the issue
as code: functions named like its code words, functions that *call* them (an issue
quoting `builtin_str(method)` points at the caller), and functions in files it
names, fused with search by reciprocal rank. Two variants lost: putting code no
entry point reaches last (39 files, 17 functions: bugs live there too), and
ranking named files first (no gain over the fused signal).

A first check against the demo repositories at HEAD was misleading and is not
used: there the fix has already removed the code the issue quotes.

Also fixed on the way: maps from before this change crashed on open (the schema
script indexed a column older tables lack; now migrated first, with a test); a method
handed on as a callback (`self._get_response`) counts as reached; a guessed step
in a walk is shown but not followed, so a wrong name match cannot fill the story.

Open: the walk still stops at calls on untyped objects with common method names
(`cli.main()` in Flask's console script "leads to 1"); local variable types (step 3's
note) fix both.

### Step 5: building faster (2026-11-03)

Same laptop (16 cores), no embeddings. "First index" starts with no map at all.

| | Before | After |
|---|---|---|
| Home Assistant, first index | ~170 s (2.4–2.9 min) | **91 s** |
| Django, first index | 28 s | **17 s** |
| Home Assistant, one file edited, bodies only | 29 s | **5.2 s** |
| Home Assistant, one file edited, structure changed | 29 s | 22 s |
| Django, one file edited, bodies only | 3.8 s | **1.2 s** |
| Home Assistant map file | 1.41 GB | 1.30 GB |

What changed, in order of effect:

1. **Parsing in parallel** (`_parse_all`, `parse/worker.py`): Home Assistant's parse
   went from 76–80 s to 15 s, Django's from 12 s to 2.6 s. Workers are plain
   subprocesses (`python -m repo_insight.parse.worker`), one per core but one, at
   most 16 (`REPO_INSIGHT_WORKERS` overrides; 1 turns it off), used from 64 files
   up. Not `multiprocessing`: spawn and forkserver re-import the caller's main
   module in every worker, which re-ran any script without a `__name__` guard and
   would have started another MCP server inside each worker (its `__main__` calls
   `main()`); fork is unsafe in the threaded server. A worker that crashes costs
   time, not files: whatever it did not return is parsed in-process.
2. **Package files are no longer re-read on every run.** Each `__init__.py`'s
   re-exports are stored (`reexports` table); an unchanged one is re-read only
   when a module it star-imports changed. A one-file edit to Home Assistant
   re-parsed 2,939 files; now 1. This also fixed a silent loss: on incremental runs,
   `from .x import *` lost its names whenever `x` itself was unchanged (they now
   come from the stored map).
3. **Whole-repo passes are skipped when an edit leaves the structure alone**
   (`_structure`): same functions, decorators, docstrings, links (with counts and
   call order) and module-level guards. The folder tree, entry/exit points and
   reading tree cost Home Assistant 15 s per run; the fields they own on rewritten
   nodes (a module's folder and generated summary, depths) are carried over, and
   orphaned symbols are adopted as the full pass would. Tests check the result
   equals a fresh index for body edits, new calls, a new `__main__` guard and a
   nested class.
4. **Search rows written once** (`defer_search_rows`): an index run rewrote each
   function's FTS row three times (node, step list, docstring summary): 11 s of
   Home Assistant's write, now 2.7 s once.
5. **Batched writes** for step lists and docstring summaries; a 128 MB page cache.
6. **Edges stored in key order** (`WITHOUT ROWID`, schema v13), without the
   indexes by source (the key serves it) and by file (a file's edges go with its
   nodes). Saved about 110 MB, less than expected: rows inserted out of key order
   leave pages part-full. Sorting rows before insert did not change the timing.
7. **A rebuild no longer compacts the old file** before refilling it (14 s).

Where the time goes now (Home Assistant first index, 91 s): write 22 s, parse 15 s,
commit 12–14 s, edges 9 s, hierarchy 7 s, reading tree 6 s, boundaries 3.5 s,
resolve 3.5 s. Open:

- **Structural edits still rebuild the whole-repo passes** (15 s on Home
  Assistant). Making the hierarchy, boundaries and tree incremental is the next
  step for large repositories.
- **Bytes written**: the map is 1.3 GB for 4.2 M lines; edges are half of it.
  Shorter keys (integer ids instead of dotted names) would cut write and commit
  time most, but touch every query.
- **A full-rebuild path** that writes a fresh file with journaling off and swaps
  it in would avoid the write-ahead log's double write (the commit).

### Step 6: walking the code in the browser map (2026-11-03)

`repo-insight ui` (`viewer/__init__.py`, `viewer/template.html`). Tests:
`tests/test_viewer.py::TestReadingOnTheMap`. Checked by eye in headless Firefox on
Flask and Django.

- **Start here** opens the overview: entry points by kind (console, script, cli,
  route, handler, api), each with the evidence that made it one and how much code
  it leads to; the shared shelf; how much nothing reaches.
- **A story** (pick an entry point, or "▶ walk from here" on any function): the
  step list in the side panel with back / next (← → keys); on the map the route so
  far is drawn as a path, each step from the step that made the call, conditional
  and guessed calls dashed, the current step ringed and centred; only steps told so
  far are labelled. Exits (`⇥ database: sqlite3.connect`) sit under the steps that
  leave the code. A link opens a story at a step: `map.html#walk=<name>&step=7`;
  `#node=<name>` opens a function.
- **You are here** on every function and class: its route from an entry point,
  each step clickable, guessed steps marked `?`, or "unreached: why"; its exits.

Stories are computed in Python with the same `walk` the agents get, over the nodes
the page shows (`walk(..., within=…)`); steps off the map are counted ("+1 off map"),
not dropped. The page only plays them, so there is one walk to keep right. Entry
points' stories are always kept on the map whole, whatever `--max-nodes` says.
Cost: 0.2 s and 0.19 MB on Home Assistant (the page's size there is dominated by
always drawing all 20,000 modules: 31 MB, a known issue that predates this step).

Found on the way:

- **The map drew nothing when a function had exits**: the exits list took the key
  `x`, which is the node's position. Renamed `ex`; a test checks no field overwrites a
  position.
- **Name-matched guesses on built-in method names were mostly wrong**: Django's
  version check "called" a GIS list class's `append`. Calls named like a method of
  `list`, `dict`, `str`, `set`, `bytes` or a file are no longer matched by name.
  Coverage barely moved (Django 52% unreached, Home Assistant 48%).
- The security test caught two numbers interpolated without `Number()`.

Open: the page's size on very large repositories (all modules are always drawn);
labels still collide where a story's steps sit inside one module's disc.

### Test on a large, unseen codebase: Sentry (2026-11-03)

Sentry: 3.5 M lines, 18,402 files (8,479 Python, 10,213 TypeScript/JavaScript),
Django + Celery backend, React frontend in a pnpm workspace. None of the rules had
seen it. Laptop, no embeddings.

**Results after the fixes below**

| Check | Result |
|---|---|
| First index | 72 s, 129k functions and classes, 849k edges, 1.0 GB map, 1.6 GB peak memory, 0 parse errors (12 minified bundles skipped) |
| One file edited | 5 s (body only, Python or TypeScript); 18 s when the structure changes |
| Entry points | `sentry` console script, 95 CLI commands, 707 API endpoints, 385 background tasks, 94 scripts |
| Unreached code | 62% (frontend routes are lazy `import()`s, not followed yet) |
| `locate` vs `search_code`, 40 of Sentry's own fix commits (commit message as the issue, map at the parent) | file in top 3: **21 vs 13** (locate alone 8, search alone 0, p = 0.008); function: 11 vs 8 (p = 0.25); TypeScript fixes: 6 vs 2 of 17 |
| MCP server over stdio, no map yet | handshake 0.7 s; first call waits 20 s then reports progress; later progress answers < 0.05 s; map ready after 84 s; first start_here 0.05 s, locate 0.05 s |
| Browser map | 31 MB page (all 20k+ modules drawn: known issue); entry stories play correctly (`save_event`, CLI commands) |

**What the test found, and the fixes** (each with a test):

1. **TypeScript path aliases were ignored.** Sentry imports itself as `sentry/…`, a
   pnpm workspace dependency (`"sentry": "workspace:@sentry-internal/app@*"`), so its
   frontend's calls into its own code looked like calls into a library (70k
   "library exits"). New `parse/js_aliases.py` reads tsconfig `paths`/`baseUrl`
   (JSON with comments, `extends`) and workspace packages (pnpm/npm workspaces,
   `workspace:`/`link:`/`file:` dependencies).
2. **Incremental runs lost JS imports of unchanged files**: specifiers were resolved
   against the files parsed in this run only.
3. **React tests counted as product code**: `.spec.tsx`/`.test.jsx` were not test files.
4. **Class-based views collapsed into one**: `XEndpoint.as_view()` resolves to the
   inherited base method, and the route was lost; call sites now keep the class
   (87 → 707 routes, with 5 below).
5. **412 modules had the wrong name** (`src.sentry.…` beside `sentry.…`): folders
   without `__init__.py` inside a package (PEP 420) broke the package chain.
6. **A quadratic import remap**: 465 million string comparisons; resolve 26 s → 1.8 s.
   First index 102 s → 72 s.
7. **Every MCP call blocked 20 s while a first index ran**, index_status included;
   now only the call that starts it waits.
8. **First reading-tool calls loaded the whole graph** (861k edges, 6.4 s) to format
   names; they now read single nodes (start_here 6.5 s → 0.07 s).
9. **Same-file functions handed on as values were dropped** (`func = cli`), and
   logger calls were matched by name to unrelated `info` methods.
10. **Every index run re-read all 490 JS `index` files**, for nothing: 20 s per edit.
11. General rules that helped every project (Sentry 74% → 62% unreached, Home
    Assistant 48% → 40%, Django 52% → 46%): task decorators named `*_task`;
    properties; framework-called public methods inherited from a base class;
    each workspace package's `main`.

**Still open**

- Lazy `import()` and JS re-exports through `index` files are not followed.
- The first `search_code` and `walk` on a cold server take 2–5 s.
- The browser map page draws every module (31 MB for Sentry).
- Structural edits re-run the whole-repo passes (about 15 s on large repositories).
