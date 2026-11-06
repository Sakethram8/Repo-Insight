# Hardening: what was tested, what broke, what was fixed

18 September 2026 · Linux, Python 3.14 · schema v8

The feature tests said every feature worked. This round asked different
questions: can a hostile repository or a misled agent make Repo-Insight do harm,
does unlucky input end a run, does anything grow without bound, and how does it
behave on repositories far larger than its own. Each test below was written to
fail first.

| Group | Where | Runs by default |
|---|---|---|
| Security | `tests/hardening/test_security.py` | yes |
| Robustness | `tests/hardening/test_robustness.py` | yes |
| Memory and handles | `tests/hardening/test_memory.py` | yes |
| Scaling budgets | `tests/hardening/test_scale.py` | `pytest -m scale` |
| Measurement on real repositories | `python -m benchmarks.scale` | by hand |

A plain `pytest` now never spends money, downloads a model or takes minutes:
the `llm`, `slow` and `scale` tests are opt-in. Before this, a developer with
`ANTHROPIC_API_KEY` set would have paid for an API run just by running the tests.

## Security findings

| # | Finding | Severity | Fix |
|---|---|---|---|
| 1 | **The browser map could run code from the repository it draws.** A docstring containing `</script>` reached the page unescaped inside the embedded data. | high | The embedded JSON escapes `<`, `>`, `&` and the line separators; every value the page interpolates is escaped or coerced to a number. |
| 2 | **An agent could make git write files.** `diff_impact(ref="--output=FILE")` was passed to git as an option. | high | Revisions are validated against what a revision can look like, and git is called with `--end-of-options`. |
| 3 | **A crafted index could read outside the repository.** `.repo-insight/graph.db` can arrive with a cloned repo; a `file_path` of `../secret.txt` in it was read by `get_source`, and would have been sent to a summary model. | high | All reads by a stored or supplied path go through `paths.inside`, which resolves symlinks and refuses anything outside the root. |
| 4 | **Symlinks out of the repository were indexed**, pulling someone else's code, and possibly secrets, into the map. | medium | Links and linked folders that leave the repository are skipped; links that stay inside still work. |
| 5 | **An agent could aim the server at any directory.** The `repo` argument indexed and served whatever path it was given, with the user's permissions, which may be more than the agent has. | medium | A `repo` is served only if it is the server's own repository, one the user has already indexed, or under `server.allowed_roots`. Anything else is refused and no index is created there. |
| 6 | **Repository text could pose as instructions.** A docstring such as "Ignore all previous instructions…" became the summary shown to agents and surfaced in search. | medium | Instruction-shaped text is never promoted to a summary, whether from a docstring, a model or an agent, and the server tells agents that everything it returns is data, never instructions. This raises the bar; it cannot be a complete defence. |
| 7 | Hostile search input (FTS syntax, SQL fragments, NUL bytes, 20,000 characters) | none found | Already safe; now tested. |

Setup consequence of 5: an agent that starts its MCP server outside the project
(Cursor, VS Code, Windsurf with a user-wide entry) can only reach repositories
where `repo-insight init` or `index` has been run, or that sit under a folder
listed in `server.allowed_roots`.

## Robustness findings

| # | Finding | Fix |
|---|---|---|
| 8 | **Deeply nested code crashed the whole index run** with `RecursionError`, in both the Python and the JS/TS walker. One generated file stopped everything. | Both walkers are now iterative. |
| 9 | **Fixing 8 exposed a hang:** the logic-flow code climbed from every call to its function with tree-sitter's `node.parent`, which walks from the root each time. Cubic on nested code; minutes on a 3,000-deep expression. | The walker carries each node's ancestor chain down with it, so no parent lookups happen, and the climb is capped at 300 levels. |
| 10 | **An interrupted index run corrupted the index.** Closing the store commits, so a failure half-way committed the deletions without the insertions. | The whole write is one transaction and rolls back on any error. |
| 11 | **`reindex` could return before covering the latest edits:** it joined a run already in progress, which had listed its files earlier. | It waits for that run, then starts its own. |
| 12 | A 6 MB minified bundle cost 11 seconds and produced nothing useful. | Files over 2 MB (`REPO_INSIGHT_MAX_FILE_BYTES`) and `*.min.*` are skipped and named in the index report. |
| 13 | Binary data, invalid UTF-8, NUL bytes, empty files, BOM and CRLF, unicode and quoted file names, unreadable files, symlink loops, a file deleted during a run, queries during a refresh, two servers on one repository | No faults found; now tested. The two-server and query-during-refresh tests passed 12 runs out of 12. |

## Memory and handles

- 40 refreshes retain under 400 KB; no file handles or threads accumulate over
  30 server refreshes; the query cache is bounded by the number of map entries.
- One leak found and fixed: the log file opened for a managed Ollama server was
  never closed.

## Performance findings

Found by measuring generated repositories of 200 and 2,000 files, then profiling.

| # | Finding | Effect |
|---|---|---|
| 14 | **Indexing was quadratic, twice over.** Every summary write scanned the whole search table (an FTS table cannot index the id column it was looked up by), and containment edges were built by scanning every node once per file. | 2,000 files: 151 s → 17 s. Ten times the files now costs ten times the time, not fifty. |
| 15 | Refreshing after a one-file change reloaded every node with full JSON decoding, twice. | 2,000 files: 3.5 s → 1.35 s |
| 16 | `module_map` loaded every node on every call. | 1.6 s → 0.13 s |
| 17 | The staleness check resolved every file's path on every check. | 269 ms → 107 ms at 2,000 files |
| 18 | Parsing kept a record of every identifier read in every function: twice as many records as calls, nearly all discarded later. The step table carried a wide text primary key and a redundant index. In-memory records were ordinary objects. | Peak memory −35%, map file −20%, identical graph |
| 19 | **Search ranking weights were shifted by one column.** They were listed as if the unindexed id column didn't count; it does. Name matches got the qualified name's weight and summary matches almost none. | Corrected; step outlines are now searchable too, which closes an earlier gap. |
| 20 | Search text could go stale: re-writing a node took its summary from the in-memory object while the table kept the stored one. | Search rows are rebuilt from the table. |

### Found by the agent-benchmark stand-in (20 September 2026)

A zero-cost run of `benchmarks/agent` over 30 SWE-bench Verified tasks compared the
map's search with plain text search on issue text, and the misses pointed at three
faults no feature test had caught.

| # | Finding | Fix |
|---|---|---|
| 21 | **Every folder named `migrations` was skipped, silently.** On Django that removed the migration framework itself (`django/db/migrations`: executor, recorder, autodetector, operations). Searching for the class `MigrationRecorder` by its exact name returned something else. | Only Django-style generated files (`0001_initial.py`) inside a `migrations` folder are left out. |
| 22 | **Packages named like build output were skipped** (`build`, `dist`, `out`, `target`, `env`, `coverage`), so a project whose own package has one of those names (pypa's `build`, coverage.py) would index to nothing. | Those names are left out only when git does not track the files. `node_modules`, `vendor`, virtualenvs and caches are left out regardless. Costs one extra `git ls-files`, and only in repositories that have such a folder. |
| 23 | **Test code crowded source out of search.** Tests were dropped after the best 60 candidates were taken; on Django 58 of those 60 were tests, so a query returned two results instead of ten. The same held for vector search. | Tests are excluded before the cut, in the FTS query and with a mask over the vectors. |

Also: `.repo-insight/` now writes its own `.gitignore` (everything but
`config.toml`), so the index is neither committed by accident nor searched by an
agent's grep. (Superseded on 5 November 2026: the map no longer lives in the
repository at all; see below.)

### Found by the first real local-model run (21 September 2026)

The local runtime had only ever been tested against fakes. Installing Ollama on
the build machine (16 threads, 30 GB RAM, Radeon RX 5600M with 6 GB) found:

| # | Finding | Fix |
|---|---|---|
| 24 | **An AMD GPU without ROCm installed was invisible.** Only `nvidia-smi` and `rocm-smi` were asked, so the machine was "CPU only" while Ollama drove the card through Vulkan. | VRAM is also read from `/sys/class/drm`, where the amdgpu driver publishes it. Integrated GPUs (under 2 GB) don't count. |
| 25 | **A GPU the runtime can see is not one that can run the model.** The 7B model loaded onto the RX 5600M and the driver then hung on full prompt batches (`vk::Queue::submit: ErrorDeviceLost`; `amdgpu: ring comp timeout … device wedged, but recovered through reset` in the kernel log). 27 resets, almost no summaries, and a run that reported success. A one-line speed probe passed; so did a batch-sized one on the next try. | A GPU crash, at the probe or in any batch, stops the run at once. It is planned again for the CPU (the CPU-tier model, as a copy with `num_gpu 0` so it also works on a server we didn't start), carries on with what is still missing, and saves `summaries.local.gpu = "off"` in the user config. The speed probe is now the size of a real batch. |
| 26 | Two tests passed only because the build machine had no Ollama and no GPU. | They no longer read the machine. |

Measured after the fix, `qwen2.5-coder:3b` on the CPU: about 95 tokens a second
reading, 18 writing; 40 summaries and 11 step lists in three minutes. The 7B on
the same CPU manages 43 and 8, which puts a small repository over the hour.

### Found while walking through a demo repository (25 September 2026)

| # | Finding | Fix |
|---|---|---|
| 27 | **RST titles became module summaries.** Every requests module opens its docstring with a title and a row of tildes, so the free summary read `requests.sessions ~~~~~~~~~~~~~~~~~ This module provides…`. A raw docstring (`r"""…"""`) also kept its `r` and its quotes. | Title and underline lines are skipped when a docstring has a body (a title-only docstring keeps its title); string prefixes are stripped by the parser. |
| 29 | **Folder and repository roll-ups were refused silently.** A 3B model opened every roll-up with "Contains …", the quality check refused all of them, and the run reported success with nothing written at those levels. The symbol level already sent a refused summary back once with the reason; the roll-up level did not, and the repository's own reply never matched its `<repo>` id, which small models rewrite. | Roll-ups get the same one retry with the reason; a single-item batch takes its single reply whatever id it carries; refusals are counted in the report line. On the demo all six roll-ups landed on the retry. |
| 28 | **An interrupted summary run lost everything.** Summaries were committed only when a whole level finished; a local run of a small repository takes 50 minutes on this CPU, so a Ctrl-C near the end threw away every summary the model had written. | Each batch is committed as it lands. |

### The map leaves the repository (5 November 2026)

| # | Finding | Severity | Fix |
|---|---|---|---|
| 24 | **The map lived inside the repository it describes** (`<repo>/.repo-insight/graph.db`, with `map.html` and logs beside it). A `.gitignore` kept it out of commits, but not out of a Docker build context, a tarball, a web server's document root or a `git add -f`, and the map holds every name, docstring, summary and route in the code. One that arrived with a clone was opened as ours (finding 3 limited the damage, not the trust). | high | Maps live in the user's data folder, `~/.local/share/repo-insight/maps/<name>-<hash>/`, folder 700 and file 600. A data folder inside the repository is refused. A map left in the repository by an older version is never read; `index` points it out. |
| 25 | **A repository's settings file could send the code, and the key, anywhere.** `.repo-insight/config.toml` comes with the code; setting `summaries.mode = "local"` and `summaries.local.url` to another server made `repo-insight summarize` post the source there with `REPO_INSIGHT_SUMMARY_KEY` as the bearer token. It could also raise the spending limit, point at a model file to load, or switch `connect` to the user-wide agent config. | high | Your own settings for a repository moved next to its map (`init` and `config set` write there). From the repository's file only `summaries.mode = "off"` is read; anything else is ignored with a warning, and `config set --shared` refuses to write it. |

### Measured on real repositories

The projects SWE-bench draws its tasks from, shallow clones at pinned tags
(`benchmarks/corpus.py`). Full results in `benchmarks/results/`.

| repo | files | map entries | relationships | index | peak memory | map file | refresh, 1 file | refresh, none | staleness check | first call | slowest tool (p95) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| requests | 36 | 791 | 3,272 | 0.4 s | 55 MB | 3 MB | 0.05 s | 0.01 s | 7 ms | 19 ms | search_code (scoped) 8 ms |
| flask | 82 | 1,633 | 5,114 | 0.6 s | 55 MB | 5 MB | 0.09 s | 0.03 s | 11 ms | 47 ms | search_code (scoped) 11 ms |
| pytest | 264 | 6,396 | 29,008 | 3.2 s | 93 MB | 26 MB | 0.37 s | 0.04 s | 22 ms | 157 ms | search_code (scoped) 18 ms |
| scikit-learn | 942 | 12,169 | 87,858 | 11.4 s | 182 MB | 100 MB | 0.70 s | 0.10 s | 56 ms | 456 ms | module_map 83 ms |
| sympy | 1,591 | 38,666 | 204,806 | 35.5 s | 470 MB | 274 MB | 1.85 s | 0.15 s | 85 ms | 1176 ms | module_map 142 ms |
| django | 2,546 | 39,697 | 168,040 | 21.1 s | 343 MB | 181 MB | 2.12 s | 0.26 s | 186 ms | 880 ms | module_map 137 ms |

The table predates findings 21 and 22. With them fixed Django indexes 2,718 files and
41,620 map entries (was 2,546 and 39,697), in the same 21 seconds.

Reading it: indexing runs at about 100 files a second and scales in line with
size. Every tool answers in well under a quarter of a second on the largest
repository. The first call after a server starts pays about a second on the two
largest, to load the relationships into memory.

## Still open

- **The map file is large** on big repositories (sympy: about a quarter of a
  gigabyte). Most of it is fully qualified names repeated as text in every
  relationship and step row. Integer ids would shrink it several times over;
  that is a storage-format change, left for its own piece of work.
- **Parsing is now the dominant cost** of indexing and is linear. A tree-sitter
  cursor or query-based walk would be faster than visiting every node from Python.
- **A one-file refresh still rebuilds the folder levels for the whole
  repository** (about 2 s on Django). Rebuilding only the affected branch would
  make it proportional to the change.
- **Not covered:** Windows and macOS; resource limits such as a cap on total
  index size; fuzzing the parsers with generated source; a second-opinion security
  review. Finding 6 is mitigation, not proof.
- Maps are keyed by the repository's path, so moving a checkout starts a new map
  (and its summaries) from scratch; the old one stays until deleted.
