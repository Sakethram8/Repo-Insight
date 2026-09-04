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

```bash
pip install -e .              # core: index, graph, search, MCP, browser map
pip install -e '.[js]'        # + JavaScript / TypeScript
pip install -e '.[embed]'     # + semantic search (ONNX, ~150 MB, no torch)
pip install -e '.[llm]'       # + LLM-written summaries
pip install -e '.[all]'
```

Python 3.10+.

## Quick start

```bash
repo-insight index .                    # build the map
repo-insight search "where are sessions validated"
repo-insight show app.auth.login        # summary, signature, every relationship
repo-insight ui .                       # interactive map in your browser
```

Point a coding agent at it:

```bash
repo-insight install-mcp .              # prints the config for Claude Code / Codex
repo-insight serve .                    # MCP over stdio
```

## Use it from a coding agent

`install-mcp` writes a standard MCP stdio entry. For Claude Code, save it as
`.mcp.json` in the project root:

```json
{
  "mcpServers": {
    "repo-insight": {
      "command": "python",
      "args": ["-m", "repo_insight.mcp", "--repo", "."]
    }
  }
}
```

Fourteen tools, chosen so an agent rarely needs two calls where one would do:

| Tool | Answers |
|---|---|
| `search_code` | "where is X handled?" — hybrid semantic + keyword, returns summaries |
| `get_node` | everything about one symbol, including every relationship and what flows across it |
| `get_source` | the code, by name — no file or line numbers needed |
| `who_calls` | blast radius with call chains: what breaks if this changes |
| `what_it_calls` | dependency radius: what this actually does underneath |
| `data_flow` | values read, written, accepted, returned, raised — and who consumes the output |
| `path_between` | how does the request reach the database? |
| `module_map` | architecture: modules, their summaries, their dependencies |
| `explain_change` | pre-edit briefing: what it does, what breaks, which tests cover it, risk |
| `find_tests` | which tests exercise this, directly or transitively |
| `diff_impact` | what the current diff touches — precise to changed line ranges |
| `index_status` | what's indexed, how much is summarized |
| `reindex` | refresh after edits (incremental) |
| `store_summary` | agent writes back what it learnt; cached for every future session |

## What's in the graph

**Nodes**: modules, classes, functions and methods. FQNs match what you would
actually import — a `src/` layout yields `pkg.mod.fn`, not `src.pkg.mod.fn`.

**Edges**:

| Kind | Meaning |
|---|---|
| `CALLS` | control flow |
| `IMPORTS` | module → module |
| `INHERITS` | class → base class |
| `CONTAINS` | module → class → method |
| `READS` | a function reads a value owned by another module |
| `MUTATES` | a function writes a value owned by another module |
| `ACCEPTS` | an in-repo type flows in through a parameter |
| `RETURNS` | an in-repo type flows out |
| `RAISES` | an in-repo exception escapes |

The last five are the data-flow layer — what a call graph alone cannot tell you.

## Summaries

Three sources, cheapest first. Each is cached against the node's **body hash**, so
a summary is paid for once per version of a function and survives every re-index
until that function actually changes.

1. **Docstrings** — free, applied automatically during indexing.
2. **LLM** — a batched pass over code skeletons (implementation stripped, control
   flow kept), writing node summaries and descriptions of what flows across the
   significant edges.
3. **Agent write-back** — an agent that just read the code calls `store_summary`,
   and every later session gets it for free.

```bash
repo-insight summarize . --dry-run       # what it would cost, before spending
repo-insight summarize .
repo-insight summarize . --model claude-haiku-4-5    # far cheaper for a large repo
```

The default model is `claude-opus-5`. For bulk summarization of a big repository
a smaller model is usually the right call — `--dry-run` prints the estimate so
that's your decision, not a silent default.

Local models work too, and nothing leaves your machine:

```bash
export REPO_INSIGHT_SUMMARY_URL=http://localhost:11434/v1   # Ollama, LM Studio, vLLM…
export REPO_INSIGHT_SUMMARY_MODEL=qwen2.5-coder
```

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

One self-contained HTML file — no server, no CDN, nothing fetched. Functions are
clustered inside their module, sized by how many callers they have. Click a node
for its summary and every relationship; toggle edge kinds; `/` to search. Layout
is computed at build time, so it opens instantly and stays smooth.

## CLI

```bash
repo-insight index [path] [--rebuild] [--no-embed] [--summarize]
repo-insight summarize [path] [--model M] [--limit N] [--dry-run] [--rewrite-docstrings]
repo-insight search QUERY [-k N] [--kind function|class|module]
repo-insight show FQN [--source]
repo-insight flow FQN
repo-insight map [MODULE]
repo-insight impact [REF]
repo-insight ui [path] [--out FILE]
repo-insight status [path]
repo-insight serve [path]
repo-insight install-mcp [path]
```

`-C PATH` sets the repository for any command.

## Re-indexing is incremental

Files are diffed by content hash; unchanged files are never reparsed. Summaries
and embeddings survive, including for untouched functions in a file you edited.
An agent can call `reindex` after every edit cheaply.

## Configuration

Everything optional. See `.env.example`.

| Variable | Purpose |
|---|---|
| `REPO_INSIGHT_EMBED_BACKEND` | `auto` (default), `fastembed`, `remote`, `none` |
| `REPO_INSIGHT_EMBED_URL` / `_MODEL` / `_KEY` | OpenAI-compatible embeddings endpoint |
| `REPO_INSIGHT_SUMMARY_BACKEND` | `auto` (default), `anthropic`, `openai`, `none` |
| `REPO_INSIGHT_SUMMARY_MODEL` | default `claude-opus-5` |
| `REPO_INSIGHT_SUMMARY_URL` / `_KEY` | OpenAI-compatible chat endpoint for local models |
| `ANTHROPIC_API_KEY` | enables the Anthropic summary backend |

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

## Development

```bash
pytest                      # 260 tests, ~3s, no network or services required
```

## License

MIT
