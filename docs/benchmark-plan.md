# Agent benchmark plan

Status: harness for Stages 0 and 1 built; proved with a stand-in agent and one real run ($0.25); Stage 0 proper not started · 21 September 2026

## The question

Does a coding agent do better, or the same work for less, when it has
Repo-Insight? And how much is that worth: how far can the agent be constrained
before Repo-Insight stops making up the difference?

Three claims to test, in order of how confident we are that they hold:

| | Claim | Primary measure |
|---|---|---|
| H1 | **Cheaper.** At equal success, the agent with Repo-Insight uses fewer tokens, tool calls and turns. | tokens and turns per task |
| H2 | **Finds the right place.** It names the files and functions that need changing more often, and sooner. | localisation recall, turns to first right file |
| H3 | **Worth a step down.** An agent constrained in budget or model, with Repo-Insight, matches an unconstrained agent without it. | resolve rate against the fixed opponent |

H3 is the headline people will repeat, and the least certain. H1 and H2 are what
Repo-Insight is actually built to do, and they need no Docker to measure.

## Design

**The fixed opponent.** One agent configuration, never changed: Claude Code,
`claude-opus-5`, default effort, a generous turn cap, no Repo-Insight.

**The ladder.** The agent paired with Repo-Insight is degraded one rung at a
time. Budget first, model second:

| Rung | Treatment agent |
|---|---|
| 0 | same as the opponent, plus Repo-Insight |
| 1 | turn cap cut to 60% |
| 2 | turn cap cut to 35% |
| 3 | turn cap 35%, effort `medium` |
| 4 | turn cap 35%, effort `low` |
| 5 | `claude-sonnet-5`, full budget |
| 6 | `claude-haiku-4-5`, full budget |

Budget comes first for two reasons. It is the product claim ("the same result
with less searching"). And a smaller model has also memorised the benchmark
repositories less well, so a model step-down removes two things at once and the
result can't say which one mattered.

**Every rung runs twice: with Repo-Insight and without.** This is the one change
to the original idea that matters most. If Haiku with Repo-Insight ties Opus
alone, that means nothing unless Haiku alone does not also tie. The rung's own
control is the only way to say the map made up the gap.

```
            opponent (fixed)      rung k, no map      rung k, with map
resolve     ────── A ──────       ────── B ──────     ────── C ──────
the map's effect at rung k  = C − B
worth a step down           = C ≥ A  while  B < A
```

## Stages

Each stage gates the next. A flat result stops the spending.

**Stage 0: shakedown.** 10 tasks, both arms, one repeat. It passes when:
- every run produces a parsable log;
- cost and token counts are recorded;
- the treatment agent actually calls Repo-Insight tools. If it never does, the
  comparison measures nothing, and the fix is the server's `instructions` or the
  tool descriptions, not more runs.

**Stage 1: localisation. No Docker, about a tenth of the cost.**
- The agent is given the issue text and asked which files and functions need to
  change. It edits nothing.
- Ground truth is the files and functions the gold patch touches.
- Measures: recall and precision of the named files, turns and tokens to get
  there, which tools were used.
- Size: 100 to 300 tasks, cheap enough for 3 repeats.
- This tests exactly what Repo-Insight claims to improve. If it is flat here,
  the end-to-end stage will be flat too and is not worth paying for.

**Stage 2: end to end.** SWE-bench Verified subset, rung 0 only, opponent against
opponent plus Repo-Insight. Resolve rate by the official evaluator, plus every
cost measure.

**Stage 3: the ladder.** Rungs 1 to 6, each with and without.

**Stage 4: does it generalise.**
- Repositories and issues newer than the models' training cutoff
  (SWE-bench-Live or similar), to take memorisation out.
- A second agent (Codex), since the product claim is "any agent".
- Ablations:
  - free summaries against written ones;
  - without `logic_flow`;
  - without the folder levels;
  - to learn which parts earn their place.

## What is logged for every run

Tokens in and out, cost, turns, wall time, tool calls by tool, Repo-Insight
calls by tool, files opened, the turn at which a gold file was first touched,
the final patch, resolved or not. Raw agent transcripts are kept.

## Fairness rules

- **Same prompt** in both arms. The treatment arm differs only in having the MCP
  server registered; the server's own `instructions` do the introducing.
- **Same caps** on turns and wall time within a rung.
- **The index is built at the task's base commit**, before the clock starts, and
  never sees the fix or the hidden tests. Its build time is reported separately
  (measured: Django 21 s, sympy 35 s).
- **The map's context cost counts.** Sixteen tool descriptions are tokens the
  treatment agent pays every turn; they are inside its totals, not excused.
- **Free summaries only** in the main arms (docstrings and generated outlines):
  that is what a user gets with no API key. Written summaries are an ablation.
- **A worse result is a result.** "Repo-Insight made it slower" gets reported.

## Statistics

- Paired by task; at least 3 repeats per task and arm, since agent runs vary.
- Differences reported with bootstrap 95% confidence intervals, paired.
- With 50 tasks and 3 repeats, resolve rate can only detect differences of
  roughly 8 to 10 points. So tokens, turns and localisation, which vary less,
  are the primary measures, and resolve rate is secondary.
- Measures, task list and stopping rule are fixed before Stage 1 runs.

## What could mislead us

| Risk | Guard |
|---|---|
| The agent never uses the tools | Stage 0 gate; tool-use rate logged in every run |
| Models know these repositories by heart | Stage 4 fresh repositories; budget rungs before model rungs |
| The issue text names the file | Report localisation separately for issues that do and don't |
| One prompt wording favours an arm | Same prompt; a second wording as a robustness check |
| A harness bug, not the tool, drives a difference | Stage 0; spot-read transcripts on both sides of any large gap |
| Python only | Stated as a limit; SWE-bench has no JS/TS |

## Cost and prerequisites

| Stage | Runs | Needs Docker | Rough cost |
|---|---:|---|---|
| 0 shakedown | 20 | no | a few dollars |
| 1 localisation, 150 tasks × 2 arms × 3 repeats | 900 | no | low hundreds of dollars, mostly short runs |
| 2 end to end, 50 × 2 × 3 | 300 | yes | several hundred dollars |
| 3 ladder, 6 rungs × 50 × 2 × 3 | 1,800 | yes | the expensive one; cut rungs or tasks after Stage 2 |

Not yet in place on the build machine:
- **Docker** is not installed; Stage 2 onward needs it, or a cloud runner.
- **API credentials.** Claude Code's own login can drive headless runs, within
  its rate limits; a metered API key makes cost accounting exact.

Already in place:
- The six SWE-bench source repositories index cleanly, with measured times and
  memory (`benchmarks/results/`), and the hardening suite has been run on them.
- `benchmarks/corpus.py` pins and clones them.
- The `ibm-bob` branch has an earlier SWE-bench harness driving Claude Code
  headlessly (`run_swebench_ccli.py`, with a `--no-graph` switch for the
  control arm). It targets the old FalkorDB server, so it needs porting, but the
  cloning, prompting, patch capture and log parsing are reusable.

## The harness (Stages 0 and 1)

`benchmarks/agent/`, tested by `tests/test_agent_benchmark.py`. Three commands:

```
python -m benchmarks.agent prepare --run-dir RUN --tasks 10          # fixes tasks, arms and caps in a manifest
python -m benchmarks.agent run     --run-dir RUN --max-total-usd 5   # resumable; does only what is not done
python -m benchmarks.agent report  --run-dir RUN                     # report.md and summary.json
```

**What a run is.** Claude Code, headless, in a fresh checkout of the project at the
commit before the fix. The prompt is the issue plus "name the files and functions
that must change; edit nothing; answer as JSON". Both arms get the same prompt,
model, caps and built-in tools; the only difference is the MCP configuration
(one server, or none).

| Concern | How it is handled |
|---|---|
| Turn caps for the ladder | `--max-turns`. The flag is hidden from `--help` but present in Claude Code 2.1.278, and a capped run ends with `error_max_turns`, which is recorded as an outcome, not a failure. The prompt states the cap, in both arms. |
| Spending | Every run has a hard cap (`--max-budget-usd`, default $2). `run` refuses a real agent without `--max-total-usd`, and starts a run only if its worst case still fits under that ceiling, counting what earlier invocations spent. |
| The agent looking up the fix | Built-in tools are `Read`, `Grep`, `Glob` only: no shell (so no `git log`), no edits, no web. `--restricted` also keeps file tools inside the checkout. |
| The operator's setup leaking in | `--restricted` ignores user and project settings; `--strict-mcp-config` drops every MCP server but ours; the map's server is given an empty user-config location. |
| The answer key | Files and functions from the gold patch (`ast` on the base commit). Files the fix created and test files are left out. Issues that name a gold file outright are flagged and reported separately. |
| Task choice | Seeded, dealt round-robin across projects: Django is 46% of Verified and would otherwise decide the result. The list is frozen in the manifest before any run. |
| Disk | Checkouts are made when a task starts and removed when it ends; one blob-less clone per project is shared. |
| Failures outside the agent | Rate limits, crashes and missing results are `infra_error`: retried with `--retry-errors`, never scored. Turn cap, budget cap, timeout and agent errors are real outcomes and are scored. |
| Order effects | Arms and repeats of a task run in a seeded shuffled order. |

**What is logged per run:** status, turns, cost, tokens read and written, wall time,
tool calls by tool, map calls, whether the map's tools were offered, refused tool
calls, files opened, the tool call at which a gold file was first shown and first
opened, the answer, and the raw transcript.

**The report** opens with the Stage 0 gate (all runs finished; the map's tools
reached the agent; the agent used them in at least 80% of map runs; the control arm
saw no map; no refusals; answers parsable; cost recorded), then arm means, then
paired differences with bootstrap 95% intervals, split by whether the issue names
a gold file.

**The stand-in agent** (`--agent standin`) speaks Claude Code's interface with no
model behind it and costs nothing. It exists to prove the harness end to end,
including that the MCP configuration the harness writes starts a working server on
the checkout. It also gives a retrieval baseline: the map's `search_code` against
plain text search, on the same terms pulled from the issue. That is a statement
about search, not about agents.

**First result, stand-in only (21 September 2026).** 30 tasks over 12 projects, 60
runs, $0. All six shakedown checks passed, and every project indexed at its task's
commit (largest: Django, 19 s). On naming a gold file within five guesses, the
map's search scored 80% and plain text search 70%: a difference of +10 points with
a 95% interval of −5 to +25, so not distinguishable from zero at this size. Full
table in `benchmarks/results/2026-09-21-standin-30.md`.

The run paid for itself another way. The first pass scored 77% against 70%, and
reading the misses found three faults in Repo-Insight itself (hardening findings
21 to 23): the whole of `django/db/migrations` was missing from the map, packages
named like build output were skipped, and test code crowded source out of search.
All three are fixed. A paid run before this would have measured those faults.

What this does not say: anything about agents. The map's case rests on fewer
turns and tokens through summaries, structure and call paths, which only real
runs can show.

**First real run (21 September 2026): one task, one arm, $0.25.** It was run to see
whether the chain works at all, and it does: `psf__requests-6028`, the map built at
the base commit and summarized by a model on the build machine
(`qwen2.5-coder:3b` through Ollama, on the CPU: 145 symbols, 141 relationships and
the roll-ups in 24 minutes), then Claude Code with `claude-opus-5`. The MCP server
connected, no tool call was refused (so `--restricted` does honour
`--allowedTools mcp__repo-insight`), and the agent named the right file and the
right function in 5 turns, 40 seconds and 44k tokens, using `get_source`,
`search_code`, `who_calls` and one `Read`. Report in
`benchmarks/results/2026-09-21-claude-smoke-1.md`.

It is not evidence that the map helped. The agent's first call was `get_source`
on the very function the fix touches, before any search: it knew this bug. That
is the memorisation risk in the table above, seen on the first try, and it is why
the control arm, tasks the model cannot know, and the budget rungs matter more
than any single result.

The harness also gained `prepare --instance ID`, `prepare --summaries local` (the
written-summaries ablation) and `run --arm NAME`, and runs no longer inherit the
`CLAUDE*` environment of a session they are started from.

## Stage 0 shakedown (11 October 2026)

10 SWE-bench Verified tasks, 10 projects, rung 0, one repeat, free summaries
only: 20 runs of Claude Code with `claude-opus-5`, $3.40 in total. Full report in
`benchmarks/results/2026-10-11-shakedown-1.md`.

| | with the map | without |
|---|---:|---:|
| gold file named | 100% | 90% |
| gold functions named | 68% | 62% |
| turns | 5.4 | 5.5 |
| tokens read per run | 62.7k | 47.9k |
| cost per run | $0.19 | $0.15 |

None of the differences is clear at 10 tasks. Two gates failed, and what they say
matters more than the numbers:

- **The agent used the map in 6 of 10 runs**, against a gate of 8. On these tasks
  Grep found the answer in two to five turns, and the plain arm already scored
  90%: the tasks are too easy for Opus 5, or it knows them. A map cannot help
  where there is nothing left to find.
- **The map costs about 3,700 tokens a turn** before it is used: the first-turn
  context is 10.1k to 14.1k tokens against 6.4k to 10.4k without it. That is why
  the map arm read more tokens and cost more at the same turn count.
- The one refused tool call was the agent guessing a wrong absolute path outside
  its checkout; `--restricted` blocked it and the agent corrected itself. That is
  the sandbox working, not a harness fault.

What it means for Stage 1: run it on harder tasks (SWE-bench Verified's "1-4
hours" and "15 min - 1 hour" bands, or post-cutoff tasks), shrink the tool
descriptions, and use the budget rungs, where an agent with fewer turns has less
room to find things by grep.

## Open-weights models against Claude's published score (from 1 November 2026)

The goal changed: an open-weights model with the map should match or beat
Claude. Claude's published SWE-bench Verified score is the bar; we do not rerun
Claude. Aggregators report 96% for Claude Opus 5 (no official figure for Opus 5.5
was found), against roughly 49–60% for Qwen3-Coder-30B depending on the agent
setup. A map is unlikely to close that gap, so the run measures how much of it
the map closes: the open model runs with the map and without, on the same tasks,
and Claude's figure is the reference line.

- **Benchmark:** SWE-bench Verified, end to end, scored as resolve rate by
  SWE-bench's own evaluator in Docker, which is what published scores report.
  Tasks are drawn from all 500 so the figure is comparable; they run in a seeded
  random order, so stopping at the time limit still leaves a fair sample.
- **Not like for like with published scores:** published agents run code and
  tests; ours can read and edit but not run anything (`--restricted`, no Bash).
  That costs points, and it costs both of our arms the same.
- **Models:** Qwen3-Coder-Next (80B, 3B active; 70.6% on Verified in Qwen's own
  SWE-Agent setup; about 45 GB at 4 bits) first, served as the FP8 release, then
  Qwen3-Coder-30B-A3B-Instruct (fits one 24 GB card at 4 bits). The script falls
  back down that list if vLLM cannot serve a model on ROCm.
- **Where it runs:** AMD MI300X droplets (AMD Developer Cloud, $2 an hour) on a
  $100 AMD credit, about 50 hours. vLLM serves the model. Claude Code reaches it
  through `ANTHROPIC_BASE_URL`, either directly or through a LiteLLM proxy if vLLM
  does not accept the Anthropic format. `benchmarks/agent/mi300x.sh` does the
  setup, checks the evaluator on two gold patches, runs the agents while scoring
  finished patches alongside, and copies everything back.
- **Harness:** `prepare --stage end-to-end --model NAME`, `run --base-url URL
  --stop-after-minutes N`, then `evaluate`. With a base URL, the Anthropic sign-in
  is removed from the agent's environment, and Claude Code's background model is
  the same open model, so no request reaches Anthropic. There is no spending
  ceiling and cost is recorded as zero, because the cost is the hour. Each run's
  edits are kept as a diff, and the checkout is reset before the next run.
- **Tool descriptions** were cut from about 2,550 tokens to about 1,650 (tools and
  server instructions, estimated from characters), before Claude Code's own
  wrapping is added.

## Decisions needed before Stage 0

1. The fixed opponent: Claude Code with `claude-opus-5`, or something else?
2. A spending ceiling for Stages 0 and 1 together.
3. Docker on this machine, or a cloud runner, for Stage 2 onward.
4. Budget rungs first, as proposed, or model rungs first?

## Agent A/B tests with an open model (3–4 November 2026)

Claude Code with gpt-oss-120b (Azure, pay per token) through LiteLLM and the Repo-Insight
adapter, SWE-bench Verified localisation stage, criteria written before each run
(`criteria.md` in each run folder). Azure spend for both: about $6.60 (estimated from
token counts; the deployment has been deleted).

| Test | Arms | Gold file named | Tokens read | Verdict |
|---|---|---|---|---|
| 1 (`azure-gptoss-final`, 40 tasks) | no map / all 19 tools | 78.8% / 80.0% (+1.2, CI −11 to +14) | 63k / 79k (+25%) | fail |
| 2 (`azure-delivery-final`, 40 new tasks) | no map / 5 lean tools / + briefing hook / + Read-Grep annotation hook | 76.1% / 72.1% / 71.5% / 70.2% (primary −6.6, CI −17 to +3) | 63k / 87k / 97k / 113k | fail |

What the transcripts show:

- Test 1: the extra tokens were the tool list itself (~2,011 tokens re-sent each turn ×
  7.8 turns ≈ 15.8k; measured +15.5k). Agents opened with `search_code` 25 times and
  `locate` 9 times.
- Test 2: delivering the map without a tool choice worked on behaviour — the full-
  delivery arm made 297 map calls and 43 Grep/Read calls, against 263 Grep/Read calls
  without the map — but not on accuracy. Map answers are bulkier than grep lines, so
  runs read more. All 8 runs that hit Claude Code's per-run budget (it prices gpt-oss at
  Claude rates) were map runs; on the 35 tasks where both arms finished normally, both
  named a gold file 30 times.
- gpt-oss-120b on Azure drops about half its tool calls after the first turn (the call
  ends up inside its reasoning text, with an empty answer); the adapter retried those
  replies, identically for every arm (602 and 1,636 retries).
- The control already finds the file about 77–80% of the time: on SWE-bench
  localisation, grep is usually enough, so there is little room to improve.

Conclusion: no agent-level gain on this benchmark with this model. The tool-level result
stands (`locate` against search: 49 vs 38 of 80 SWE-bench tasks; 21 vs 13 of 40 Sentry fix
commits).

## Open-source agent: mini-swe-agent on Sentry (4 November 2026)

mini-swe-agent 2.4.6 (text-based, bash only), gpt-oss-120b on Azure called directly (no
proxy, no adapter), on the laptop; `benchmarks/agent/mini.py`. Repo-Insight reached through
its shell commands. 40 Sentry fix commits (map at each parent, commit message as the issue),
localisation, 40 steps, no dollar cap. Criteria in `mini-sentry40/criteria.md`. Spent $1.12.

| Arm | Right file | Right function (22 Python fixes) | Steps | Input tokens |
|---|---|---|---|---|
| plain (shell only) | 77.5% | 63.6% | 12.1 | 37k |
| map (shell + Repo-Insight commands) | 70.0% (−7.5, CI −22 to +8) | 72.7% | 16.6 | 66k (+77%, clear) |
| brief (map + `locate` briefing), primary | 72.5% (−5.0, CI −25 to +15) | 72.7% | 11.0 | 38k (±0) |

Verdict: fail (no file gain; tokens equal for the primary arm, not 20% fewer).

Exploratory, split after the fact: the map helps when it is right and misleads when it is
wrong, and the agent follows it either way.

| Tasks | plain | map | brief |
|---|---|---|---|
| 21 where `locate`'s top three held a fixed file | 17 | 19 | 20 |
| 19 where it did not | 14 | 9 | 9 |

So the lever is `locate`'s accuracy (here embeddings were off: lexical search only) and how
the agent is told to treat it (a hint to verify, not an answer). Also seen: Sentry's
`testutils` is not recognised as test code, so test helpers can lead a briefing.

## Map and search fixes, measured with `benchmarks/locate_eval.py` (4 November 2026)

Same 40 Sentry fix commits as the mini-swe-agent test, each mapped at its base commit; no model.

| | committed | + graph fixes | + search words | + title, no template comments |
|---|---|---|---|---|
| fixed file ranked 1st | 14 | 13 | 22 | **25** |
| fixed file in top 3 | 21 | 21 | 25 | **28** |
| fixed file in top 10 | 23 | 23 | 29 | **30** |
| fixed function in top 3 (of 39) | 15 | 15 | 18 | **20** |
| changed functions unreached (of 121) | 30 | 19 | 19 | 19 |

Caveat: the fixes were found by studying these tasks' misses, so this set is not held out. Confirm on fresh commits before quoting.

### Held-out check: Home Assistant core (4 November 2026) — PASS

40 fix commits picked by a fixed rule (criteria in `~/.cache/repo-insight/bench/runs/ha-locate/criteria.md`, written before running); problem = PR title + body. None seen while making the fixes.

| | committed | all fixes |
|---|---|---|
| fixed file ranked 1st | 17 | 19 |
| fixed file in top 3 (primary) | 20 | **28** |
| fixed file in top 10 | 26 | 31 |
| fixed function in top 3 | 14 | 22 |
| fixed function in top 10 | 19 | 29 |
| changed functions unreached (of 227) | 21 | 16 |

Paired: 9 tasks gained a top-3 file, 1 lost (sign test p ≈ 0.02). Criteria: +8 ≥ +4 and no metric worse → PASS.

## Agent test 4: mini-swe-agent + gpt-oss on Home Assistant (4 November 2026)

40 held-out HA fix commits, code at 48c844c, criteria in `bench/runs/mini-ha40/criteria.md`.

| | plain | map | brief |
|---|---|---|---|
| names a fixed file | 85% | 90% | 90% |
| first file right | 80% | 82.5% | 87.5% |
| names a fixed function | 42.5% | 65% | 67.5% |
| input tokens / run | 25.3k | 35.0k | 27.1k |

Primary (brief − plain, files): +5 pts, CI −7.5 to +20; tokens +7% → **FAIL** (file accuracy is near ceiling).
Secondary: functions brief − plain +25 pts (CI +5 to +45), map − plain +22.5 (CI +5 to +40): clear. Cost $0.68.
