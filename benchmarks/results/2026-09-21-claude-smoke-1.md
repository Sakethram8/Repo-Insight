# Agent benchmark: claude-smoke-1

Agent: claude-code · 1 tasks × 1 arms × 1 repeats · 1 runs · $0.25 spent · outcomes: 1 ok

## Is the harness measuring anything?

| check | | detail |
|---|---|---|
| every planned run finished | pass | 1 of 1 scored, 0 failed outside the agent; not started yet: r0-plain |
| the map's tools reached the agent | pass | 1 of 1 map runs |
| the agent used the map | pass | 1 of 1 map runs called it |
| the control arm had no map | pass | 0 control runs saw it |
| no tool call was refused | pass | 0 refusals |
| answers were parsable | pass | 1 of 1 runs gave one |
| cost and tokens were recorded | pass | 1 of 1 runs |

## Arms

| arm | gold files named | every gold file named | first file named is right | named files that are right | gold functions named | gave an answer | turns | tool calls | tokens read | tokens written | cost (USD) | wall time (s) | tool calls until a gold file was shown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r0-map | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 5.0 | 4.0 | 40,826 | 3,096 | 0.254 | 40.3 | 1.0 |

Map tools called: get_source ×1, search_code ×1, who_calls ×1

Differences are paired by task; an interval that excludes zero is marked. Runs that failed outside the agent are retried, not scored.
