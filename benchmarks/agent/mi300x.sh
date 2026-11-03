#!/usr/bin/env bash
# SWE-bench Verified, end to end, on a rented AMD MI300X droplet (AMD Developer
# Cloud, vLLM Quick Start image): an open-weights model served by vLLM drives
# Claude Code, with and without the map, and SWE-bench's own evaluator scores
# each patch in Docker. Paid by the hour, so it runs without anyone watching and
# stops starting agent runs after AGENT_MINUTES, leaving time to finish scoring.
#
#   From this machine:   benchmarks/agent/mi300x.sh upload root@<droplet-ip>
#   On the droplet:      bash ~/ri/benchmarks/agent/mi300x.sh serve     # model up, format checked
#                        bash ~/ri/benchmarks/agent/mi300x.sh gold      # the evaluator works (2 tasks)
#                        bash ~/ri/benchmarks/agent/mi300x.sh bench     # runs + scoring, in tmux
#   From this machine:   benchmarks/agent/mi300x.sh fetch root@<droplet-ip>
#
# Then DESTROY the droplet in the console. A powered-off droplet still bills.
set -euo pipefail

# Tried in order until vLLM serves one. Qwen3-Coder-Next (80B, 3B active) needs about
# 45 GB at 4 bits; Qwen3-Coder-30B fits one 24 GB card. MODELS="a b" overrides.
MODELS="${MODELS:-Qwen/Qwen3-Coder-Next-FP8 Qwen/Qwen3-Coder-Next Qwen/Qwen3-Coder-30B-A3B-Instruct}"
LOAD_MINUTES="${LOAD_MINUTES:-40}"      # give up on a model that is not serving by then
VLLM_PORT=8000
PROXY_PORT=4000
ADAPTER_PORT=4100   # keeps Claude Code's mid-conversation system messages (see adapter.py)
short_name() { basename "$1" | tr '[:upper:]' '[:lower:]'; }   # the name Claude Code asks for
NAME="${NAME:-$(cat "$HOME/ri-logs/model-name" 2>/dev/null || true)}"
RUN_DIR="${RUN_DIR:-$HOME/bench-runs/verified-e2e-${NAME:-none}}"
TASKS="${TASKS:-500}"                 # all of Verified; the time limit decides how many get done
JOBS="${JOBS:-16}"
REPEATS="${REPEATS:-1}"
AGENT_MINUTES="${AGENT_MINUTES:-720}"   # stop starting runs after 12 hours; scoring runs alongside
EVAL_WORKERS="${EVAL_WORKERS:-8}"
LOG="$HOME/ri-logs"

case "${1:-}" in

upload)   # local -> droplet: the code as committed plus uncommitted changes, and the task list
    target="${2:?usage: mi300x.sh upload user@host}"
    here="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
    bundle="$(mktemp -d)/ri.tar.gz"
    git -C "$here" ls-files -co --exclude-standard -z | tar -C "$here" --null -T - -czf "$bundle"
    ssh "$target" "mkdir -p ~/ri ~/.cache/repo-insight/bench/datasets"
    scp "$bundle" "$target:ri.tar.gz"
    ssh "$target" "tar -C ~/ri -xzf ~/ri.tar.gz"
    scp ~/.cache/repo-insight/bench/datasets/swebench_verified.jsonl \
        "$target:.cache/repo-insight/bench/datasets/"
    echo "uploaded; now: ssh $target 'bash ~/ri/benchmarks/agent/mi300x.sh serve'"
    ;;

fetch)    # droplet -> local: results and transcripts, before the droplet is destroyed
    target="${2:?usage: mi300x.sh fetch user@host}"
    mkdir -p ~/.cache/repo-insight/bench/runs
    rsync -az "$target:bench-runs/" ~/.cache/repo-insight/bench/runs/
    rsync -az "$target:ri-logs/" ~/.cache/repo-insight/bench/runs/mi300x-logs/
    echo "fetched; the droplet can be destroyed now"
    ;;

serve)    # on the droplet: tools, the model, and an Anthropic-format endpoint in front of it
    mkdir -p "$LOG"
    rocm-smi --showproductname | grep -qi mi300 || { echo "no MI300X visible" >&2; exit 1; }
    command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux git rsync)
    command -v claude >/dev/null || curl -fsSL https://claude.ai/install.sh | bash
    export PATH="$HOME/.local/bin:$PATH"
    [ -d ~/ri-venv ] || python3 -m venv ~/ri-venv
    ~/ri-venv/bin/pip install -q -e ~/ri swebench
    if ! curl -sf "localhost:$VLLM_PORT/v1/models" >/dev/null; then
        # The Quick Start image runs vLLM inside a container named `rocm`.
        runner=(); docker ps --format '{{.Names}}' 2>/dev/null | grep -qx rocm && runner=(docker exec rocm)
        NAME=""
        for model in $MODELS; do
            name="$(short_name "$model")"
            echo "starting $model (download and load take a while)..."
            tmux kill-session -t vllm 2>/dev/null || true
            tmux new-session -d -s vllm "${runner[*]} vllm serve $model --served-model-name $name \
                --host 0.0.0.0 --port $VLLM_PORT --max-model-len 131072 --max-num-seqs $((JOBS * 2)) \
                --enable-auto-tool-choice --tool-call-parser qwen3_coder --enable-prefix-caching \
                2>&1 | tee $LOG/vllm-$name.log"
            deadline=$((SECONDS + LOAD_MINUTES * 60))
            while [ $SECONDS -lt $deadline ] && tmux has-session -t vllm 2>/dev/null \
                  && ! curl -sf "localhost:$VLLM_PORT/v1/models" >/dev/null; do sleep 10; done
            if curl -sf "localhost:$VLLM_PORT/v1/models" >/dev/null; then NAME="$name"; break; fi
            echo "$model did not come up; see $LOG/vllm-$name.log" >&2
        done
        [ -n "$NAME" ] || { echo "no model would serve" >&2; exit 1; }
        echo "$NAME" > "$LOG/model-name"
    fi
    endpoint="http://localhost:$VLLM_PORT"
    if ! "$0" check "$endpoint"; then
        echo "vLLM does not speak the Anthropic format here; putting LiteLLM in front"
        ~/ri-venv/bin/pip install -q 'litellm[proxy]'
        cat > "$LOG/litellm.yaml" <<EOF
model_list:
  - model_name: $NAME
    litellm_params: {model: hosted_vllm/$NAME, api_base: "http://localhost:$VLLM_PORT/v1"}
EOF
        # LiteLLM will not start without a key; it also keeps the proxy closed to anyone else.
        [ -s "$LOG/api-key" ] || (umask 077; echo "sk-$(openssl rand -hex 24)" > "$LOG/api-key")
        tmux new-session -d -s proxy "LITELLM_MASTER_KEY=$(cat "$LOG/api-key") ~/ri-venv/bin/litellm \
            --config $LOG/litellm.yaml --host 127.0.0.1 --port $PROXY_PORT 2>&1 | tee $LOG/litellm.log"
        endpoint="http://localhost:$PROXY_PORT"
        until curl -sf "$endpoint/health/liveliness" >/dev/null; do sleep 3; done
        "$0" check "$endpoint" || { echo "no working endpoint; see $LOG" >&2; exit 1; }
    fi
    # Claude Code sends the map's instructions as a system message mid-conversation,
    # which some servers drop; the adapter moves them into the system prompt.
    tmux kill-session -t adapter 2>/dev/null || true
    tmux new-session -d -s adapter "cd ~/ri && ~/ri-venv/bin/python -m benchmarks.agent.adapter \
        --upstream $endpoint --port $ADAPTER_PORT 2>&1 | tee $LOG/adapter.log"
    endpoint="http://localhost:$ADAPTER_PORT"
    until curl -s -o /dev/null "$endpoint/"; do sleep 1; done
    "$0" check "$endpoint" || { echo "no tool call through the adapter; see $LOG" >&2; exit 1; }
    "$0" sees-system "$endpoint" || { echo "the model cannot see system messages; see $LOG" >&2; exit 1; }
    echo "$endpoint" > "$LOG/endpoint"
    echo "ready at $endpoint; now: bash ~/ri/benchmarks/agent/mi300x.sh gold"
    ;;

check)    # does $2 answer an Anthropic-format request with a real tool call?
    reply="$(curl -s -m 600 "$2/v1/messages" -H 'content-type: application/json' \
        -H "x-api-key: ${API_KEY:-$(cat "$LOG/api-key" 2>/dev/null || echo local)}" -H 'anthropic-version: 2023-06-01' -d '{"model":"'"$NAME"'",
        "max_tokens":1500,"tools":[{"name":"get_source","description":"Source of one function by name.",
        "input_schema":{"type":"object","properties":{"fqn":{"type":"string"}},"required":["fqn"]}}],
        "messages":[{"role":"user","content":"Show the source of pkg.mod.fn using the tool."}]}')" || true
    echo "$reply" | grep -q '"tool_use"'
    ;;

sees-system)   # does the model behind $2 read a system message sent mid-conversation?
    reply="$(curl -s -m 600 "$2/v1/messages" -H 'content-type: application/json' \
        -H "x-api-key: ${API_KEY:-$(cat "$LOG/api-key" 2>/dev/null || echo local)}" -H 'anthropic-version: 2023-06-01' -d '{"model":"'"$NAME"'",
        "max_tokens":200,"system":"You are a helpful assistant.","messages":[{"role":"user","content":"Hello."},
        {"role":"system","content":[{"type":"text","text":"The secret code word is PELICAN-42."}]},
        {"role":"user","content":"What is the secret code word? If you were not told one, say NONE."}]}')" || true
    echo "$reply" | grep -q 'PELICAN-42'
    ;;

gold)      # on the droplet: the evaluator resolves two tasks with their own fixes, or stop here
    cd ~/ri
    mkdir -p "$LOG/gold" && cd "$LOG/gold"
    ~/ri-venv/bin/python - <<'PY' > gold.jsonl
import json, pathlib
rows = [json.loads(l) for l in pathlib.Path.home().joinpath(
    ".cache/repo-insight/bench/datasets/swebench_verified.jsonl").read_text().splitlines()]
for row in [r for r in rows if r["instance_id"] in ("psf__requests-2317", "django__django-11099")]:
    print(json.dumps({"instance_id": row["instance_id"], "model_name_or_path": "gold",
                      "model_patch": row["patch"]}))
PY
    ~/ri-venv/bin/python -m swebench.harness.run_evaluation --dataset_name princeton-nlp/SWE-bench_Verified \
        --predictions_path gold.jsonl --max_workers 2 --run_id gold
    grep -q '"resolved_instances": 2' gold.gold.json && echo "evaluator works" \
        || { echo "the evaluator did not resolve the gold patches; see $LOG/gold" >&2; exit 1; }
    ;;

bench)     # on the droplet: the task list, the runs and the scoring, in tmux so a dropped ssh loses nothing
    export PATH="$HOME/.local/bin:$PATH"
    endpoint="$(cat "$LOG/endpoint")"
    [ -s "$LOG/api-key" ] && export ANTHROPIC_AUTH_TOKEN="$(cat "$LOG/api-key")"   # Claude Code sends it
    cd ~/ri
    py=~/ri-venv/bin/python
    if [ ! -f "$RUN_DIR/manifest.json" ]; then
        $py -m benchmarks.agent prepare --run-dir "$RUN_DIR" --stage end-to-end --tasks "$TASKS" \
            --model "$NAME" --repeats "$REPEATS"
    fi
    tmux new-session -d -s runs "$py -m benchmarks.agent run --run-dir $RUN_DIR --base-url $endpoint \
        --jobs $JOBS --timeout 1800 --stop-after-minutes $AGENT_MINUTES 2>&1 | tee -a $LOG/runs.log; \
        touch $LOG/runs.done"
    # Score finished patches every few minutes while the agents work, then once more at the end.
    tmux new-session -d -s scoring "cd ~/ri; (while [ ! -f $LOG/runs.done ]; do \
        $py -m benchmarks.agent evaluate --run-dir $RUN_DIR --max-workers $EVAL_WORKERS; sleep 300; done; \
        $py -m benchmarks.agent evaluate --run-dir $RUN_DIR --max-workers $EVAL_WORKERS) 2>&1 \
        | tee -a $LOG/scoring.log; touch $LOG/scoring.done"
    echo "running: tmux attach -t runs (or -t scoring); finished when $LOG/scoring.done exists"
    echo "report: $RUN_DIR/report.md"
    ;;

*)
    sed -n '2,13p' "$0"; exit 2 ;;
esac
