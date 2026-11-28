#!/usr/bin/env bash
# Offloading budget sweep on the 3B model: run generation-medium at several GPU expert
# budgets to measure the placement/offloading tradeoff (throughput + residency + expert
# latency vs budget). Runs after the 3B failover suite (marker file). Fully detached.
set -u

cd /home/lait/devenv/projects/mixup
LOGDIR=/tmp/opencode
MARKER="$LOGDIR/3b_failover_done"
PY=/nix/store/rm0rvb03awsc448vj2sifkynqjpz158x-python3-3.13.18/bin/python3
if [ ! -x "$PY" ]; then PY=$(ls /nix/store/*python3*/bin/python3 2>/dev/null | head -1); fi
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "=== phase 1: waiting for 3B failover (marker $MARKER) ==="
while [ ! -f "$MARKER" ]; do sleep 60; done
log "3B failover complete; starting budget sweep."

# GPU expert budgets to sweep (bytes). CPU budget stays 3 GB (in bench_config.json).
BUDGETS="600000000 900000000 1500000000"

for B in $BUDGETS; do
    cfg="bench_config_budget_${B}.json"
    log "=== budget $B -> $cfg ==="
    sed "s/\"expert_budget_bytes\": 900000000/\"expert_budget_bytes\": $B/g" \
        bench_config.json > "$cfg"
    rm -f var/ledger/metrics_*.jsonl
    nix develop --command mixup-lab bench "$cfg" --scenario generation-medium \
        2>&1 | tee "$LOGDIR/bench_budget_${B}.log"
    log "budget $B done (exit ${PIPESTATUS[0]})."
    if [ -d bench/results ]; then
        out="bench/results_budget_${B}"
        rm -rf "$out"
        mv bench/results "$out"
        mkdir -p bench/results
        "$PY" scripts/summarize_bench.py "$out" \
            --model "granite-3.1-3b-a800m-instruct (budget ${B})" > "$out/SUMMARY.md" 2>/dev/null
        log "budget $B results saved to $out/"
    fi
done

# Aggregate the sweep into one table.
{
    echo "# Offloading budget sweep (granite-3.1-3b-a800m)"
    echo ""
    echo "GPU expert budget vs generation-medium throughput / residency. CPU budget 3 GB fixed."
    echo ""
    echo "| gpu budget | tok/s mean | tok/s p50 | results dir |"
    echo "|---|---|---|---|"
    for B in $BUDGETS; do
        d="bench/results_budget_${B}"
        tps=$("$PY" -c "
import json, statistics
recs=[json.loads(l) for l in open('$d/runs.jsonl')]
g=[r['tokens_per_second'] for r in recs if r['scenario']=='generation-medium']
print(f'{statistics.mean(g):.2f}', f'{statistics.median(g):.2f}') if g else print('-','-')
" 2>/dev/null)
        set -- $tps
        echo "| ${B} | $1 | $2 | $d |"
    done
} > bench/BUDGET_SWEEP.md
log "=== BUDGET SWEEP DONE ==="
log "summary: bench/BUDGET_SWEEP.md"
