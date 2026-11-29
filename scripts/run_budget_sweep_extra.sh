#!/usr/bin/env bash
# Extra offloading budget-sweep points (300 MB, 1200 MB) to pin down the throughput cliff.
set -u

cd /home/lait/devenv/projects/mixup
LOGDIR=/tmp/opencode
PY=/nix/store/rm0rvb03awsc448vj2sifkynqjpz158x-python3-3.13.18/bin/python3
if [ ! -x "$PY" ]; then PY=$(ls /nix/store/*python3*/bin/python3 2>/dev/null | head -1); fi
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

for B in 300000000 1200000000; do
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
log "=== EXTRA BUDGET SWEEP DONE ==="
