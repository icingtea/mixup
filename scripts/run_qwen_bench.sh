#!/usr/bin/env bash
# Qwen1.5-MoE-A2.7B-Chat fault-tolerance benchmark: failover suite only (75 runs).
# Detached; results land in bench/results_qwen_failover/ + SUMMARY.md.
set -u

cd /home/lait/devenv/projects/mixup
LOGDIR=/tmp/opencode
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "=== Qwen failover benchmark: cleaning bench/results ==="
rm -rf bench/results
mkdir -p bench/results

log "=== launching mixup-lab bench --failover-only ==="
nix develop --command mixup-lab bench bench_config_qwen.json \
    --failover-only --failover-runs 15 2>&1 | tee "$LOGDIR/bench_qwen_failover.log"
rc=${PIPESTATUS[0]}
log "failover benchmark finished (exit $rc)"

log "=== documenting ==="
if [ -d bench/results ]; then
    rm -rf bench/results_qwen_failover
    mv bench/results bench/results_qwen_failover
    nix develop --command python3 scripts/summarize_bench.py bench/results_qwen_failover \
        --model "Qwen1.5-MoE-A2.7B-Chat (failover-focused)" > bench/results_qwen_failover/SUMMARY.md 2>/dev/null
    log "results -> bench/results_qwen_failover/ (+ SUMMARY.md)"
fi

log "=== QWEN FAILOVER BENCHMARK DONE ==="
