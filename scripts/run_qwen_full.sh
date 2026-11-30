#!/usr/bin/env bash
# Qwen1.5-MoE-A2.7B-Chat FULL benchmark: generation + failure. Detached.
# Results land in bench/results_qwen_full/ + SUMMARY.md. Never touches other results_* dirs.
set -u

cd /home/lait/devenv/projects/mixup
LOGDIR=/tmp/opencode
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "=== Qwen FULL benchmark: stopping stale cluster ==="
nix develop --command mixup-lab down bench_config_qwen.json >/dev/null 2>&1 || true

log "=== cleaning bench/results + ledger (other results_* untouched) ==="
rm -rf bench/results
mkdir -p bench/results
rm -f var/ledger/metrics_*.jsonl

log "=== launching mixup-lab bench (generation + failure) ==="
nix develop --command mixup-lab bench bench_config_qwen.json 2>&1 | tee "$LOGDIR/bench_qwen_full.log"
rc=${PIPESTATUS[0]}
log "benchmark finished (exit $rc)"

log "=== documenting ==="
if [ -d bench/results ]; then
    rm -rf bench/results_qwen_full
    mv bench/results bench/results_qwen_full
    nix develop --command python3 scripts/summarize_bench.py bench/results_qwen_full \
        --model "Qwen1.5-MoE-A2.7B-Chat (full)" > bench/results_qwen_full/SUMMARY.md 2>/dev/null
    log "results -> bench/results_qwen_full/ (+ SUMMARY.md)"
fi
log "=== QWEN FULL BENCHMARK DONE ==="
