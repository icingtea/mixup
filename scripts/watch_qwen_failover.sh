#!/usr/bin/env bash
# Watchdog for the Qwen failover benchmark: log progress, and restart the benchmark
# if it dies before completing all 75 runs. Fully detached, survives session end.
set -u

cd /home/lait/devenv/projects/mixup
LOGF=/tmp/opencode/qwen_failover_watchdog.log
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOGF"; }

TOTAL_RUNS=75
MAX_RESTARTS=3
restarts=0

log "=== watchdog started (expecting $TOTAL_RUNS runs, max $MAX_RESTARTS restarts) ==="

while true; do
    alive=no
    pgrep -f "mixup-lab bench.*failover-only" >/dev/null 2>&1 && alive=yes

    completed=0
    if [ -f bench/results/state.json ]; then
        completed=$(nix develop --command python3 -c \
            "import json,sys; print(json.load(open('bench/results/state.json')).get('completed_runs',0))" 2>/dev/null || echo 0)
    fi

    if [ "$alive" = "no" ]; then
        if [ "$completed" -ge "$TOTAL_RUNS" ]; then
            log "benchmark finished ($completed/$TOTAL_RUNS). run script will move results. watchdog done."
            exit 0
        fi
        if [ "$restarts" -ge "$MAX_RESTARTS" ]; then
            log "!!! BENCH DIED ($completed/$TOTAL_RUNS) and restarts exhausted ($restarts). MANUAL INTERVENTION NEEDED."
            exit 1
        fi
        restarts=$((restarts + 1))
        ts=$(date '+%Y%m%d_%H%M%S')
        if [ -d bench/results ]; then
            mv bench/results "bench/results_qwen_failover_crash_${ts}"
            log "!!! BENCH DIED PARTWAY ($completed/$TOTAL_RUNS). partial results -> bench/results_qwen_failover_crash_${ts}"
        fi
        mkdir -p bench/results
        setsid nohup bash scripts/run_qwen_bench.sh \
            > "/tmp/opencode/qwen_failover_pipeline_restart_${restarts}.log" 2>&1 < /dev/null &
        log "restarted benchmark (restart #$restarts, pid $!)"
    fi

    log "alive=$alive completed=$completed restarts=$restarts"
    sleep 180
done
