#!/usr/bin/env bash
# Watchdog for the Qwen failover benchmark: log progress, and restart the benchmark
# if it dies before completing all 75 runs. Fully detached, survives session end.
#
# The restart trigger is the *run script* (run_qwen_bench.sh), not the bare bench
# process: the run script always runs to completion (it moves results + summarizes even
# on a non-zero bench exit), so its exit is the authoritative "done" signal. (A previous
# version watched the bench process and restarted after a completed run had already
# moved bench/results/, clobbering the finished results.)
set -u

cd /home/lait/devenv/projects/mixup
LOGF=/tmp/opencode/qwen_failover_watchdog.log
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOGF"; }

TOTAL_RUNS=75
MAX_RESTARTS=3
restarts=0

log "=== watchdog started (expecting $TOTAL_RUNS runs) ==="

while true; do
    # Progress from the *live* bench/results state (may be absent between runs).
    completed=0
    if [ -f bench/results/state.json ]; then
        completed=$(nix develop --command python3 -c \
            "import json,sys; print(json.load(open('bench/results/state.json')).get('completed_runs',0))" 2>/dev/null || echo 0)
    fi

    if pgrep -f "run_qwen_bench.sh" >/dev/null 2>&1; then
        log "run-script alive completed=$completed restarts=$restarts"
    else
        # Run script finished (success or failure); results, if any, were moved to
        # bench/results_qwen_failover/ by the script itself. Verify before exiting.
        final=0
        [ -f bench/results_qwen_failover/state.json ] && final=$(nix develop --command python3 -c \
            "import json,sys; print(json.load(open('bench/results_qwen_failover/state.json')).get('completed_runs',0))" 2>/dev/null || echo 0)
        if [ "$final" -ge "$TOTAL_RUNS" ]; then
            log "run-script finished: $final/$TOTAL_RUNS complete. watchdog done."
            exit 0
        fi
        if [ "$restarts" -ge "$MAX_RESTARTS" ]; then
            log "!!! run-script ended with only $final/$TOTAL_RUNS and restarts exhausted. MANUAL."
            exit 1
        fi
        restarts=$((restarts + 1))
        log "!!! run-script ended early ($final/$TOTAL_RUNS); restarting (#$restarts)"
        setsid nohup bash scripts/run_qwen_bench.sh \
            > "/tmp/opencode/qwen_failover_pipeline_restart_${restarts}.log" 2>&1 < /dev/null &
    fi

    sleep 180
done
