#!/usr/bin/env bash
# Failover-focused benchmark: after the 1B baseline finishes, run the fault-injection
# suite ONLY (skip generation), with many more runs and a medium-sized in-flight request,
# measuring failover time precisely from the kill moment. Runs fully detached.
set -u

cd /home/lait/devenv/projects/mixup
LOGDIR=/tmp/opencode
PIPELINE_PID=250184   # the 1B baseline pipeline (phase 5 running now)
RUNS=${FAILOVER_RUNS:-15}

PY=/nix/store/rm0rvb03awsc448vj2sifkynqjpz158x-python3-3.13.18/bin/python3
if [ ! -x "$PY" ]; then
    PY=$(ls /nix/store/*python3*/bin/python3 2>/dev/null | head -1)
fi
if [ -z "${PY:-}" ] || [ ! -x "$PY" ]; then
    echo "no python3 interpreter found" >&2
    exit 1
fi

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# ---------------------------------------------------------------------------
# 1. Wait for the 1B baseline pipeline to finish.
# ---------------------------------------------------------------------------
log "=== phase 1: waiting for 1B baseline pipeline (pid $PIPELINE_PID) ==="
while kill -0 "$PIPELINE_PID" 2>/dev/null; do
    sleep 60
done
log "baseline pipeline finished."

# ---------------------------------------------------------------------------
# 2. Run the failover-focused suite on 1B.
# ---------------------------------------------------------------------------
log "=== phase 2: failover-focused test on 1B ($RUNS runs/scenario, medium in-flight) ==="
rm -f var/ledger/metrics_*.jsonl
nix develop --command mixup-lab bench bench_config_1b.json \
    --failover-only --failover-runs "$RUNS" 2>&1 | tee "$LOGDIR/bench_1b_failover.log"
log "failover test finished (exit ${PIPESTATUS[0]})."

# ---------------------------------------------------------------------------
# 3. Document the failover results.
# ---------------------------------------------------------------------------
log "=== phase 3: documenting failover results ==="
if [ -d bench/results ]; then
    rm -rf bench/results_1b_failover
    mv bench/results bench/results_1b_failover
    mkdir -p bench/results
    "$PY" scripts/summarize_bench.py bench/results_1b_failover \
        --model "granite-3.1-1b-a400m-instruct (failover-focused)" > bench/results_1b_failover/SUMMARY.md 2>/dev/null
    log "failover results + SUMMARY.md saved to bench/results_1b_failover/"
else
    log "WARNING: no bench/results dir found for failover test"
fi

log "=== FAILOVER TEST DONE ==="
log "results: bench/results_1b_failover/"
