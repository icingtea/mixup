#!/usr/bin/env bash
# 3B failover-focused benchmark: after the 1B failover finishes, switch source + image
# back to the 3B model, then run the fixed failover suite (medium in-flight, kill→leader
# timing, balanced convergence). Fully detached.
set -u

cd /home/lait/devenv/projects/mixup
LOGDIR=/tmp/opencode
PREV_PID=1261376          # the 1B failover script
MARKER="$LOGDIR/3b_failover_done"
RUNS=${FAILOVER_RUNS:-15}

PY=/nix/store/rm0rvb03awsc448vj2sifkynqjpz158x-python3-3.13.18/bin/python3
if [ ! -x "$PY" ]; then PY=$(ls /nix/store/*python3*/bin/python3 2>/dev/null | head -1); fi
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "=== phase 1: waiting for 1B failover (pid $PREV_PID) ==="
while kill -0 "$PREV_PID" 2>/dev/null; do sleep 60; done
log "1B failover finished."

log "=== phase 2: switch source back to granite-3.1-3b-a800m ==="
sed -i 's/granite-3\.1-1b-a400m-instruct/granite-3.1-3b-a800m-instruct/g' \
    packages/mixup-core/src/mixup_core/constants.py
sed -i 's/75_500_000/150_994_944/g' \
    packages/mixup-core/src/mixup_core/placement.py \
    packages/mixup-core/src/mixup_core/planner.py
sed -i 's/Granite 1B-A400M/Granite 3B-A800M/g' packages/mixup-core/src/mixup_core/placement.py
sed -i 's/~3\.15 MB\/layer x 24/~4.7 MB\/layer x 32/g' packages/mixup-core/src/mixup_core/placement.py
log "reverted to 3B:"
grep -n "MODEL_NAME = " packages/mixup-core/src/mixup_core/constants.py
grep -n "DEFAULT_EXPERT_BYTES = " packages/mixup-core/src/mixup_core/placement.py

log "=== phase 3: rebuild multi-arch image for 3B ==="
docker buildx build --platform linux/amd64,linux/arm64 --push \
    -t ghcr.io/lalitm1004/mixup:latest . || { log "BUILD FAILED"; exit 1; }
docker pull ghcr.io/lalitm1004/mixup:latest || { log "PULL FAILED"; exit 1; }
log "image rebuilt + pulled."

log "=== phase 4: 3B failover-focused suite ($RUNS runs/scenario) ==="
rm -f var/ledger/metrics_*.jsonl
nix develop --command mixup-lab bench bench_config.json \
    --failover-only --failover-runs "$RUNS" 2>&1 | tee "$LOGDIR/bench_3b_failover.log"
log "3B failover finished (exit ${PIPESTATUS[0]})."

log "=== phase 5: document ==="
if [ -d bench/results ]; then
    rm -rf bench/results_3b_failover
    mv bench/results bench/results_3b_failover
    mkdir -p bench/results
    "$PY" scripts/summarize_bench.py bench/results_3b_failover \
        --model "granite-3.1-3b-a800m-instruct (failover-focused)" > bench/results_3b_failover/SUMMARY.md 2>/dev/null
    log "3B failover results saved to bench/results_3b_failover/"
fi

touch "$MARKER"
log "=== 3B FAILOVER DONE ==="
