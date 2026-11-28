#!/usr/bin/env bash
# Autonomous pipeline: wait for the 3B benchmark, document it, switch to the 1B
# model, rebuild + redeploy, run the 1B benchmark, document it, then write a
# side-by-side comparison. Runs fully detached so it survives server restarts.
set -u

cd /home/lait/devenv/projects/mixup
LOGDIR=/tmp/opencode
SUMMARY_PY="$PWD/scripts/summarize_bench.py"
THREE_B_PID=6750   # the detached 3B benchmark process

# The bare shell has no python3 on PATH; use the pinned nix-store interpreter (or any
# python3 in the store as a fallback). Summary only needs the stdlib.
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
# 1. Wait for the 3B benchmark to finish.
# ---------------------------------------------------------------------------
log "=== phase 1: waiting for 3B benchmark (pid $THREE_B_PID) ==="
while kill -0 "$THREE_B_PID" 2>/dev/null; do
    sleep 60
done
log "3B benchmark process exited."

# Check how far it got (in case it crashed rather than completing).
state=$(cat bench/results/state.json 2>/dev/null | tr -d '\n ')
log "3B state.json: $state"

# ---------------------------------------------------------------------------
# 2. Document 3B results.
# ---------------------------------------------------------------------------
log "=== phase 2: documenting 3B ==="
if [ -d bench/results ]; then
    rm -rf bench/results_3b
    mv bench/results bench/results_3b
    mkdir -p bench/results
    "$PY" "$SUMMARY_PY" bench/results_3b --model "granite-3.1-3b-a800m-instruct" > bench/results_3b/SUMMARY.md 2>/dev/null
    log "3B results + SUMMARY.md saved to bench/results_3b/"
else
    log "WARNING: no bench/results dir found for 3B"
fi

# ---------------------------------------------------------------------------
# 3. Switch source to the 1B model.
# ---------------------------------------------------------------------------
log "=== phase 3: switching to granite-3.1-1b-a400m ==="
sed -i 's/granite-3\.1-3b-a800m-instruct/granite-3.1-1b-a400m-instruct/g' \
    packages/mixup-core/src/mixup_core/constants.py
sed -i 's/150_994_944/75_500_000/g' \
    packages/mixup-core/src/mixup_core/placement.py \
    packages/mixup-core/src/mixup_core/planner.py
sed -i 's/Granite 3B-A800M/Granite 1B-A400M/g' \
    packages/mixup-core/src/mixup_core/placement.py
sed -i 's/~4\.7 MB\/layer x 32/~3.15 MB\/layer x 24/g' \
    packages/mixup-core/src/mixup_core/placement.py
log "constants.py / placement.py / planner.py reverted to 1B values:"
grep -n "MODEL_NAME = \|HF_MODEL_ID = " packages/mixup-core/src/mixup_core/constants.py
grep -n "DEFAULT_EXPERT_BYTES = " packages/mixup-core/src/mixup_core/placement.py

# ---------------------------------------------------------------------------
# 4. Rebuild + pull the image (now with 1B constants baked in).
# ---------------------------------------------------------------------------
log "=== phase 4: rebuilding multi-arch image for 1B ==="
docker buildx build --platform linux/amd64,linux/arm64 --push \
    -t ghcr.io/lalitm1004/mixup:latest . || { log "BUILD FAILED — aborting"; exit 1; }
docker pull ghcr.io/lalitm1004/mixup:latest || { log "PULL FAILED — aborting"; exit 1; }
log "image rebuilt + pulled."

# ---------------------------------------------------------------------------
# 5. Run the 1B benchmark.
# ---------------------------------------------------------------------------
log "=== phase 5: running 1B benchmark ==="
rm -f var/ledger/metrics_*.jsonl
nix develop --command mixup-lab bench bench_config_1b.json 2>&1 | tee "$LOGDIR/bench_1b.log"
log "1B benchmark finished (exit ${PIPESTATUS[0]})."

# ---------------------------------------------------------------------------
# 6. Document 1B results.
# ---------------------------------------------------------------------------
log "=== phase 6: documenting 1B ==="
if [ -d bench/results ]; then
    rm -rf bench/results_1b
    mv bench/results bench/results_1b
    mkdir -p bench/results
    "$PY" "$SUMMARY_PY" bench/results_1b --model "granite-3.1-1b-a400m-instruct" > bench/results_1b/SUMMARY.md 2>/dev/null
    log "1B results + SUMMARY.md saved to bench/results_1b/"
else
    log "WARNING: no bench/results dir found for 1B"
fi

# ---------------------------------------------------------------------------
# 7. Write the comparison.
# ---------------------------------------------------------------------------
log "=== phase 7: writing comparison ==="
{
    echo "# mixup benchmark comparison"
    echo ""
    echo "Generated: $(date '+%Y-%m-%d %H:%M:%S')"
    echo ""
    echo "## granite-3.1-3b-a800m-instruct"
    echo ""
    cat bench/results_3b/SUMMARY.md 2>/dev/null || echo "_(missing)_"
    echo ""
    echo "---"
    echo ""
    echo "## granite-3.1-1b-a400m-instruct"
    echo ""
    cat bench/results_1b/SUMMARY.md 2>/dev/null || echo "_(missing)_"
} > bench/COMPARISON.md
log "comparison written to bench/COMPARISON.md"

log "=== ALL DONE ==="
log "3B results: bench/results_3b/  |  1B results: bench/results_1b/  |  comparison: bench/COMPARISON.md"
