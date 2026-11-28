# mixup benchmark log

Master tracking document for the distributed-MoE (mixup) benchmarks. Every run is
recorded here: what was measured, how it was measured, the config, and where the results
live, so nothing is lost or misattributed.

## Cluster under test

- **2 GPU nodes** — `gpu-0` (initial leader) + `gpu-1`: NVIDIA RTX 5060 Laptop, 8 GB VRAM
  (`vram_bytes` budget 4 GB). Experts compute in **bf16**.
- **3 CPU nodes** — `cpu-0/1/2`: 5 GB RAM limit, 4 cores. Experts compute in **fp32**
  (bf16 is slow on CPU), so a CPU expert is 2× the bytes of a GPU expert.
- Single Docker host (localhost), shared `cluster` network, CDI GPU access.
- 5 nodes → 40 experts (3B) = 8 each at startup; 32 experts (1B) = ~6-7 each.

## Models

| model | total | active | experts | top-k | layers | hidden | fp16 size | checkpoint |
|---|---|---|---|---|---|---|---|---|
| `granite-3.1-1b-a400m-instruct` | 1.3B | 400M | 32 | 8 | 24 | 1024 | 2.6 GB | single `model.safetensors` |
| `granite-3.1-3b-a800m-instruct` | 3.3B | 800M | 40 | 8 | 32 | 1536 | 6.6 GB | sharded (2 files + index) |

Expert bytes (placement constant): **75.5 MB** (1B) / **151.0 MB** (3B) — one expert
across all layers. `ShardedReader` in `model.py` transparently handles both single-file
and sharded checkpoints.

## What is measured (per run)

1. **Generation throughput** — tok/s (mean/p50/min/max), dense vs dispatch seconds split.
2. **Expert compute** — `server_seconds` per serving node: the node's compute time for one
   expert, **including any disk-reload time** (the "offloading tax").
3. **Network RTT** — `network_seconds` (= http − server) per expert round-trip.
4. **Expert residency** — `owned` vs `resident` per node, sampled every 5 s during a run
   (`residency.jsonl`), so we know *where experts lived and for how long*.
5. **Fault timings** — leader failover, expert death detection, rejoin (see below).
6. **In-flight request outcome** — whether the medium request under failover completed
   or errored, and how long it ran.

## Measurement methodology (read before trusting numbers)

- **Failover time = kill → new leader.** `t_kill` is recorded *before* `docker stop`, and
  the poll returns the time until the new leader reports itself leader *and* ready.
- **Expert death time = kill → routing reassigns** the dead node's experts.
- **Rejoin time = restart → routing assigns the node experts again.**
- **Every fault scenario runs under a medium (128-token) in-flight request**, and the kill
  lands ~20 s into it (mid-generation, not idle).
- **`_wait_converged()`** between fault runs waits for a *balanced* routing (every node
  owns ≥ 1 expert) + all nodes ready, so a later kill targets a node that actually holds
  experts (not an already-emptied one).

## Known issues and fixes

1. **~0 s expert-death artifacts** (3B baseline, 1B baseline): a fault run killed a node
   the replan had already emptied, so the "death" poll returned instantly. **Fixed** by
   `_wait_converged()` requiring a balanced distribution (commit `49c62f1`+).
2. **9 s leader-failover outlier** (both baselines): state artifact from an incomplete
   leadership transfer between runs. Fixed by the same convergence wait.
3. **Failover measured from poll-start, not kill** (baselines): understated the time.
   **Fixed** — timers now start at the kill moment.
4. **CPU nodes offload "for free"** in some runs: placement assumes bf16 (151 MB) but CPU
   computes fp32 (302 MB), so a CPU budget can hold half what the planner thinks. This is
   why CPU residency can dip below 100%.

## The offloading lever

`expert_budget_bytes` (per-node profile) sets how much expert weight a node may keep
resident. Under budget → expert stays on GPU/CPU; over budget → `TieredExpertStore`
evicts to disk and reloads on demand. Because the planner treats budget as a hard cap,
steady-state eviction is rare; the visible offloading happens during **failover surge**
(a node temporarily absorbs a dead peer's experts) and via the **fp32/2× mismatch** on
CPUs. The residency % + p95/max `server_seconds` quantify the cost.

## How to reproduce

```bash
nix develop --command mixup-lab bench <config>            # full suite
nix develop --command mixup-lab bench <config> --failover-only --failover-runs 15  # failover only
python3 scripts/summarize_bench.py <results_dir> --model <name>   # render SUMMARY.md
nix develop --command mixup-lab bench-status              # live progress
```

Configs: `bench_config.json` (3B), `bench_config_1b.json` (1B), budget variants below.

---

## Benchmark runs

### Run 1 — 3B baseline (generation + fault) — ✅ DONE
- Model: `granite-3.1-3b-a800m-instruct` · Config: `bench_config.json` (40 experts,
  GPU budget 900 MB, CPU 3 GB) · Harness: pre-fix (3 fault runs, 512-token failover).
- Results: `bench/results_3b/` + `SUMMARY.md`.
- Key numbers: throughput **0.83 / 1.06 / 1.25 tok/s** (small/medium/large); dispatch
  78% of time; **GPU residency 51–55%** vs CPU 86–87% (offloading working); GPU expert
  p50 4.6–7.7 ms / **p95 18–28 ms** vs CPU p50 2.3 ms / p95 5.3 ms (offloading tax);
  network RTT ~4 ms; dense load ~5.8 s; leader-failover ~1 s (one 9.25 s outlier);
  rejoin ~15.7 s. Expert death times were ~0.02 s artifacts (Known issue #1).

### Run 2 — 1B baseline (generation + fault) — ⏳ RUNNING
- Model: `granite-3.1-1b-a400m-instruct` · Config: `bench_config_1b.json` (32 experts,
  1 GB budget all nodes) · Harness: pre-fix (same as Run 1, for apples-to-apples).
- Results: `bench/results_1b/` + `SUMMARY.md` (on completion).
- Note: same timing artifacts expected in fault section (pre-fix harness).

### Run 3 — 1B failover-focused — ⏳ QUEUED
- Model: 1B · Config: `bench_config_1b.json` · Harness: **fixed** (`--failover-only
  --failover-runs 15`, 128-token in-flight, kill→leader timing, balanced convergence).
- 75 fault runs (15 × leader-failover, expert-failover-gpu-1, expert-failover-cpu-0,
  rejoin-cpu-1, kill-all-experts).
- Results: `bench/results_1b_failover/` + `SUMMARY.md`.

### Run 4 — 3B failover-focused — PLANNED
- Model: 3B · Config: `bench_config.json` · Harness: fixed. Same 75-run failover suite.

### Run 5 — offloading budget sweep — PLANNED
- Model: 3B · Config: GPU budget swept {600 MB, 900 MB, 1500 MB} (CPU 3 GB fixed).
- `generation-medium` at each budget to measure residency % + throughput + expert latency
  vs budget (the offloading cost curve).

---

_Last updated: see git log / timestamps in each `state.json`._
