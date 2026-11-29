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
| `Qwen1.5-MoE-A2.7B-Chat` | 14.3B | 2.7B | 60 | 4 | 24 | 2048 | ~27 GB | sharded (8 files + index) |

Expert bytes (placement constant): **75.5 MB** (1B) / **151.0 MB** (3B) / **396 MB** (Qwen) — one expert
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

### Run 3 — 1B failover-focused — ✅ DONE (75 runs)
- Model: 1B · Config: `bench_config_1b.json` · Harness: **fixed** (`--failover-only
  --failover-runs 15`, 128-token in-flight, kill→leader timing, balanced convergence).
- Results: `bench/results_1b_failover/` + `SUMMARY.md`.
- **Fault timings (median / mean, n=15 each):**
  - leader-failover (kill→new leader): **11.17 s / 11.59 s** (10.5–12.6 s, tight).
  - expert death gpu-1: **1.88 s / 2.88 s** (median 1.88 s; run 0 = 16.9 s cold-start outlier).
  - expert death cpu-0: **1.80 s / 1.81 s** (1.64–2.08 s, tight).
  - rejoin cpu-1: **15.48 s / 14.44 s** (median 15.5 s; one 3.5 s outlier).
  - kill-all (leader solo): **7.53 s / 10.34 s** (6.9–24.6 s, variable — 4 nodes die).
- Residency during failover surge: GPUs own ~11–12 experts (61–67% resident), CPUs ~4–5
  (54–61% resident) — the over-assignment during failover is what drives eviction.
- Expert compute: gpu-0 9.45 ms (offloading tax), gpu-1 3.66 ms, CPUs 3.4–3.9 ms; RTT ~3.4 ms.

> **In-flight request caveat:** "completed: 2 / errored: 73" is misleading — for
> expert-failover/rejoin the generation is still running when the record is written
> (`in_flight_completed=None`), so it's counted as "errored". Only leader-failover (15/15
> errored — the request dies with the leader) is meaningful. The expert/rejoin recovery
> mid-flight is real but not yet captured; see fix note in Run 5+.

### Run 4 — 3B failover-focused — ✅ DONE (75 runs)
- Model: 3B · Config: `bench_config.json` (40 experts, GPU 900 MB / CPU 3 GB) · Harness: fixed.
- Results: `bench/results_3b_failover/` + `SUMMARY.md`.
- **Fault timings (median, n=15 each):** leader-failover **11.19 s**; expert death gpu-1 **1.90 s**;
  expert death cpu-0 **7.29 s** (mean 6.33 s, 1.7–13.4 s — cpu-0 owns ~10 experts, so reassign is slower);
  rejoin cpu-1 **16.11 s**; kill-all solo **16.20 s** (6.4–24.6 s).

## 1B vs 3B failover comparison (median, n=15 each)

| metric | 1B (32 exp) | 3B (40 exp) | interpretation |
|---|---|---|---|
| leader-failover (kill→new leader) | 11.17 s | 11.19 s | **model-independent** (dense reload + gossip) |
| expert death gpu-1 | 1.88 s | 1.90 s | **model-independent** (gossip detection) |
| expert death cpu-0 | 1.80 s | 7.29 s | **scales with # experts on the dead node** (~5 vs ~10) |
| rejoin cpu-1 | 15.48 s | 16.11 s | ~model-independent (boot + gossip; experts load lazily) |
| kill-all solo | 7.53 s | 16.20 s | **scales with total experts** (32 vs 40) |

**Conclusion:** failover latency is dominated by gossip detection + node boot + dense-model
reload (all model-size-independent). The only model-dependent parts are expert *reassignment*
(expert-death scales with the dead node's expert count) and the leader's *solo* recovery
(scales with total experts). Rejoin does **not** scale with model size because a node only
needs a few experts loaded before the routing re-admits it — the rest load lazily.

### Run 5 — offloading budget sweep — ✅ DONE (5 points)
- Model: 3B · `generation-medium` (128 tok) × 10 at GPU budgets {0.3, 0.6, 0.9, 1.2, 1.5 GB}
  (CPU budget 3 GB fixed). Results: `bench/results_budget_*/` + `bench/BUDGET_SWEEP.md`.
- **Offloading cliff at ~1.2 GB/GPU:** GPU residency 42%→54%→**91%**→96%; GPU expert p95
  **~20 ms → ~7 ms** (~3×); throughput **~1.0 → ~1.7 tok/s**. Below ~1.2 GB the GPU pages
  its experts (eviction/reload); above it there's no offloading.
- Model: 3B · Config: GPU budget swept {600 MB, 900 MB, 1500 MB} (CPU 3 GB fixed).
- `generation-medium` at each budget to measure residency % + throughput + expert latency
  vs budget (the offloading cost curve).

### Run 6 — Qwen1.5-MoE-A2.7B failover-focused — ✅ DONE (75 runs)
- Model: Qwen1.5-MoE-A2.7B-Chat (14.3B / 60 experts) · Config: `bench_config_qwen.json`
  (2 GPU + 3 CPU, CPU 8 GB RAM, expert budgets gpu-0 0.5 GB / gpu-1 1.5 GB / cpu 4 GB).
- Results: `bench/results_qwen_failover/` + `SUMMARY.md`.
- **Fault timings (median, n=15 each):** leader-failover **10.72 s**; expert death gpu-1
  **4.18 s**; expert death cpu-0 **3.89 s**; rejoin cpu-1 **24.29 s** (bimodal, 6/15
  >120 s timeout); kill-all solo **13.76 s**.
- **Failover is now partly model-size-dependent:**
  - leader-failover stays ~11 s (dense reload + gossip bound) — same as 1B/3B.
  - expert death ≈4 s vs ~1.9 s at 1B/3B (~2×) — reassigning 396 MB experts is slower.
  - rejoin ≈24 s vs ~15.5 s at 1B/3B, *and* ~40% of runs exceed the 120 s poll timeout
    (bimodal) — the large-expert reload on restart is slow/unstable.
  - kill-all solo ≈13.8 s, between 1B (7.5 s) and 3B (16.2 s).
- **Expert compute:** GPU ~18–40 ms, CPU ~53–77 ms per expert (fp32 CPU is ~3× slower).
- **Residency:** 4–21% (the 27 GB model exceeds the cluster's fast memory, so most
  experts live on disk — heavy offloading).

## 1B vs 3B vs Qwen failover (median, n=15 each)

| metric | 1B (32 exp) | 3B (40 exp) | Qwen (60 exp) |
|---|---|---|---|
| leader-failover | 11.17 s | 11.19 s | 10.72 s |
| expert death gpu | 1.88 s | 1.90 s | 4.18 s |
| expert death cpu-0 | 1.80 s | 7.29 s | 3.89 s |
| rejoin | 15.48 s | 16.11 s | 24.29 s (6/15 >120 s) |
| kill-all solo | 7.53 s | 16.20 s | 13.76 s |

---

_Last updated: see git log / timestamps in each `state.json`._
