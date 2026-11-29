# Offloading budget sweep — granite-3.1-3b-a800m

GPU expert budget vs throughput / residency / expert latency. CPU budget fixed at 3 GB.
Each point = generation-medium (128 tokens) × 10 runs.

| GPU budget | tok/s (mean) | GPU residency | CPU residency | GPU expert p50 | GPU expert p95 |
|---|---|---|---|---|---|
| 0.3 GB | 1.10 | 41.9% | 81.5% | 7.1 ms | 18.8 ms |
| 0.6 GB | 1.04 | 44.1% | 76.2% | 8.0 ms | 21.7 ms |
| 0.9 GB | 0.97 | 54.0% | 74.4% | 7.8 ms | 23.3 ms |
| 1.2 GB | 1.57 | 90.6% | 95.0% | 3.1 ms | 9.9 ms |
| 1.5 GB | 1.71 | 95.7% | 97.6% | 2.8 ms | 6.6 ms |

## The offloading cliff is at ~1.2 GB

- **GPU residency** rises monotonically 42% → 44% → 54% → **91%** → 96%. Below ~1.2 GB
  the GPU keeps only ~half its experts resident (evicting the rest to disk); above it,
  the GPU holds >90% (no offloading).
- **GPU expert p95** is ~19–23 ms below 1.2 GB (disk-reload tail) and **~7–10 ms above** —
  a **~3× offloading tax**.
- **Throughput** is ~1.0 tok/s (flat, noisy) at 0.3–0.9 GB, then jumps to **~1.6–1.7 tok/s**
  once the budget lets the GPUs hold their experts.

## Interpretation

The budget floor for "no offloading" on a 40-expert / 2-GPU cluster is ~1.2 GB/GPU
(8 experts each = the natural share). Below that, forcing the GPU to page its experts
costs ~3× the p95 expert latency and ~40–65% of throughput, via (1) eviction/reload
latency and (2) the planner pushing experts onto slower CPU nodes. The residency curve is
the clean, monotonic signal; throughput is noisier (replan + offloading churn) but shows
the same cliff.

## Raw results

- `bench/results_budget_300000000/` … `1500000000/` (each with `SUMMARY.md`)
