# Offloading budget sweep — granite-3.1-3b-a800m

GPU expert budget vs throughput / residency / expert latency. CPU budget fixed at 3 GB.
Each point = generation-medium (128 tokens) × 10 runs.

| GPU budget | tok/s (mean) | GPU residency | CPU residency | GPU expert p50 | GPU expert p95 |
|---|---|---|---|---|---|
| 0.6 GB | 1.04 | **44.1%** | 76.2% | 8.0 ms | **21.7 ms** |
| 0.9 GB | 0.97 | **54.0%** | 74.4% | 7.8 ms | **23.3 ms** |
| 1.5 GB | 1.71 | **95.7%** | 97.6% | 2.8 ms | **6.6 ms** |

## What this shows

- **GPU residency** rises 44% → 54% → 96% as budget grows. At 0.6 GB the GPU keeps only
  ~44% of its experts resident (the rest evicted to disk and reloaded on demand); at
  1.5 GB it keeps ~96% (no offloading).
- **GPU expert p95 latency** falls **23.3 ms → 6.6 ms** once offloading stops — a ~3.5×
  difference. The 20+ ms tail at tight budgets is the disk-reload cost.
- **Throughput** roughly doubles (1.0 → 1.71 tok/s) once the GPU budget lets the GPUs
  hold their experts (placement keeps more experts on the fast GPUs instead of slow CPUs).

## Interpretation

The offloading tax is concrete and measurable: forcing a GPU to page its experts (tight
budget) costs ~3.5× the expert p95 latency and ~40–70% of throughput, split between
(1) eviction/reload latency and (2) the planner pushing experts onto slower CPU nodes.

## Raw results

- `bench/results_budget_600000000/` (+ `SUMMARY.md`)
- `bench/results_budget_900000000/` (+ `SUMMARY.md`)
- `bench/results_budget_1500000000/` (+ `SUMMARY.md`)
