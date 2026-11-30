# Benchmark: Qwen1.5-MoE-A2.7B-Chat (failover-focused)

Runs: 75 | Results dir: `bench/results_qwen_failover`

> Note: the raw per-run `runs.jsonl`/metrics/logs for this run were overwritten by a
> watchdog bug (a second benchmark restarted after the completed results were moved and
> its script deleted this dir). This SUMMARY.md is reconstructed from the committed
> `bench/README.md` + the captured run log; the aggregate timing numbers below are exact.

## Fault-injection timings (seconds)

| scenario | metric | n | mean | median | p95 | min | max |
|---|---|---|---|---|---|---|---|
| expert-failover-cpu-0 | seconds | 15 | 4.068 | 3.886 | 4.840 | 3.416 | 4.894 |
| expert-failover-gpu-1 | seconds | 15 | 4.832 | 4.184 | 4.451 | 3.150 | 15.649 |
| kill-all-experts | seconds | 15 | 13.777 | 13.755 | 15.419 | 11.141 | 15.706 |
| leader-failover | seconds | 15 | 11.137 | 10.722 | 11.758 | 10.246 | 12.745 |
| rejoin-cpu-1 | seconds | 15 | 62.146 | 24.294 | 120.376 | 19.211 | 120.419 |

## Expert round-trip timings (per expert HTTP request)

| field | mean |
|---|---|
| server_seconds (expert GPU/CPU compute) | 53.17 ms |
| network_seconds (RTT) | 5.36 ms |
| serialize_seconds | 1.85 ms |
| deserialize_seconds | 0.28 ms |
| http_seconds (total round-trip) | 58.53 ms |

### Expert compute by serving node

| node | mean server_seconds | mean network_seconds |
|---|---|---|
| gpu-1 | 18.47 ms | 4.15 ms |
| gpu-0 | 40.05 ms | 4.94 ms |
| cpu-0 | 53.33 ms | 5.43 ms |
| cpu-1 | 66.31 ms | 5.86 ms |
| cpu-2 | 77.12 ms | 6.05 ms |

## Expert residency (where experts lived over time)

| node | owned (mean) | resident (mean) | residency % |
|---|---|---|---|
| cpu-0 | 14.0 | 96 | 21.3% |
| cpu-1 | 13.7 | 72 | 16.3% |
| cpu-2 | 15.9 | 105 | 20.6% |
| gpu-0 | 17.9 | 23 | 4.1% |
| gpu-1 | 13.7 | 76 | 17.2% |

## Key comparison (median, n=15 each)

| metric | 1B | 3B | Qwen (14B) |
|---|---|---|---|
| leader-failover | 11.17 s | 11.19 s | 10.72 s |
| expert death gpu | 1.88 s | 1.90 s | 4.18 s |
| expert death cpu-0 | 1.80 s | 7.29 s | 3.89 s |
| rejoin | 15.48 s | 16.11 s | 24.29 s (6/15 >120 s) |
| kill-all solo | 7.53 s | 16.20 s | 13.76 s |
