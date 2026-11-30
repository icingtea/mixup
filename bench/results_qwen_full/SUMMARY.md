# Benchmark: Qwen1.5-MoE-A2.7B-Chat (full)

Runs: 105 | Results dir: `bench/results_qwen_full`

## Generation throughput

| scenario | n | tokens | tok/s mean | tok/s p50 | tok/s min | tok/s max | dense (s) | dispatch (s) |
|---|---|---|---|---|---|---|---|---|
| generation-large | 5 | 512 | 0.26 | 0.26 | 0.25 | 0.27 | 184.5 | 1763.5 |
| generation-medium | 10 | 128 | 0.32 | 0.33 | 0.29 | 0.36 | 42.2 | 357.9 |
| generation-small | 15 | 32 | 0.35 | 0.35 | 0.31 | 0.40 | 10.9 | 80.5 |

## Fault-injection timings (seconds)

| scenario | metric | n | mean | median | p95 | min | max |
|---|---|---|---|---|---|---|---|
| expert-failover-cpu-0 | seconds | 15 | 1.720 | 1.576 | 1.802 | 1.504 | 3.686 |
| expert-failover-gpu-1 | seconds | 15 | 7.617 | 4.266 | 11.511 | 3.186 | 17.224 |
| kill-all-experts | seconds | 15 | 15.312 | 15.185 | 15.454 | 14.658 | 17.025 |
| leader-failover | seconds | 15 | 10.900 | 10.692 | 11.751 | 10.312 | 11.811 |
| rejoin-cpu-1 | seconds | 15 | 120.244 | 120.215 | 120.421 | 120.032 | 120.448 |

## In-flight request during failover

failover runs with in-flight request: 75 | completed: 53 | errored: 22

## Expert round-trip timings (per expert HTTP request)

expert records: 349068 | layer records: 116774 | generation records: 34

| field | mean |
|---|---|
| server_seconds (expert GPU/CPU compute) | 64.51 ms |
| network_seconds (RTT) | 5.19 ms |
| serialize_seconds | 1.99 ms |
| deserialize_seconds | 0.21 ms |
| http_seconds (total round-trip) | 69.70 ms |

### Expert compute by serving node

| node | n | mean server_seconds | mean network_seconds |
|---|---|---|---|
| cpu-0 | 71970 | 54.31 ms | 5.58 ms |
| cpu-1 | 72932 | 52.46 ms | 5.49 ms |
| cpu-2 | 73790 | 56.51 ms | 5.49 ms |
| gpu-0 | 65808 | 101.42 ms | 4.57 ms |
| gpu-1 | 64568 | 61.02 ms | 4.71 ms |

### Experts used (served-expert count)

| node | count |
|---|---|
| cpu-2 | 73790 |
| cpu-1 | 72932 |
| cpu-0 | 71970 |
| gpu-0 | 65808 |
| gpu-1 | 64568 |

## Expert residency (where experts lived over time)

residency sample files: 105

| node | samples | owned (mean) | resident (mean) | resident min | resident max | residency % |
|---|---|---|---|---|---|---|
| cpu-0 | 3796 | 10.6 | 97 | 0 | 115 | 28.7% |
| cpu-1 | 3763 | 12.2 | 100 | 0 | 115 | 25.6% |
| cpu-2 | 3801 | 16.9 | 112 | 0 | 115 | 20.8% |
| gpu-0 | 3825 | 9.9 | 24 | 0 | 28 | 7.6% |
| gpu-1 | 3764 | 11.3 | 72 | 0 | 86 | 19.9% |

## Scenario run log

| scenario | run | tokens | tok/s | leader | key metric |
|---|---|---|---|---|---|
| generation-small | 0 | 32 | 0.33285835262611874 | gpu-0 |  |
| generation-small | 1 | 32 | 0.31927983729354265 | gpu-0 |  |
| generation-small | 2 | 32 | 0.3061175923263507 | gpu-0 |  |
| generation-small | 3 | 32 | 0.32508243970287665 | gpu-0 |  |
| generation-small | 4 | 32 | 0.3208339927823751 | gpu-0 |  |
| generation-small | 5 | 32 | 0.3300392519550068 | gpu-0 |  |
| generation-small | 6 | 32 | 0.34727128829407256 | gpu-0 |  |
| generation-small | 7 | 32 | 0.33891546907088055 | gpu-0 |  |
| generation-small | 8 | 32 | 0.36349628682297314 | gpu-0 |  |
| generation-small | 9 | 32 | 0.3770844677923466 | gpu-0 |  |
| generation-small | 10 | 32 | 0.3725723743093742 | gpu-0 |  |
| generation-small | 11 | 32 | 0.3791781870441347 | gpu-0 |  |
| generation-small | 12 | 32 | 0.3838906404882074 | gpu-0 |  |
| generation-small | 13 | 32 | 0.3976463309396913 | gpu-0 |  |
| generation-small | 14 | 32 | 0.3960135375700452 | gpu-0 |  |
| generation-medium | 0 | 128 | 0.3606836047784898 | gpu-0 |  |
| generation-medium | 1 | 128 | 0.33667463654595137 | gpu-0 |  |
| generation-medium | 2 | 128 | 0.3387377327444964 | gpu-0 |  |
| generation-medium | 3 | 128 | 0.3391050356533809 | gpu-0 |  |
| generation-medium | 4 | 128 | 0.3372385595102695 | gpu-0 |  |
| generation-medium | 5 | 128 | 0.3149064942048172 | gpu-0 |  |
| generation-medium | 6 | 128 | 0.3075086076111548 | gpu-0 |  |
| generation-medium | 7 | 128 | 0.2964637236441387 | gpu-0 |  |
| generation-medium | 8 | 128 | 0.28920300034541707 | gpu-0 |  |
| generation-medium | 9 | 128 | 0.29506117685364597 | gpu-0 |  |
| generation-large | 0 | 512 | 0.2678641799748722 | gpu-0 |  |
| generation-large | 1 | 512 | 0.2683607894667558 | gpu-0 |  |
| generation-large | 2 | 512 | 0.26327391861380595 | gpu-0 |  |
| generation-large | 3 | 512 | 0.2604708352894164 | gpu-0 |  |
| generation-large | 4 | 512 | 0.2547234314968649 | gpu-0 |  |
| leader-failover | 0 | - | - | - | 11.267 |
| leader-failover | 1 | - | - | - | 10.363 |
| leader-failover | 2 | - | - | - | 10.755 |
| leader-failover | 3 | - | - | - | 10.312 |
| leader-failover | 4 | - | - | - | 11.651 |
| leader-failover | 5 | - | - | - | 11.427 |
| leader-failover | 6 | - | - | - | 11.751 |
| leader-failover | 7 | - | - | - | 10.974 |
| leader-failover | 8 | - | - | - | 10.68 |
| leader-failover | 9 | - | - | - | 10.322 |
| leader-failover | 10 | - | - | - | 10.589 |
| leader-failover | 11 | - | - | - | 10.354 |
| leader-failover | 12 | - | - | - | 11.811 |
| leader-failover | 13 | - | - | - | 10.558 |
| leader-failover | 14 | - | - | - | 10.692 |
| expert-failover-gpu-1 | 0 | - | - | - | 17.224 |
| expert-failover-gpu-1 | 1 | - | - | - | 3.186 |
| expert-failover-gpu-1 | 2 | - | - | - | 4.023 |
| expert-failover-gpu-1 | 3 | - | - | - | 4.083 |
| expert-failover-gpu-1 | 4 | - | - | - | 3.963 |
| expert-failover-gpu-1 | 5 | - | - | - | 4.062 |
| expert-failover-gpu-1 | 6 | - | - | - | 4.266 |
| expert-failover-gpu-1 | 7 | - | - | - | 4.266 |
| expert-failover-gpu-1 | 8 | - | - | - | 3.932 |
| expert-failover-gpu-1 | 9 | - | - | - | 11.511 |
| expert-failover-gpu-1 | 10 | - | - | - | 10.796 |
| expert-failover-gpu-1 | 11 | - | - | - | 10.531 |
| expert-failover-gpu-1 | 12 | - | - | - | 11.008 |
| expert-failover-gpu-1 | 13 | - | - | - | 10.89 |
| expert-failover-gpu-1 | 14 | - | - | - | 10.52 |
| expert-failover-cpu-0 | 0 | - | - | - | 3.686 |
| expert-failover-cpu-0 | 1 | - | - | - | 1.802 |
| expert-failover-cpu-0 | 2 | - | - | - | 1.576 |
| expert-failover-cpu-0 | 3 | - | - | - | 1.572 |
| expert-failover-cpu-0 | 4 | - | - | - | 1.535 |
| expert-failover-cpu-0 | 5 | - | - | - | 1.504 |
| expert-failover-cpu-0 | 6 | - | - | - | 1.53 |
| expert-failover-cpu-0 | 7 | - | - | - | 1.605 |
| expert-failover-cpu-0 | 8 | - | - | - | 1.544 |
| expert-failover-cpu-0 | 9 | - | - | - | 1.592 |
| expert-failover-cpu-0 | 10 | - | - | - | 1.595 |
| expert-failover-cpu-0 | 11 | - | - | - | 1.518 |
| expert-failover-cpu-0 | 12 | - | - | - | 1.588 |
| expert-failover-cpu-0 | 13 | - | - | - | 1.546 |
| expert-failover-cpu-0 | 14 | - | - | - | 1.6 |
| rejoin-cpu-1 | 0 | - | - | - | 120.041 |
| rejoin-cpu-1 | 1 | - | - | - | 120.353 |
| rejoin-cpu-1 | 2 | - | - | - | 120.421 |
| rejoin-cpu-1 | 3 | - | - | - | 120.184 |
| rejoin-cpu-1 | 4 | - | - | - | 120.246 |
| rejoin-cpu-1 | 5 | - | - | - | 120.215 |
| rejoin-cpu-1 | 6 | - | - | - | 120.448 |
| rejoin-cpu-1 | 7 | - | - | - | 120.157 |
| rejoin-cpu-1 | 8 | - | - | - | 120.418 |
| rejoin-cpu-1 | 9 | - | - | - | 120.306 |
| rejoin-cpu-1 | 10 | - | - | - | 120.27 |
| rejoin-cpu-1 | 11 | - | - | - | 120.2 |
| rejoin-cpu-1 | 12 | - | - | - | 120.21 |
| rejoin-cpu-1 | 13 | - | - | - | 120.161 |
| rejoin-cpu-1 | 14 | - | - | - | 120.032 |
| kill-all-experts | 0 | - | - | - | 17.025 |
| kill-all-experts | 1 | - | - | - | 15.185 |
| kill-all-experts | 2 | - | - | - | 15.172 |
| kill-all-experts | 3 | - | - | - | 15.166 |
| kill-all-experts | 4 | - | - | - | 15.25 |
| kill-all-experts | 5 | - | - | - | 15.223 |
| kill-all-experts | 6 | - | - | - | 14.658 |
| kill-all-experts | 7 | - | - | - | 15.158 |
| kill-all-experts | 8 | - | - | - | 15.269 |
| kill-all-experts | 9 | - | - | - | 15.173 |
| kill-all-experts | 10 | - | - | - | 15.17 |
| kill-all-experts | 11 | - | - | - | 15.044 |
| kill-all-experts | 12 | - | - | - | 15.321 |
| kill-all-experts | 13 | - | - | - | 15.412 |
| kill-all-experts | 14 | - | - | - | 15.454 |

