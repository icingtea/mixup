# Benchmark: granite-3.1-1b-a400m-instruct (failover-focused)

Runs: 75 | Results dir: `bench/results_1b_failover`

## Generation throughput

| scenario | n | tokens | tok/s mean | tok/s p50 | tok/s min | tok/s max | dense (s) | dispatch (s) |
|---|---|---|---|---|---|---|---|---|

## Fault-injection timings (seconds)

| scenario | metric | n | mean | median | p95 | min | max |
|---|---|---|---|---|---|---|---|
| expert-failover-cpu-0 | seconds | 15 | 1.811 | 1.798 | 2.073 | 1.643 | 2.084 |
| expert-failover-gpu-1 | seconds | 15 | 2.875 | 1.880 | 1.952 | 1.809 | 16.858 |
| kill-all-experts | seconds | 15 | 10.336 | 7.526 | 24.484 | 6.869 | 24.587 |
| leader-failover | seconds | 15 | 11.593 | 11.169 | 12.547 | 10.474 | 12.556 |
| rejoin-cpu-1 | seconds | 15 | 14.444 | 15.476 | 15.569 | 3.487 | 15.750 |

## In-flight request during failover

failover runs with in-flight request: 75 | completed: 2 | errored: 73

## Expert round-trip timings (per expert HTTP request)

expert records: 416701 | layer records: 132777 | generation records: 56

| field | mean |
|---|---|
| server_seconds (expert GPU/CPU compute) | 5.44 ms |
| network_seconds (RTT) | 3.43 ms |
| serialize_seconds | 1.14 ms |
| deserialize_seconds | 0.22 ms |
| http_seconds (total round-trip) | 8.87 ms |

### Expert compute by serving node

| node | n | mean server_seconds | mean network_seconds |
|---|---|---|---|
| cpu-0 | 61466 | 3.86 ms | 3.47 ms |
| cpu-1 | 62805 | 3.88 ms | 3.54 ms |
| cpu-2 | 60902 | 3.43 ms | 3.52 ms |
| gpu-0 | 125814 | 9.45 ms | 3.59 ms |
| gpu-1 | 105714 | 3.66 ms | 3.11 ms |

### Experts used (served-expert count)

| node | count |
|---|---|
| gpu-0 | 125814 |
| gpu-1 | 105714 |
| cpu-1 | 62805 |
| cpu-0 | 61466 |
| cpu-2 | 60902 |

## Expert residency (where experts lived over time)

residency sample files: 75

| node | samples | owned (mean) | resident (mean) | resident min | resident max | residency % |
|---|---|---|---|---|---|---|
| cpu-0 | 444 | 4.5 | 80 | 0 | 159 | 55.3% |
| cpu-1 | 399 | 4.7 | 82 | 0 | 158 | 54.2% |
| cpu-2 | 466 | 4.1 | 79 | 0 | 158 | 61.2% |
| gpu-0 | 454 | 11.8 | 231 | 0 | 317 | 61.2% |
| gpu-1 | 422 | 10.6 | 227 | 0 | 317 | 66.7% |

## Scenario run log

| scenario | run | tokens | tok/s | leader | key metric |
|---|---|---|---|---|---|
| leader-failover | 0 | - | - | - | 10.474 |
| leader-failover | 1 | - | - | - | 11.131 |
| leader-failover | 2 | - | - | - | 11.449 |
| leader-failover | 3 | - | - | - | 11.104 |
| leader-failover | 4 | - | - | - | 11.5 |
| leader-failover | 5 | - | - | - | 11.084 |
| leader-failover | 6 | - | - | - | 12.503 |
| leader-failover | 7 | - | - | - | 11.106 |
| leader-failover | 8 | - | - | - | 12.488 |
| leader-failover | 9 | - | - | - | 11.167 |
| leader-failover | 10 | - | - | - | 12.556 |
| leader-failover | 11 | - | - | - | 11.169 |
| leader-failover | 12 | - | - | - | 12.547 |
| leader-failover | 13 | - | - | - | 11.125 |
| leader-failover | 14 | - | - | - | 12.495 |
| expert-failover-gpu-1 | 0 | - | - | - | 16.858 |
| expert-failover-gpu-1 | 1 | - | - | - | 1.913 |
| expert-failover-gpu-1 | 2 | - | - | - | 1.952 |
| expert-failover-gpu-1 | 3 | - | - | - | 1.876 |
| expert-failover-gpu-1 | 4 | - | - | - | 1.939 |
| expert-failover-gpu-1 | 5 | - | - | - | 1.81 |
| expert-failover-gpu-1 | 6 | - | - | - | 1.856 |
| expert-failover-gpu-1 | 7 | - | - | - | 1.874 |
| expert-failover-gpu-1 | 8 | - | - | - | 1.834 |
| expert-failover-gpu-1 | 9 | - | - | - | 1.888 |
| expert-failover-gpu-1 | 10 | - | - | - | 1.917 |
| expert-failover-gpu-1 | 11 | - | - | - | 1.809 |
| expert-failover-gpu-1 | 12 | - | - | - | 1.832 |
| expert-failover-gpu-1 | 13 | - | - | - | 1.88 |
| expert-failover-gpu-1 | 14 | - | - | - | 1.886 |
| expert-failover-cpu-0 | 0 | - | - | - | 1.765 |
| expert-failover-cpu-0 | 1 | - | - | - | 1.785 |
| expert-failover-cpu-0 | 2 | - | - | - | 1.866 |
| expert-failover-cpu-0 | 3 | - | - | - | 1.807 |
| expert-failover-cpu-0 | 4 | - | - | - | 2.084 |
| expert-failover-cpu-0 | 5 | - | - | - | 1.643 |
| expert-failover-cpu-0 | 6 | - | - | - | 1.839 |
| expert-failover-cpu-0 | 7 | - | - | - | 1.801 |
| expert-failover-cpu-0 | 8 | - | - | - | 1.646 |
| expert-failover-cpu-0 | 9 | - | - | - | 1.752 |
| expert-failover-cpu-0 | 10 | - | - | - | 1.753 |
| expert-failover-cpu-0 | 11 | - | - | - | 1.831 |
| expert-failover-cpu-0 | 12 | - | - | - | 1.724 |
| expert-failover-cpu-0 | 13 | - | - | - | 1.798 |
| expert-failover-cpu-0 | 14 | - | - | - | 2.073 |
| rejoin-cpu-1 | 0 | - | - | - | 14.897 |
| rejoin-cpu-1 | 1 | - | - | - | 15.041 |
| rejoin-cpu-1 | 2 | - | - | - | 15.476 |
| rejoin-cpu-1 | 3 | - | - | - | 15.002 |
| rejoin-cpu-1 | 4 | - | - | - | 15.508 |
| rejoin-cpu-1 | 5 | - | - | - | 15.498 |
| rejoin-cpu-1 | 6 | - | - | - | 15.567 |
| rejoin-cpu-1 | 7 | - | - | - | 14.972 |
| rejoin-cpu-1 | 8 | - | - | - | 14.415 |
| rejoin-cpu-1 | 9 | - | - | - | 14.46 |
| rejoin-cpu-1 | 10 | - | - | - | 15.75 |
| rejoin-cpu-1 | 11 | - | - | - | 15.569 |
| rejoin-cpu-1 | 12 | - | - | - | 15.526 |
| rejoin-cpu-1 | 13 | - | - | - | 15.495 |
| rejoin-cpu-1 | 14 | - | - | - | 3.487 |
| kill-all-experts | 0 | - | - | - | 7.376 |
| kill-all-experts | 1 | - | - | - | 7.807 |
| kill-all-experts | 2 | - | - | - | 7.23 |
| kill-all-experts | 3 | - | - | - | 7.811 |
| kill-all-experts | 4 | - | - | - | 7.421 |
| kill-all-experts | 5 | - | - | - | 24.484 |
| kill-all-experts | 6 | - | - | - | 6.869 |
| kill-all-experts | 7 | - | - | - | 8.089 |
| kill-all-experts | 8 | - | - | - | 7.526 |
| kill-all-experts | 9 | - | - | - | 16.463 |
| kill-all-experts | 10 | - | - | - | 7.603 |
| kill-all-experts | 11 | - | - | - | 7.106 |
| kill-all-experts | 12 | - | - | - | 7.355 |
| kill-all-experts | 13 | - | - | - | 24.587 |
| kill-all-experts | 14 | - | - | - | 7.309 |

