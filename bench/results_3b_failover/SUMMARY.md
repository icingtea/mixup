# Benchmark: granite-3.1-3b-a800m-instruct (failover-focused)

Runs: 75 | Results dir: `bench/results_3b_failover`

## Generation throughput

| scenario | n | tokens | tok/s mean | tok/s p50 | tok/s min | tok/s max | dense (s) | dispatch (s) |
|---|---|---|---|---|---|---|---|---|

## Fault-injection timings (seconds)

| scenario | metric | n | mean | median | p95 | min | max |
|---|---|---|---|---|---|---|---|
| expert-failover-cpu-0 | seconds | 15 | 6.326 | 7.294 | 12.552 | 1.715 | 13.386 |
| expert-failover-gpu-1 | seconds | 15 | 2.997 | 1.898 | 2.586 | 1.835 | 17.018 |
| kill-all-experts | seconds | 15 | 18.046 | 16.195 | 24.560 | 6.371 | 24.611 |
| leader-failover | seconds | 15 | 11.298 | 11.191 | 12.453 | 10.440 | 12.504 |
| rejoin-cpu-1 | seconds | 15 | 14.337 | 16.112 | 16.436 | 0.955 | 17.999 |

## In-flight request during failover

failover runs with in-flight request: 75 | completed: 3 | errored: 72

## Expert round-trip timings (per expert HTTP request)

expert records: 419044 | layer records: 135024 | generation records: 31

| field | mean |
|---|---|
| server_seconds (expert GPU/CPU compute) | 13.30 ms |
| network_seconds (RTT) | 4.87 ms |
| serialize_seconds | 1.60 ms |
| deserialize_seconds | 0.31 ms |
| http_seconds (total round-trip) | 18.16 ms |

### Expert compute by serving node

| node | n | mean server_seconds | mean network_seconds |
|---|---|---|---|
| cpu-0 | 61128 | 9.40 ms | 4.88 ms |
| cpu-1 | 65215 | 8.76 ms | 4.80 ms |
| cpu-2 | 63981 | 9.24 ms | 5.08 ms |
| gpu-0 | 123201 | 22.68 ms | 5.28 ms |
| gpu-1 | 105519 | 9.86 ms | 4.29 ms |

### Experts used (served-expert count)

| node | count |
|---|---|
| gpu-0 | 123201 |
| gpu-1 | 105519 |
| cpu-1 | 65215 |
| cpu-2 | 63981 |
| cpu-0 | 61128 |

## Expert residency (where experts lived over time)

residency sample files: 75

| node | samples | owned (mean) | resident (mean) | resident min | resident max | residency % |
|---|---|---|---|---|---|---|
| cpu-0 | 364 | 8.7 | 217 | 0 | 317 | 78.1% |
| cpu-1 | 347 | 9.0 | 227 | 0 | 317 | 78.9% |
| cpu-2 | 357 | 9.3 | 218 | 0 | 317 | 73.1% |
| gpu-0 | 496 | 12.5 | 135 | 0 | 190 | 33.8% |
| gpu-1 | 433 | 10.1 | 161 | 0 | 190 | 49.8% |

## Scenario run log

| scenario | run | tokens | tok/s | leader | key metric |
|---|---|---|---|---|---|
| leader-failover | 0 | - | - | - | 12.504 |
| leader-failover | 1 | - | - | - | 11.16 |
| leader-failover | 2 | - | - | - | 10.44 |
| leader-failover | 3 | - | - | - | 12.233 |
| leader-failover | 4 | - | - | - | 10.478 |
| leader-failover | 5 | - | - | - | 10.796 |
| leader-failover | 6 | - | - | - | 12.453 |
| leader-failover | 7 | - | - | - | 10.912 |
| leader-failover | 8 | - | - | - | 11.466 |
| leader-failover | 9 | - | - | - | 11.176 |
| leader-failover | 10 | - | - | - | 10.44 |
| leader-failover | 11 | - | - | - | 11.217 |
| leader-failover | 12 | - | - | - | 11.484 |
| leader-failover | 13 | - | - | - | 11.191 |
| leader-failover | 14 | - | - | - | 11.523 |
| expert-failover-gpu-1 | 0 | - | - | - | 17.018 |
| expert-failover-gpu-1 | 1 | - | - | - | 1.898 |
| expert-failover-gpu-1 | 2 | - | - | - | 1.88 |
| expert-failover-gpu-1 | 3 | - | - | - | 1.96 |
| expert-failover-gpu-1 | 4 | - | - | - | 1.872 |
| expert-failover-gpu-1 | 5 | - | - | - | 1.867 |
| expert-failover-gpu-1 | 6 | - | - | - | 1.938 |
| expert-failover-gpu-1 | 7 | - | - | - | 1.835 |
| expert-failover-gpu-1 | 8 | - | - | - | 1.872 |
| expert-failover-gpu-1 | 9 | - | - | - | 1.84 |
| expert-failover-gpu-1 | 10 | - | - | - | 1.867 |
| expert-failover-gpu-1 | 11 | - | - | - | 2.586 |
| expert-failover-gpu-1 | 12 | - | - | - | 2.403 |
| expert-failover-gpu-1 | 13 | - | - | - | 2.03 |
| expert-failover-gpu-1 | 14 | - | - | - | 2.085 |
| expert-failover-cpu-0 | 0 | - | - | - | 2.073 |
| expert-failover-cpu-0 | 1 | - | - | - | 1.945 |
| expert-failover-cpu-0 | 2 | - | - | - | 7.294 |
| expert-failover-cpu-0 | 3 | - | - | - | 10.351 |
| expert-failover-cpu-0 | 4 | - | - | - | 7.355 |
| expert-failover-cpu-0 | 5 | - | - | - | 10.361 |
| expert-failover-cpu-0 | 6 | - | - | - | 10.279 |
| expert-failover-cpu-0 | 7 | - | - | - | 2.095 |
| expert-failover-cpu-0 | 8 | - | - | - | 13.386 |
| expert-failover-cpu-0 | 9 | - | - | - | 1.964 |
| expert-failover-cpu-0 | 10 | - | - | - | 1.715 |
| expert-failover-cpu-0 | 11 | - | - | - | 9.562 |
| expert-failover-cpu-0 | 12 | - | - | - | 1.812 |
| expert-failover-cpu-0 | 13 | - | - | - | 12.552 |
| expert-failover-cpu-0 | 14 | - | - | - | 2.144 |
| rejoin-cpu-1 | 0 | - | - | - | 15.492 |
| rejoin-cpu-1 | 1 | - | - | - | 16.112 |
| rejoin-cpu-1 | 2 | - | - | - | 16.241 |
| rejoin-cpu-1 | 3 | - | - | - | 16.242 |
| rejoin-cpu-1 | 4 | - | - | - | 15.576 |
| rejoin-cpu-1 | 5 | - | - | - | 16.436 |
| rejoin-cpu-1 | 6 | - | - | - | 17.999 |
| rejoin-cpu-1 | 7 | - | - | - | 16.08 |
| rejoin-cpu-1 | 8 | - | - | - | 15.84 |
| rejoin-cpu-1 | 9 | - | - | - | 16.363 |
| rejoin-cpu-1 | 10 | - | - | - | 16.141 |
| rejoin-cpu-1 | 11 | - | - | - | 0.955 |
| rejoin-cpu-1 | 12 | - | - | - | 16.267 |
| rejoin-cpu-1 | 13 | - | - | - | 9.568 |
| rejoin-cpu-1 | 14 | - | - | - | 9.748 |
| kill-all-experts | 0 | - | - | - | 22.877 |
| kill-all-experts | 1 | - | - | - | 24.342 |
| kill-all-experts | 2 | - | - | - | 24.395 |
| kill-all-experts | 3 | - | - | - | 7.151 |
| kill-all-experts | 4 | - | - | - | 16.069 |
| kill-all-experts | 5 | - | - | - | 16.195 |
| kill-all-experts | 6 | - | - | - | 24.611 |
| kill-all-experts | 7 | - | - | - | 15.983 |
| kill-all-experts | 8 | - | - | - | 6.371 |
| kill-all-experts | 9 | - | - | - | 24.279 |
| kill-all-experts | 10 | - | - | - | 24.485 |
| kill-all-experts | 11 | - | - | - | 7.165 |
| kill-all-experts | 12 | - | - | - | 16.013 |
| kill-all-experts | 13 | - | - | - | 16.187 |
| kill-all-experts | 14 | - | - | - | 24.56 |

