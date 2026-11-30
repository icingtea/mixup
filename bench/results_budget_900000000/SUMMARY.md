# Benchmark: granite-3.1-3b-a800m-instruct (budget 900000000)

Runs: 10 | Results dir: `bench/results_budget_900000000`

## Generation throughput

| scenario | n | tokens | tok/s mean | tok/s p50 | tok/s min | tok/s max | dense (s) | dispatch (s) |
|---|---|---|---|---|---|---|---|---|
| generation-medium | 10 | 128 | 0.97 | 0.92 | 0.56 | 1.41 | 35.5 | 114.0 |

## Fault-injection timings (seconds)

## Expert round-trip timings (per expert HTTP request)

expert records: 147684 | layer records: 41280 | generation records: 10

| field | mean |
|---|---|
| server_seconds (expert GPU/CPU compute) | 8.23 ms |
| network_seconds (RTT) | 4.30 ms |
| serialize_seconds | 1.61 ms |
| deserialize_seconds | 0.24 ms |
| http_seconds (total round-trip) | 12.53 ms |

### Expert compute by serving node

| node | n | mean server_seconds | mean network_seconds |
|---|---|---|---|
| cpu-0 | 24947 | 6.31 ms | 4.41 ms |
| cpu-1 | 24390 | 6.41 ms | 4.86 ms |
| cpu-2 | 24373 | 6.94 ms | 4.32 ms |
| gpu-0 | 37111 | 10.71 ms | 4.26 ms |
| gpu-1 | 36863 | 9.10 ms | 3.87 ms |

### Experts used (served-expert count)

| node | count |
|---|---|
| gpu-0 | 37111 |
| gpu-1 | 36863 |
| cpu-0 | 24947 |
| cpu-1 | 24390 |
| cpu-2 | 24373 |

## Expert residency (where experts lived over time)

residency sample files: 10

| node | samples | owned (mean) | resident (mean) | resident min | resident max | residency % |
|---|---|---|---|---|---|---|
| cpu-0 | 182 | 8.7 | 217 | 0 | 317 | 77.8% |
| cpu-1 | 189 | 8.9 | 212 | 0 | 317 | 74.4% |
| cpu-2 | 170 | 9.0 | 190 | 0 | 317 | 66.2% |
| gpu-0 | 305 | 11.3 | 152 | 0 | 190 | 42.1% |
| gpu-1 | 305 | 10.9 | 164 | 0 | 190 | 46.8% |

## Scenario run log

| scenario | run | tokens | tok/s | leader | key metric |
|---|---|---|---|---|---|
| generation-medium | 0 | 128 | 1.2877334155239326 | gpu-0 |  |
| generation-medium | 1 | 128 | 1.053857941768977 | gpu-0 |  |
| generation-medium | 2 | 128 | 1.3650488209907392 | gpu-0 |  |
| generation-medium | 3 | 128 | 0.5834481675860979 | gpu-0 |  |
| generation-medium | 4 | 128 | 0.7879473156497337 | gpu-0 |  |
| generation-medium | 5 | 128 | 0.642571659966509 | gpu-0 |  |
| generation-medium | 6 | 128 | 1.3393527019840126 | gpu-0 |  |
| generation-medium | 7 | 128 | 1.4113179237116007 | gpu-0 |  |
| generation-medium | 8 | 128 | 0.6929158650088054 | gpu-0 |  |
| generation-medium | 9 | 128 | 0.5621179766444565 | gpu-0 |  |

