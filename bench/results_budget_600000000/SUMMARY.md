# Benchmark: granite-3.1-3b-a800m-instruct (budget 600000000)

Runs: 10 | Results dir: `bench/results_budget_600000000`

## Generation throughput

| scenario | n | tokens | tok/s mean | tok/s p50 | tok/s min | tok/s max | dense (s) | dispatch (s) |
|---|---|---|---|---|---|---|---|---|
| generation-medium | 10 | 128 | 1.04 | 1.22 | 0.55 | 1.46 | 32.3 | 114.0 |

## Fault-injection timings (seconds)

## Expert round-trip timings (per expert HTTP request)

expert records: 147583 | layer records: 41280 | generation records: 10

| field | mean |
|---|---|
| server_seconds (expert GPU/CPU compute) | 8.28 ms |
| network_seconds (RTT) | 4.31 ms |
| serialize_seconds | 1.62 ms |
| deserialize_seconds | 0.22 ms |
| http_seconds (total round-trip) | 12.59 ms |

### Expert compute by serving node

| node | n | mean server_seconds | mean network_seconds |
|---|---|---|---|
| cpu-0 | 25233 | 6.74 ms | 4.29 ms |
| cpu-1 | 25594 | 6.45 ms | 4.82 ms |
| cpu-2 | 25283 | 7.80 ms | 4.67 ms |
| gpu-0 | 36221 | 9.55 ms | 4.22 ms |
| gpu-1 | 35252 | 9.74 ms | 3.81 ms |

### Experts used (served-expert count)

| node | count |
|---|---|
| gpu-0 | 36221 |
| gpu-1 | 35252 |
| cpu-1 | 25594 |
| cpu-2 | 25283 |
| cpu-0 | 25233 |

## Expert residency (where experts lived over time)

residency sample files: 10

| node | samples | owned (mean) | resident (mean) | resident min | resident max | residency % |
|---|---|---|---|---|---|---|
| cpu-0 | 174 | 9.9 | 224 | 0 | 317 | 70.4% |
| cpu-1 | 182 | 9.2 | 220 | 0 | 317 | 75.1% |
| cpu-2 | 177 | 10.1 | 221 | 0 | 317 | 68.6% |
| gpu-0 | 301 | 9.7 | 95 | 0 | 127 | 30.8% |
| gpu-1 | 301 | 10.6 | 109 | 0 | 127 | 32.1% |

## Scenario run log

| scenario | run | tokens | tok/s | leader | key metric |
|---|---|---|---|---|---|
| generation-medium | 0 | 128 | 1.1921611330990176 | gpu-0 |  |
| generation-medium | 1 | 128 | 1.458124305378357 | gpu-0 |  |
| generation-medium | 2 | 128 | 0.5769465883260809 | gpu-0 |  |
| generation-medium | 3 | 128 | 1.4187380690513374 | gpu-0 |  |
| generation-medium | 4 | 128 | 0.6104707743325826 | gpu-0 |  |
| generation-medium | 5 | 128 | 0.5610427388315377 | gpu-0 |  |
| generation-medium | 6 | 128 | 1.419285598496911 | gpu-0 |  |
| generation-medium | 7 | 128 | 1.238531444342478 | gpu-0 |  |
| generation-medium | 8 | 128 | 0.5521398670697564 | gpu-0 |  |
| generation-medium | 9 | 128 | 1.3807563719785156 | gpu-0 |  |

