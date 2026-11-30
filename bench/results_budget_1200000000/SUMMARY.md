# Benchmark: granite-3.1-3b-a800m-instruct (budget 1200000000)

Runs: 10 | Results dir: `bench/results_budget_1200000000`

## Generation throughput

| scenario | n | tokens | tok/s mean | tok/s p50 | tok/s min | tok/s max | dense (s) | dispatch (s) |
|---|---|---|---|---|---|---|---|---|
| generation-medium | 10 | 128 | 1.57 | 1.66 | 1.12 | 1.71 | 17.1 | 65.8 |

## Fault-injection timings (seconds)

## Expert round-trip timings (per expert HTTP request)

expert records: 177263 | layer records: 41280 | generation records: 10

| field | mean |
|---|---|
| server_seconds (expert GPU/CPU compute) | 4.06 ms |
| network_seconds (RTT) | 3.36 ms |
| serialize_seconds | 1.78 ms |
| deserialize_seconds | 0.21 ms |
| http_seconds (total round-trip) | 7.42 ms |

### Expert compute by serving node

| node | n | mean server_seconds | mean network_seconds |
|---|---|---|---|
| cpu-0 | 34913 | 3.94 ms | 3.20 ms |
| cpu-1 | 35391 | 3.55 ms | 3.22 ms |
| cpu-2 | 34749 | 3.90 ms | 3.23 ms |
| gpu-0 | 36670 | 5.64 ms | 3.76 ms |
| gpu-1 | 35540 | 3.23 ms | 3.35 ms |

### Experts used (served-expert count)

| node | count |
|---|---|
| gpu-0 | 36670 |
| gpu-1 | 35540 |
| cpu-1 | 35391 |
| cpu-0 | 34913 |
| cpu-2 | 34749 |

## Expert residency (where experts lived over time)

residency sample files: 10

| node | samples | owned (mean) | resident (mean) | resident min | resident max | residency % |
|---|---|---|---|---|---|---|
| cpu-0 | 164 | 8.6 | 259 | 0 | 317 | 94.7% |
| cpu-1 | 164 | 8.2 | 253 | 0 | 317 | 96.1% |
| cpu-2 | 161 | 8.7 | 267 | 0 | 317 | 95.6% |
| gpu-0 | 173 | 8.1 | 217 | 0 | 254 | 84.3% |
| gpu-1 | 173 | 7.9 | 221 | 0 | 254 | 87.3% |

## Scenario run log

| scenario | run | tokens | tok/s | leader | key metric |
|---|---|---|---|---|---|
| generation-medium | 0 | 128 | 1.587616002208193 | gpu-0 |  |
| generation-medium | 1 | 128 | 1.4740532817419927 | gpu-0 |  |
| generation-medium | 2 | 128 | 1.115186703346786 | gpu-0 |  |
| generation-medium | 3 | 128 | 1.6463772626317512 | gpu-0 |  |
| generation-medium | 4 | 128 | 1.6766147376317988 | gpu-0 |  |
| generation-medium | 5 | 128 | 1.6872561946261948 | gpu-0 |  |
| generation-medium | 6 | 128 | 1.7059545120432946 | gpu-0 |  |
| generation-medium | 7 | 128 | 1.700322646186286 | gpu-0 |  |
| generation-medium | 8 | 128 | 1.6784112531642517 | gpu-0 |  |
| generation-medium | 9 | 128 | 1.4285842891623175 | gpu-0 |  |

