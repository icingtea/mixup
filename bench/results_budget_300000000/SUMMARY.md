# Benchmark: granite-3.1-3b-a800m-instruct (budget 300000000)

Runs: 10 | Results dir: `bench/results_budget_300000000`

## Generation throughput

| scenario | n | tokens | tok/s mean | tok/s p50 | tok/s min | tok/s max | dense (s) | dispatch (s) |
|---|---|---|---|---|---|---|---|---|
| generation-medium | 10 | 128 | 1.10 | 1.20 | 0.70 | 1.29 | 24.9 | 97.0 |

## Fault-injection timings (seconds)

## Expert round-trip timings (per expert HTTP request)

expert records: 155636 | layer records: 41280 | generation records: 10

| field | mean |
|---|---|
| server_seconds (expert GPU/CPU compute) | 7.22 ms |
| network_seconds (RTT) | 3.80 ms |
| serialize_seconds | 1.70 ms |
| deserialize_seconds | 0.20 ms |
| http_seconds (total round-trip) | 11.03 ms |

### Expert compute by serving node

| node | n | mean server_seconds | mean network_seconds |
|---|---|---|---|
| cpu-0 | 28298 | 6.38 ms | 3.85 ms |
| cpu-1 | 28522 | 5.95 ms | 3.82 ms |
| cpu-2 | 25144 | 6.34 ms | 3.80 ms |
| gpu-0 | 37363 | 7.17 ms | 4.00 ms |
| gpu-1 | 36309 | 9.55 ms | 3.55 ms |

### Experts used (served-expert count)

| node | count |
|---|---|
| gpu-0 | 37363 |
| gpu-1 | 36309 |
| cpu-1 | 28522 |
| cpu-0 | 28298 |
| cpu-2 | 25144 |

## Expert residency (where experts lived over time)

residency sample files: 10

| node | samples | owned (mean) | resident (mean) | resident min | resident max | residency % |
|---|---|---|---|---|---|---|
| cpu-0 | 179 | 9.1 | 244 | 0 | 317 | 83.4% |
| cpu-1 | 184 | 9.4 | 243 | 0 | 317 | 81.1% |
| cpu-2 | 179 | 8.5 | 214 | 0 | 317 | 78.3% |
| gpu-0 | 250 | 7.2 | 42 | 0 | 63 | 18.3% |
| gpu-1 | 250 | 10.2 | 55 | 0 | 63 | 16.9% |

## Scenario run log

| scenario | run | tokens | tok/s | leader | key metric |
|---|---|---|---|---|---|
| generation-medium | 0 | 128 | 1.2305939018202618 | gpu-0 |  |
| generation-medium | 1 | 128 | 1.2476937302058695 | gpu-0 |  |
| generation-medium | 2 | 128 | 1.2568565910698661 | gpu-0 |  |
| generation-medium | 3 | 128 | 1.290204607665373 | gpu-0 |  |
| generation-medium | 4 | 128 | 1.2076534164929362 | gpu-0 |  |
| generation-medium | 5 | 128 | 1.1924189538955055 | gpu-0 |  |
| generation-medium | 6 | 128 | 1.1938144493129041 | gpu-0 |  |
| generation-medium | 7 | 128 | 0.7008118994853124 | gpu-0 |  |
| generation-medium | 8 | 128 | 0.7678441587058232 | gpu-0 |  |
| generation-medium | 9 | 128 | 0.9037851089145686 | gpu-0 |  |

