# Benchmark: granite-3.1-3b-a800m-instruct (budget 1500000000)

Runs: 10 | Results dir: `bench/results_budget_1500000000`

## Generation throughput

| scenario | n | tokens | tok/s mean | tok/s p50 | tok/s min | tok/s max | dense (s) | dispatch (s) |
|---|---|---|---|---|---|---|---|---|
| generation-medium | 10 | 128 | 1.71 | 1.72 | 1.60 | 1.74 | 15.1 | 59.9 |

## Fault-injection timings (seconds)

## Expert round-trip timings (per expert HTTP request)

expert records: 176536 | layer records: 41280 | generation records: 10

| field | mean |
|---|---|
| server_seconds (expert GPU/CPU compute) | 3.55 ms |
| network_seconds (RTT) | 3.33 ms |
| serialize_seconds | 1.67 ms |
| deserialize_seconds | 0.23 ms |
| http_seconds (total round-trip) | 6.88 ms |

### Expert compute by serving node

| node | n | mean server_seconds | mean network_seconds |
|---|---|---|---|
| cpu-0 | 33354 | 3.40 ms | 3.29 ms |
| cpu-1 | 32049 | 3.40 ms | 3.32 ms |
| cpu-2 | 34884 | 3.50 ms | 3.25 ms |
| gpu-0 | 38563 | 4.59 ms | 3.58 ms |
| gpu-1 | 37686 | 2.78 ms | 3.20 ms |

### Experts used (served-expert count)

| node | count |
|---|---|
| gpu-0 | 38563 |
| gpu-1 | 37686 |
| cpu-2 | 34884 |
| cpu-0 | 33354 |
| cpu-1 | 32049 |

## Expert residency (where experts lived over time)

residency sample files: 10

| node | samples | owned (mean) | resident (mean) | resident min | resident max | residency % |
|---|---|---|---|---|---|---|
| cpu-0 | 158 | 7.5 | 236 | 0 | 288 | 98.1% |
| cpu-1 | 158 | 7.0 | 218 | 0 | 255 | 97.0% |
| cpu-2 | 158 | 7.7 | 240 | 0 | 256 | 97.5% |
| gpu-0 | 158 | 8.9 | 274 | 0 | 288 | 96.1% |
| gpu-1 | 158 | 8.9 | 272 | 0 | 287 | 95.5% |

## Scenario run log

| scenario | run | tokens | tok/s | leader | key metric |
|---|---|---|---|---|---|
| generation-medium | 0 | 128 | 1.5985775856442954 | gpu-0 |  |
| generation-medium | 1 | 128 | 1.6796325516796964 | gpu-0 |  |
| generation-medium | 2 | 128 | 1.7182182471864127 | gpu-0 |  |
| generation-medium | 3 | 128 | 1.7144281335451923 | gpu-0 |  |
| generation-medium | 4 | 128 | 1.7004217227644365 | gpu-0 |  |
| generation-medium | 5 | 128 | 1.7329369724563042 | gpu-0 |  |
| generation-medium | 6 | 128 | 1.7243202993207871 | gpu-0 |  |
| generation-medium | 7 | 128 | 1.7392774492885745 | gpu-0 |  |
| generation-medium | 8 | 128 | 1.7192780932009766 | gpu-0 |  |
| generation-medium | 9 | 128 | 1.740781802202614 | gpu-0 |  |

