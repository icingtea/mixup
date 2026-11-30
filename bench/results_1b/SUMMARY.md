# Benchmark: granite-3.1-1b-a400m-instruct

Runs: 44 | Results dir: `bench/results_1b`

## Generation throughput

| scenario | n | tokens | tok/s mean | tok/s p50 | tok/s min | tok/s max | dense (s) | dispatch (s) |
|---|---|---|---|---|---|---|---|---|
| generation-large | 5 | 512 | 2.68 | 2.66 | 2.58 | 2.76 | 48.5 | 143.0 |
| generation-medium | 10 | 128 | 2.80 | 2.79 | 2.72 | 2.91 | 10.8 | 34.9 |
| generation-small | 15 | 32 | 2.42 | 2.48 | 1.67 | 2.59 | 2.7 | 10.7 |

## Fault-injection timings (seconds)

| scenario | metric | n | mean | median | p95 | min | max |
|---|---|---|---|---|---|---|---|
| expert-failover-cpu-0 | seconds | 3 | 0.028 | 0.029 | 0.029 | 0.025 | 0.029 |
| expert-failover-gpu-1 | seconds | 3 | 4.888 | 0.028 | 0.028 | 0.026 | 14.611 |
| kill-all-experts | seconds | 2 | 0.019 | 0.019 | 0.019 | 0.019 | 0.019 |
| leader-failover | seconds | 3 | 3.438 | 1.029 | 1.029 | 0.008 | 9.277 |
| rejoin-cpu-1 | seconds | 3 | 15.622 | 15.587 | 15.587 | 15.390 | 15.888 |

## Expert round-trip timings (per expert HTTP request)

expert records: 404115 | layer records: 130990 | generation records: 31

| field | mean |
|---|---|
| server_seconds (expert GPU/CPU compute) | 3.65 ms |
| network_seconds (RTT) | 3.25 ms |
| serialize_seconds | 0.99 ms |
| deserialize_seconds | 0.21 ms |
| http_seconds (total round-trip) | 6.91 ms |

### Expert compute by serving node

| node | n | mean server_seconds | mean network_seconds |
|---|---|---|---|
| cpu-0 | 53810 | 2.86 ms | 3.36 ms |
| cpu-1 | 37444 | 3.03 ms | 3.52 ms |
| cpu-2 | 58829 | 2.69 ms | 3.50 ms |
| gpu-0 | 128707 | 5.30 ms | 3.22 ms |
| gpu-1 | 125325 | 2.93 ms | 3.05 ms |

### Experts used (served-expert count)

| node | count |
|---|---|
| gpu-0 | 128707 |
| gpu-1 | 125325 |
| cpu-2 | 58829 |
| cpu-0 | 53810 |
| cpu-1 | 37444 |

## Expert residency (where experts lived over time)

residency sample files: 44

| node | samples | owned (mean) | resident (mean) | resident min | resident max | residency % |
|---|---|---|---|---|---|---|
| cpu-0 | 432 | 3.0 | 61 | 0 | 159 | 63.4% |
| cpu-1 | 426 | 2.1 | 40 | 0 | 158 | 60.7% |
| cpu-2 | 438 | 2.9 | 59 | 0 | 158 | 64.2% |
| gpu-0 | 432 | 12.5 | 282 | 0 | 317 | 70.5% |
| gpu-1 | 426 | 12.5 | 285 | 0 | 317 | 71.0% |

## Scenario run log

| scenario | run | tokens | tok/s | leader | key metric |
|---|---|---|---|---|---|
| generation-small | 0 | 32 | 1.6678217385887275 | gpu-0 |  |
| generation-small | 1 | 32 | 2.137854530948314 | gpu-0 |  |
| generation-small | 2 | 32 | 2.3938008374667916 | gpu-0 |  |
| generation-small | 3 | 32 | 2.5203604441726313 | gpu-0 |  |
| generation-small | 4 | 32 | 2.446060863157901 | gpu-0 |  |
| generation-small | 5 | 32 | 2.505514280090525 | gpu-0 |  |
| generation-small | 6 | 32 | 2.4121567946885762 | gpu-0 |  |
| generation-small | 7 | 32 | 2.4819313224159356 | gpu-0 |  |
| generation-small | 8 | 32 | 2.4306569699703005 | gpu-0 |  |
| generation-small | 9 | 32 | 2.4674973663209587 | gpu-0 |  |
| generation-small | 10 | 32 | 2.555786708732633 | gpu-0 |  |
| generation-small | 11 | 32 | 2.548547471933851 | gpu-0 |  |
| generation-small | 12 | 32 | 2.585429267128531 | gpu-0 |  |
| generation-small | 13 | 32 | 2.5606750201566237 | gpu-0 |  |
| generation-small | 14 | 32 | 2.570316022989533 | gpu-0 |  |
| generation-medium | 0 | 128 | 2.8588138344033758 | gpu-0 |  |
| generation-medium | 1 | 128 | 2.7414529596266757 | gpu-0 |  |
| generation-medium | 2 | 128 | 2.8902505085287 | gpu-0 |  |
| generation-medium | 3 | 128 | 2.9141443349284732 | gpu-0 |  |
| generation-medium | 4 | 128 | 2.77552657762448 | gpu-0 |  |
| generation-medium | 5 | 128 | 2.7930137689279473 | gpu-0 |  |
| generation-medium | 6 | 128 | 2.790158604502075 | gpu-0 |  |
| generation-medium | 7 | 128 | 2.7621629926057727 | gpu-0 |  |
| generation-medium | 8 | 128 | 2.719324155147088 | gpu-0 |  |
| generation-medium | 9 | 128 | 2.784955120720865 | gpu-0 |  |
| generation-large | 0 | 512 | 2.7422044587131316 | gpu-0 |  |
| generation-large | 1 | 512 | 2.7585296522612666 | gpu-0 |  |
| generation-large | 2 | 512 | 2.6323118110098624 | gpu-0 |  |
| generation-large | 3 | 512 | 2.5802116808250215 | gpu-0 |  |
| generation-large | 4 | 512 | 2.6623689117482474 | gpu-0 |  |
| leader-failover | 0 | - | - | - | 0.008 |
| leader-failover | 1 | - | - | - | 9.277 |
| leader-failover | 2 | - | - | - | 1.029 |
| expert-failover-gpu-1 | 0 | - | - | - | 14.611 |
| expert-failover-gpu-1 | 1 | - | - | - | 0.028 |
| expert-failover-gpu-1 | 2 | - | - | - | 0.026 |
| expert-failover-cpu-0 | 0 | - | - | - | 0.029 |
| expert-failover-cpu-0 | 1 | - | - | - | 0.029 |
| expert-failover-cpu-0 | 2 | - | - | - | 0.025 |
| rejoin-cpu-1 | 0 | - | - | - | 15.39 |
| rejoin-cpu-1 | 1 | - | - | - | 15.888 |
| rejoin-cpu-1 | 2 | - | - | - | 15.587 |
| kill-all-experts | 0 | - | - | - | 0.019 |
| kill-all-experts | 1 | - | - | - | 0.019 |

