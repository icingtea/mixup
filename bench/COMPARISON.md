# mixup benchmark comparison

Generated: 2026-11-29 03:53:18

## granite-3.1-3b-a800m-instruct

# Benchmark: granite-3.1-3b-a800m-instruct

Runs: 44 | Results dir: `bench/results_3b`

## Generation throughput

| scenario | n | tokens | tok/s mean | tok/s p50 | tok/s min | tok/s max | dense (s) | dispatch (s) |
|---|---|---|---|---|---|---|---|---|
| generation-large | 5 | 512 | 1.25 | 1.27 | 0.94 | 1.45 | 91.6 | 327.8 |
| generation-medium | 10 | 128 | 1.06 | 1.08 | 0.50 | 1.40 | 28.0 | 102.1 |
| generation-small | 15 | 32 | 0.83 | 0.75 | 0.45 | 1.32 | 9.8 | 34.3 |

## Fault-injection timings (seconds)

| scenario | metric | n | mean | min | max | values |
|---|---|---|---|---|---|---|
| expert-failover-cpu-0 | seconds | 3 | 0.024 | 0.020 | 0.027 | [0.027, 0.02, 0.024] |
| expert-failover-gpu-1 | seconds | 3 | 4.883 | 0.019 | 14.605 | [14.605, 0.025, 0.019] |
| kill-all-experts | seconds | 2 | 0.024 | 0.021 | 0.026 | [0.021, 0.026] |
| leader-failover | seconds | 3 | 3.775 | 1.035 | 9.251 | [1.038, 9.251, 1.035] |
| rejoin-cpu-1 | seconds | 3 | 16.248 | 15.696 | 17.308 | [17.308, 15.696, 15.741] |

## Expert round-trip timings (per expert HTTP request)

expert records: 628330 | layer records: 161538 | generation records: 30

| field | mean |
|---|---|
| server_seconds (expert GPU/CPU compute) | 6.78 ms |
| network_seconds (RTT) | 4.10 ms |
| serialize_seconds | 1.81 ms |
| deserialize_seconds | 0.25 ms |
| http_seconds (total round-trip) | 10.88 ms |

### Expert compute by serving node

| node | n | mean server_seconds | mean network_seconds |
|---|---|---|---|
| cpu-0 | 117704 | 4.73 ms | 4.01 ms |
| cpu-1 | 113718 | 5.01 ms | 4.13 ms |
| cpu-2 | 112431 | 5.00 ms | 4.20 ms |
| gpu-0 | 145716 | 9.40 ms | 4.28 ms |
| gpu-1 | 138761 | 8.66 ms | 3.89 ms |

### Experts used (served-expert count)

| node | count |
|---|---|
| gpu-0 | 145716 |
| gpu-1 | 138761 |
| cpu-0 | 117704 |
| cpu-1 | 113718 |
| cpu-2 | 112431 |

## Expert residency (where experts lived over time)

residency sample files: 44

| node | samples | owned (mean) | resident (mean) | resident min | resident max | residency % |
|---|---|---|---|---|---|---|
| cpu-0 | 718 | 8.9 | 247 | 0 | 317 | 86.4% |
| cpu-1 | 725 | 8.6 | 241 | 0 | 318 | 87.1% |
| cpu-2 | 711 | 8.6 | 239 | 0 | 317 | 87.1% |
| gpu-0 | 932 | 9.0 | 147 | 0 | 190 | 50.9% |
| gpu-1 | 919 | 9.8 | 173 | 0 | 190 | 55.5% |

## Scenario run log

| scenario | run | tokens | tok/s | leader | key metric |
|---|---|---|---|---|---|
| generation-small | 0 | 32 | 1.0546724740212674 | gpu-0 |  |
| generation-small | 1 | 32 | 1.1733962169390693 | gpu-0 |  |
| generation-small | 2 | 32 | 0.5523375097831852 | gpu-0 |  |
| generation-small | 3 | 32 | 1.134925916363972 | gpu-0 |  |
| generation-small | 4 | 32 | 0.49276120187309796 | gpu-0 |  |
| generation-small | 5 | 32 | 1.0875989763921252 | gpu-0 |  |
| generation-small | 6 | 32 | 0.60846345458647 | gpu-0 |  |
| generation-small | 7 | 32 | 1.1657424052263339 | gpu-0 |  |
| generation-small | 8 | 32 | 0.519769544001337 | gpu-0 |  |
| generation-small | 9 | 32 | 0.9099572725078299 | gpu-0 |  |
| generation-small | 10 | 32 | 0.748700427761321 | gpu-0 |  |
| generation-small | 11 | 32 | 1.322052581238451 | gpu-0 |  |
| generation-small | 12 | 32 | 0.5682850876300461 | gpu-0 |  |
| generation-small | 13 | 32 | 0.6126570047449887 | gpu-0 |  |
| generation-small | 14 | 32 | 0.44833609602056695 | gpu-0 |  |
| generation-medium | 0 | 128 | 0.500535855325257 | gpu-0 |  |
| generation-medium | 1 | 128 | 1.3955385890628613 | gpu-0 |  |
| generation-medium | 2 | 128 | 1.2682388162520692 | gpu-0 |  |
| generation-medium | 3 | 128 | 0.9987179931902587 | gpu-0 |  |
| generation-medium | 4 | 128 | 1.162007254691406 | gpu-0 |  |
| generation-medium | 5 | 128 | 0.9480101369728532 | gpu-0 |  |
| generation-medium | 6 | 128 | 1.140503528626377 | gpu-0 |  |
| generation-medium | 7 | 128 | 1.174685266165267 | gpu-0 |  |
| generation-medium | 8 | 128 | 1.0226942211140295 | gpu-0 |  |
| generation-medium | 9 | 128 | 0.9567246540080578 | gpu-0 |  |
| generation-large | 0 | 512 | 1.273484249898543 | gpu-0 |  |
| generation-large | 1 | 512 | 1.2130040125088084 | gpu-0 |  |
| generation-large | 2 | 512 | 0.9435203696000815 | gpu-0 |  |
| generation-large | 3 | 512 | 1.44874015626216 | gpu-0 |  |
| generation-large | 4 | 512 | 1.357962213356149 | gpu-0 |  |
| leader-failover | 0 | - | - | - | 1.038 |
| leader-failover | 1 | - | - | - | 9.251 |
| leader-failover | 2 | - | - | - | 1.035 |
| expert-failover-gpu-1 | 0 | - | - | - | 14.605 |
| expert-failover-gpu-1 | 1 | - | - | - | 0.025 |
| expert-failover-gpu-1 | 2 | - | - | - | 0.019 |
| expert-failover-cpu-0 | 0 | - | - | - | 0.027 |
| expert-failover-cpu-0 | 1 | - | - | - | 0.02 |
| expert-failover-cpu-0 | 2 | - | - | - | 0.024 |
| rejoin-cpu-1 | 0 | - | - | - | 17.308 |
| rejoin-cpu-1 | 1 | - | - | - | 15.696 |
| rejoin-cpu-1 | 2 | - | - | - | 15.741 |
| kill-all-experts | 0 | - | - | - | 0.021 |
| kill-all-experts | 1 | - | - | - | 0.026 |


---

## granite-3.1-1b-a400m-instruct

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

