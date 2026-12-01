Measured source: `5eae4d46bc27ee68297c27025d53de5fe3694e3e`.

## Decode throughput (tok/s)

| Lin | BS | AR | DFlash | LoopCache | LoopSpec_fixed | LCS-v2 BF16 |
|---|---|---|---|---|---|---|
| 2048 | 1 | 19.33 | 23.02 | 48.76 | 51.78 | 125.24 |
| 2048 | 2 | 36.99 | 38.22 | 87.65 | 88.47 | 196.36 |
| 2048 | 4 | 68.80 | 75.71 | 172.47 | 144.67 | 330.77 |
| 2048 | 8 | 127.69 | 130.49 | 266.45 | 197.88 | 495.50 |
| 2048 | 16 | 225.01 | 236.79 | 411.30 | 283.61 | 656.21 |
| 2048 | 32 | 368.86 | invalid_decode_barrier | 510.82 | 350.33 | 838.56 |
| 4096 | 1 | 18.14 | 18.93 | 50.00 | 50.61 | 121.21 |
| 4096 | 2 | 34.48 | 24.51 | 89.78 | 76.92 | 188.27 |
| 4096 | 4 | 63.66 | 49.91 | 163.86 | 124.68 | 272.43 |
| 4096 | 8 | 113.93 | 87.43 | 243.13 | 164.19 | 369.76 |
| 4096 | 16 | 187.31 | 158.09 | 360.08 | 217.29 | 453.27 |
| 4096 | 32 | kv_pool_oom | invalid_decode_barrier | invalid_decode_barrier | kv_pool_oom | kv_pool_oom |

## Whole-request E2E throughput (tok/s)

| Lin | BS | AR | DFlash | LoopCache | LoopSpec_fixed | LCS-v2 BF16 |
|---|---|---|---|---|---|---|
| 2048 | 1 | 18.61 | 22.01 | 45.78 | 46.61 | 99.88 |
| 2048 | 2 | 34.36 | 35.49 | 82.78 | 74.71 | 140.15 |
| 2048 | 4 | 60.16 | 65.28 | 159.29 | 111.15 | 195.70 |
| 2048 | 8 | 100.67 | 102.47 | 236.97 | 138.72 | 242.63 |
| 2048 | 16 | 151.64 | 158.33 | 348.65 | 175.24 | 274.08 |
| 2048 | 32 | 207.00 | invalid_decode_barrier | 421.77 | 196.98 | 298.73 |
| 4096 | 1 | 16.88 | 17.54 | 43.98 | 41.96 | 80.60 |
| 4096 | 2 | 30.28 | 22.26 | 80.01 | 58.07 | 106.76 |
| 4096 | 4 | 50.56 | 41.33 | 140.37 | 81.85 | 126.66 |
| 4096 | 8 | 78.02 | 63.63 | 196.31 | 96.53 | 143.34 |
| 4096 | 16 | 106.29 | 94.61 | 271.23 | 112.44 | 155.47 |
| 4096 | 32 | kv_pool_oom | invalid_decode_barrier | invalid_decode_barrier | kv_pool_oom | kv_pool_oom |

Decode excludes prefill and uses the client wall interval after every request has its first token. Whole-request E2E includes prefill and admission. Values are medians of three complete 512-token measurements following a 512-token warmup. Invalid and OOM cells are never assigned throughput.
