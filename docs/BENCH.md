
_Bench model: Qwen3-0.6B (three-way) + Qwen3-4B (Certus); suite hashed into every file; median over all successful requests._

| Engine | Model | tok/s c=1 | tok/s c=8 (median/req) | agg tok/s c=8 | TTFT c=1 (s) | TTFT c=8 p95 (s) | errors |
|---|---|---|---|---|---|---|---|
| certus-06b | 0.6B | 126.74 | 142.695 | 976.38 | 0.018 | 0.2434 | 0 |
| vllm-06b | 0.6B | 112.14 | 125.845 | 933.12 | 0.02 | 0.2174 | 0 |
| sglang-06b | 0.6B | 61.665 | 67.245 | 442.8 | 0.048 | 3.2177 | 0 |
| certus | 4B | 20.64 | 15.29 | 119.74 | 0.088 | 0.7376 | 29 |

### Decode tok/s by prompt category (c1)

| Engine | chat | code | long | prefix |
|---|---|---|---|---|
| certus-06b | 127.255 | 127.055 | 123.83 | 106.555 |
| vllm-06b | 112.84 | 112.69 | 111.27 | 105.78 |
| sglang-06b | 62.52 | 62.715 | 61.085 | 54.7 |
| certus | 20.855 | 11 | 10.55 | — |

### Decode tok/s by prompt category (c8)

| Engine | chat | code | long | prefix |
|---|---|---|---|---|
| certus-06b | 146.02 | 144.325 | 119.86 | 103.275 |
| vllm-06b | 126.86 | 126.03 | 118.09 | 108.43 |
| sglang-06b | 67.555 | 67.76 | 64.335 | 58.775 |
| certus | 16.725 | 12.345 | 16.705 | 16.925 |

### Determinism receipts

all_identical: **True** (6 prompts × 3 repeats, byte-equal sha256 + matching X-Certus-Receipt)
