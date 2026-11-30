
_Bench model: Qwen3-4B-Instruct (bf16); suite hashed into every file; median over all successful requests._

| Engine | Model | tok/s c=1 | tok/s c=8 (median/req) | agg tok/s c=8 | TTFT c=1 (s) | TTFT c=8 p95 (s) | errors |
|---|---|---|---|---|---|---|---|
| certus-06b | 0.6B | 88.765 | 110.05 | 780.42 | 0.027 | 0.2325 | 0 |
| vllm-06b | 0.6B | 112.14 | 125.845 | 933.12 | 0.02 | 0.2174 | 0 |
| sglang-06b | 0.6B | 61.665 | 67.245 | 442.8 | 0.048 | 3.2177 | 0 |
| certus | 4B | 17.405 | 15.29 | 119.74 | 0.057 | 0.7376 | 12 |

### Decode tok/s by prompt category (c1)

| Engine | chat | code | long | prefix |
|---|---|---|---|---|
| certus-06b | 103.145 | 78.59 | 100.54 | 88.405 |
| vllm-06b | 112.84 | 112.69 | 111.27 | 105.78 |
| sglang-06b | 62.52 | 62.715 | 61.085 | 54.7 |
| certus | 16.61 | 18.24 | 20.265 | 9.25 |

### Decode tok/s by prompt category (c8)

| Engine | chat | code | long | prefix |
|---|---|---|---|---|
| certus-06b | 112.955 | 111.05 | 95.745 | 84.99 |
| vllm-06b | 126.86 | 126.03 | 118.09 | 108.43 |
| sglang-06b | 67.555 | 67.76 | 64.335 | 58.775 |
| certus | 16.725 | 12.345 | 16.705 | 16.925 |

### Determinism receipts

all_identical: **True** (6 prompts × 3 repeats, byte-equal sha256 + matching X-Certus-Receipt)
