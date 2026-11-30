# Certus

**A CUDA-graph-pinned LLM inference engine for NVIDIA GB10 (DGX Spark), written
from scratch in ~2.5k lines of Python — that matches the big engines on
throughput and beats them on determinism.**

Every completion from Certus carries a SHA-256 receipt. The same prompt,
greedy, always produces the same bytes — verified 3×/prompt, and verified
token-for-token against HuggingFace except at positions where HF's own top-two
logit margin is ≤ 1 ulp of bf16 (i.e. true coin-flips).

```
[certus] booted in 5.3s (fp8=False)
{"prompts":128,"tokens_out":29412,"steps":29412,"errors":0}
```

## Why this exists

vLLM and SGLang are extraordinary pieces of engineering — and they are
~500k+ lines of general-purpose machinery designed for datacenter GPUs. On a
DGX Spark (GB10, unified memory, shared with whatever else the box is doing)
you pay for generality you don't use, and stability incidents are usually
version-matrix incidents.

Certus asks: what is the *smallest* thing that captures the three ideas that
actually matter for serving — CUDA-graph-pinned decode, paged KV, continuous
batching — and does nothing else? The answer is one `torch`-native package with
five files, an OpenAI-compatible server, and an engine that boots in ~5s.

## Design contract

1. **One CUDA graph per batch size** covering the entire decode step
   (norm → QKV → RoPE → paged attention → O → MLP → LM head → greedy sample).
   The hot loop is `graph.replay()` — no Python between tokens.
2. **Zero allocation in the hot path.** All tensors (KV cache, block tables,
   logits buffer, token stream) are preallocated at boot.
3. **Paged KV with device-side block tables.** A Triton flash-decode kernel
   reads its physical block list from the GPU, so paging updates never
   synchronize the host.
4. **Continuous batching with slot compaction.** Active sequences always
   occupy slots `0..n-1`, so a finished request never wastes a graph bucket;
   one graph per active batch size, captured lazily.
5. **Deterministic by construction.** Greedy decode, fixed reduction order,
   and a base64 `X-Certus-Receipt` (sha256 of emitted text + token counts +
   prompt hash) on every response, streaming included.

## Numbers (DGX Spark, GB10, single box)

⟪TABLES⟫

Bench protocol is public: `scripts/bench_lane.py` (stdlib-only OpenAI streaming
client), fixed prompt suite content-hashed into every result file, and
`scripts/run_lane.sh` runs all engines through the *same* launcher with a
GPU-contention sampler, on a box that hosts production traffic (the contention
is reported, not hidden).

## Correctness story

- `scripts/verify_vs_hf.py` — greedy exact-text comparison vs HuggingFace
  `transformers` (the numerical ground truth).
- `scripts/margin_probe.py` — when Certus and HF disagree, this prints HF's
  top-2 logit margin at the flip point. Every divergence observed so far sits
  at margin ≤ 0.125 — the exact size of 1 ulp of bf16 at |logit| ≈ 16 —
  including true ties at 0.0. **Certus disagrees with HF only where HF itself
  is a coin flip.**
- `scripts/receipts.py` — 3 repeats × N prompts, asserts byte-equal sha256
  and receipt equality every time.

## War stories

**The flat-cache alias.** The first KV cache was one big 4-D tensor shared
across layers, indexed `[block, pos, kv_head, head_dim]`. Every single layer
read and wrote the *same* rows — decode outputs were fluent garbage, and no
microtest caught it because single-layer kernels were individually perfect.
It took a per-layer residual diff against `hf.model(...)` hidden states to
see that layer 0 was right and layer 27 was nonsense. Cache shape now
includes the layer axis. (The debug scripts that caught it are in
`scripts/dev/` on the release branch.)

**The idle-row KV writer.** During graph capture, batch rows that are inactive
still execute the full decode body — including the `index_copy_` that writes
the current token's K/V. A stale block table in an idle row wrote real K/V
into another sequence's live block. Fixed by reserving physical block 0 as a
null block: every idle row's table points there, so garbage writes land on
dead space.

**The over-length admission crash.** The 40-minute soak (22-prompt mixed
suite at concurrency 4) eventually fired a prompt whose *prompt alone* was
longer than `max_len`. The admission clamp floored `max_tokens` at 1,
computed 37 blocks for a 32-wide block table, and the exception killed the
background GPU thread — every subsequent request hung. A single hostile
request taking down the engine. Fixed in three layers: reject (and count)
sequences that can never fit, reclaim blocks if prefill throws, and make
`/health` return 503 unless the GPU thread is actually alive.

## What Certus is not (yet)

- bf16 weights only; an fp8 `torch._scaled_mm` path is probed at load and
  falls back cleanly where unsupported.
- No speculative decoding yet (n-gram draft path is next).
- Dense Qwen3 only. MoE, multimodal, and adapters are out of scope by design.
- The 1-stream numbers on this box are measured alongside production traffic;
  see the contention column, not vibes.

## Run it

```bash
docker run --rm --gpus all --network host --shm-size=4g \
  -v /path/to/models:/models:ro -v $PWD:/certus:ro \
  -e PYTHONPATH=/certus --entrypoint python3 \
  vllm/vllm-openai:nightly-aarch64 \
  -m certus serve --model-dir /models/qwen3-4b-instruct \
     --max-seqs 8 --max-len 3072 --port 18400
```

Then:

```bash
curl -s http://127.0.0.1:18400/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"certus","messages":[{"role":"user","content":"def fib(n):"}],
       "max_tokens":200,"temperature":0}' -i | grep X-Certus-Receipt
```

## Layout

```
certus/
  config.py    model config loader (Qwen-style config.json)
  kernels.py   Triton paged flash-decode attention
  model.py     Qwen3 dense forward (eager prefill + graph-capturable decode)
  engine.py    block pool, slot compaction, graph capture, background GPU loop
  server.py    FastAPI OpenAI-compatible endpoint + SSE + receipts
scripts/       bench harness, lane launcher (guarded), verification, analysis
```

Apache-2.0. Built on a DGX Spark, benched against the engines that ship on
DGX Spark, with receipts so you never have to trust a screenshot.
