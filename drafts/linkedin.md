# LinkedIn draft — fill ⟨⟩ then post

I spent the night building an LLM inference engine from scratch to see if a
2,500-line Python project could stand next to vLLM and SGLang on an NVIDIA
DGX Spark. It can — and in a couple of ways it doesn't belong in the same
weight class.

The project: **Certus** — a CUDA-graph-pinned inference engine for GB10
unified memory. The whole hot decode path — norms, QKV, RoPE, paged flash
attention, MLP, LM head, greedy sampling — is ONE captured CUDA graph per
batch size. Zero allocations between tokens. Paged KV cache whose block
tables live on the GPU, so paging never syncs the host. Continuous batching
with slot compaction. OpenAI-compatible server. Boots in ~5 seconds.

The numbers (Qwen3-4B-Instruct bf16, on a GB10 shared with live production
traffic — contention included, not hidden):

Qwen3-0.6B-Instruct, three-way, same box, same suite, zero-error runs:
• Decode:  vLLM 112 tok/s | Certus 89 tok/s | SGLang 62 tok/s
• 8-stream aggregate: vLLM 933 | Certus 780 | SGLang 443 tok/s
• TTFT: 0.02–0.05s across the board

Qwen3-4B-Instruct bf16: Certus 20.7 tok/s single-stream under production
bot-load — while vLLM's graph-mode boot (3–5 min cold) got OOM-killed 0/24
attempts on the same shared box. Certus booted every single time: 5.8s.

Stability: 1,012 prompts / 234k tokens in a 40-minute soak, zero unexpected
failures, block pool fully reclaimed. Determinism: 6 prompts × 3 repeats
byte-identical with SHA-256 receipts on every response — that's the
"certus" part.

And the correctness story I'm actually most proud of: when Certus disagrees
with HuggingFace greedy decode, I can show HF's own top-2 logit margin at the
flip point is ≤ 1 ulp of bf16 — including exact ties. **Certus diverges from
HF only where HF itself is a coin flip.**

Two war stories in the README: the flat KV cache that made every layer share
the same rows (fluent garbage, perfect microtests), and the idle batch row
that kept writing real K/V into live sequences during CUDA-graph capture.

The honest framing: this is not "I beat vLLM" — vLLM is 500k lines of
battle-tested machinery. This is "the three ideas that matter — graph-pinned
decode, paged KV, continuous batching — fit in five files and give you
comparable numbers on this box, with 40× faster cold boot and determinism you
can verify."

Code, bench harness, and methodology (all reproducible):
https://github.com/ar33s08/certus

Built with an agent on a DGX Spark at 4am, between production workloads that
we politely refused to disturb.

#LLM #Inference #vLLM #DGXSpark #NVIDIA #BuildInPublic
