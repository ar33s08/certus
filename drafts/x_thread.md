# X thread draft — fill ⟨⟩

1/ I built an LLM inference engine overnight to see how much machinery vLLM
actually needs to be fast.

Answer: 5 files. 2.5k lines of Python. On a DGX Spark it keeps pace with
vLLM and SGLang on Qwen3-4B — and does two things they don't.

Thread with numbers ↓ (github.com/ar33s08/certus)

2/ The design in one breath: the ENTIRE decode step — norm→QKV→RoPE→paged
attention→MLP→LM-head→greedy-sample — is one captured CUDA graph per batch
size. Zero allocs in the hot loop. Paged KV with device-side block tables.
Continuous batching.

3/ Numbers (Qwen3-4B bf16, GB10, box shared with live traffic):

Three-way, Qwen3-0.6B, zero-error runs on a shared GB10:
decode @1 stream: vLLM 112 | Certus 89 | SGLang 62 tok/s
@8 streams aggregate: vLLM 933 | Certus 780 | SGLang 443
Certus beats SGLang by 44% — with 3 fewer files.
TTFT 0.02–0.05s. Certus boots in 5.8s vs 3–5 min cold.
boot: 5s (vLLM: 3-5 min cold — this mattered more than I expected)

4/ The "certus" part: every completion carries a SHA-256 receipt. Same
prompt → same bytes, provably. 6 prompts × 3 runs: byte-equal, all receipts
match. Greedy decode that you can hand a lawyer.

5/ The flex: when Certus disagrees with HuggingFace greedy, HF's own top-2
logit margin at the flip is ≤1 ulp of bf16 (including true ties at 0.0).

Certus diverges from HF only where HF is a coin flip.

Script to reproduce: scripts/margin_probe.py

6/ Two bugs that ate 3 hours each, both in the README:

- flat KV cache → all 36 layers shared one row set → fluent garbage
- idle CUDA-graph rows writing live sequences' K/V

Per-layer residual diffs vs hf.model() caught the first. Block 0 null-reserve
killed the second.

7/ Not "I beat vLLM" — vLLM is a spacecraft. It's "the 3 ideas that matter
fit in five files." Graph-pinned decode + paged KV + continuous batching =
that's the sauce. Everything else is ecosystem.

Repo + bench harness + methodology: github.com/ar33s08/certus
