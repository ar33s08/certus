"""Certus: a lean, graph-pinned inference engine for NVIDIA GB10 (DGX Spark).

Design contract:
  - one CUDA graph per batch size covering the ENTIRE decode step
    (rope -> qkv -> attention -> mlp -> lm_head -> argmax -> kv/token write)
  - paged KV with device-side block tables (pointer-static, graph-safe)
  - all memory preallocated at boot; no allocations in the hot loop
  - deterministic greedy decode; every completion ships a sha256 receipt
"""

__version__ = "0.1.0"
