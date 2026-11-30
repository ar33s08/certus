from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    eos_token_ids: list[int]
    name: str = "certus-qwen3"

    @staticmethod
    def from_dir(path: str) -> "ModelConfig":
        with open(os.path.join(path, "config.json")) as fh:
            c = json.load(fh)
        eos = c.get("eos_token_id", 0)
        if isinstance(eos, list):
            eos_ids = [int(x) for x in eos]
        else:
            eos_ids = [int(eos)]
        im_end = c.get("im_end_id")
        return ModelConfig(
            vocab_size=int(c["vocab_size"]),
            hidden_size=int(c["hidden_size"]),
            intermediate_size=int(c["intermediate_size"]),
            num_hidden_layers=int(c["num_hidden_layers"]),
            num_attention_heads=int(c["num_attention_heads"]),
            num_key_value_heads=int(c["num_key_value_heads"]),
            head_dim=int(c.get("head_dim", c["hidden_size"] // c["num_attention_heads"])),
            rms_norm_eps=float(c.get("rms_norm_eps", 1e-6)),
            rope_theta=float(c.get("rope_theta", 1_000_000.0)),
            tie_word_embeddings=bool(c.get("tie_word_embeddings", False)),
            eos_token_ids=eos_ids,
            name=os.path.basename(path.rstrip("/")),
        )


@dataclass
class EngineConfig:
    model_dir: str
    max_seqs: int = 8
    max_len: int = 3072
    block_size: int = 32
    dtype: str = "bf16"          # weights storage; "fp8" enables _scaled_mm path
    quantize_weights: bool = True  # fp8-quantize the big GEMMs when dtype == fp8
    chunk_prefill: int = 1024
    device: str = "cuda"
    serve_host: str = "0.0.0.0"
    serve_port: int = 18400
    spec_decode: bool = False
    spec_len: int = 4
    extra: dict = field(default_factory=dict)
