"""Certus model: Qwen3-dense forward, engineered for one-graph decode.

Two paths share the same weights:
  prefill()  — eager, chunked, SDPA, writes KV to the paged cache
  decode()   — the body captured inside one CUDA graph per batch size;
               every tensor it touches is a static buffer.
"""

from __future__ import annotations

import glob
import math
import os

import torch
import torch.nn.functional as F

from .config import EngineConfig, ModelConfig
from .kernels import paged_decode_attention

try:
    from safetensors import safe_open
except ImportError:  # pragma: no cover
    safe_open = None


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return ((xf * inv).to(dt) * w)


class Linear8:
    """fp8 weight GEMM via _scaled_mm with dynamic per-tensor activation scale."""

    def __init__(self, w: torch.Tensor):
        wf = w.float()
        self.scale = (wf.abs().amax() / 448.0).clamp(min=1e-8).to(torch.float32).to(w.device)
        self.w8 = (wf / self.scale).to(torch.float8_e4m3fn)  # [out, in] row-major

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., in] bf16 -> flatten rows
        x2 = x.reshape(-1, x.shape[-1])
        x_scale = (x2.abs().amax() / 448.0).clamp(min=1e-8).to(torch.float32)
        x8 = (x2.float() / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return torch._scaled_mm(x8, self.w8.t(), scale_a=x_scale, scale_b=self.scale,
                                out_dtype=torch.bfloat16)


class Linear16:
    def __init__(self, w: torch.Tensor):
        self.w = w

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(-1, x.shape[-1]) @ self.w.t()


class CertusModel:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.mc = ModelConfig.from_dir(cfg.model_dir)
        self.device = torch.device(cfg.device)
        self.dtype = torch.bfloat16
        self.use_fp8 = cfg.dtype == "fp8" and cfg.quantize_weights
        self._loaded = False

    # ---------------- loading ----------------

    def _safetensor_items(self):
        files = sorted(glob.glob(os.path.join(self.cfg.model_dir, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"no safetensors in {self.cfg.model_dir}")
        for f in files:
            with safe_open(f, framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    yield k, fh.get_tensor(k)

    def _lin(self, w: torch.Tensor):
        if self.use_fp8:
            try:
                return Linear8(w.to(self.device))
            except Exception:
                self.use_fp8 = False
        return Linear16(w.to(self.device))

    def _probe_scaled_mm(self) -> bool:
        try:
            a = torch.randn(8, 64, device=self.device, dtype=torch.float32)
            sa = (a.abs().amax() / 448).to(torch.float32)
            a8 = (a / sa).to(torch.float8_e4m3fn)
            w = torch.randn(64, 64, device=self.device, dtype=torch.float32)
            sw = (w.abs().amax() / 448).to(torch.float32)
            w8 = (w / sw).to(torch.float8_e4m3fn)
            y = torch._scaled_mm(a8, w8.t(), scale_a=sa, scale_b=sw,
                                 out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            return y.shape == (8, 64)
        except Exception:
            return False

    @torch.inference_mode()
    def load(self) -> None:
        if self.use_fp8 and not self._probe_scaled_mm():
            self.use_fp8 = False
        mc = self.mc
        L = mc.num_hidden_layers
        qd = mc.num_attention_heads * mc.head_dim
        kd = mc.num_key_value_heads * mc.head_dim

        raw = {}
        for k, v in self._safetensor_items():
            raw[k] = v

        P: dict[str, object] = {}
        get = lambda n: raw["model." + n].to(self.dtype)

        self.embed = get("embed_tokens.weight").to(self.device)
        P["final_norm"] = get("norm.weight").to(self.device)
        if mc.tie_word_embeddings:
            P["lm"] = self._lin(self.embed)
        else:
            P["lm"] = self._lin(get("lm_head.weight"))

        layers = []
        for i in range(L):
            base = f"layers.{i}."
            q = get(base + "self_attn.q_proj.weight")
            k = get(base + "self_attn.k_proj.weight")
            v = get(base + "self_attn.v_proj.weight")
            lay = {
                "qkv": self._lin(torch.cat([q, k, v], dim=0)),
                "q_norm": get(base + "self_attn.q_norm.weight").to(self.device),
                "k_norm": get(base + "self_attn.k_norm.weight").to(self.device),
                "o": self._lin(get(base + "self_attn.o_proj.weight")),
                "gate_up": self._lin(
                    torch.cat([get(base + "mlp.gate_proj.weight"),
                               get(base + "mlp.up_proj.weight")], dim=0)),
                "down": self._lin(get(base + "mlp.down_proj.weight")),
                "in_ln": get(base + "input_layernorm.weight").to(self.device),
                "post_ln": get(base + "post_attention_layernorm.weight").to(self.device),
            }
            layers.append(lay)
        self.layers = layers
        self.P = P
        self.qd, self.kd = qd, kd

        inv = 1.0 / (mc.rope_theta ** (torch.arange(0, mc.head_dim, 2,
                                                    dtype=torch.float32, device=self.device)
                                       / mc.head_dim))
        self.inv_freq = inv
        self._loaded = True
        del raw

    # ---------------- rope ----------------

    def _rope_cs(self, pos: torch.Tensor):
        # pos: [n] int64 device -> cos/sin [n, hd/2] fp32
        angles = pos.to(torch.float32)[:, None] * self.inv_freq[None, :]
        return torch.cos(angles), torch.sin(angles)

    def _apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        # x: [n, heads, hd]; cos/sin: [n, hd/2] broadcast over heads
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        c = cos[:, None, :]
        s = sin[:, None, :]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)

    # ---------------- KV geometry ----------------

    def set_cache(self, k_cache, v_cache, block_table, bs: int):
        self.k_cache, self.v_cache, self.block_table, self.bs = k_cache, v_cache, block_table, bs

    def _kv_flat_idx(self, block_table_row: torch.Tensor, pos: torch.Tensor, bs: int):
        blk = pos // bs
        off = pos % bs
        return block_table_row.gather(1, blk[:, None]).squeeze(1) * bs + off

    # ---------------- prefill (eager) ----------------

    @torch.inference_mode()
    def prefill(self, tokens: torch.Tensor, start_pos: int, bt_row: torch.Tensor,
                write_idx: torch.Tensor) -> torch.Tensor:
        """Feed chunk tokens[start:start+T]. Returns hidden state rows [T, hidden]."""
        assert start_pos == 0, "v0.1 prefill is single-shot over the full prompt"
        mc = self.mc
        T = tokens.shape[0]
        h = F.embedding(tokens, self.embed)
        pos = torch.arange(start_pos, start_pos + T, device=tokens.device, dtype=torch.long)
        cos, sin = self._rope_cs(pos)
        kvh, hd = mc.num_key_value_heads, mc.head_dim
        abs_kv = torch.arange(0, start_pos + T, device=tokens.device)
        attn_mask = abs_kv[None, :] <= pos[:, None]  # [T, start+T] bool

        for li, lay in enumerate(self.layers):
            k_flat = self.k_cache[li].view(-1, kvh * hd)
            v_flat = self.v_cache[li].view(-1, kvh * hd)
            r = h
            x = _rmsnorm(h, lay["in_ln"], mc.rms_norm_eps)
            qkv = lay["qkv"](x)
            q = qkv[:, : self.qd].view(T, mc.num_attention_heads, hd)
            k = qkv[:, self.qd: self.qd + self.kd].view(T, kvh, hd)
            v = qkv[:, self.qd + self.kd:].view(T, kvh, hd)
            q = _rmsnorm(q, lay["q_norm"], mc.rms_norm_eps)
            k = _rmsnorm(k, lay["k_norm"], mc.rms_norm_eps)
            q = self._apply_rope(q, cos, sin)
            k = self._apply_rope(k, cos, sin)
            k_flat.index_copy_(0, write_idx, k.reshape(T, kvh * hd))
            v_flat.index_copy_(0, write_idx, v.reshape(T, kvh * hd))

            q_a = q.transpose(0, 1)[None]                     # [1, nq, T, hd]
            k_a = k.transpose(0, 1)[None]                     # [1, kvh, T, hd]
            v_a = v.transpose(0, 1)[None]
            att = F.scaled_dot_product_attention(
                q_a, k_a, v_a, attn_mask=attn_mask[None, None],
                enable_gqa=True,
            )[0]                                              # [nq, T, hd]
            att = att.transpose(0, 1).reshape(T, self.qd)
            h = r + lay["o"](att)
            r = h
            x = _rmsnorm(h, lay["post_ln"], mc.rms_norm_eps)
            gu = lay["gate_up"](x)
            g, u = gu.chunk(2, dim=-1)
            h = r + lay["down"](F.silu(g) * u)

        return _rmsnorm(h, self.P["final_norm"], mc.rms_norm_eps)

    # ---------------- decode step (graph body) ----------------

    @torch.inference_mode()
    def decode(self, n: int, tok_in, pos_in, seqlen, out_bufs, logits_buf=None,
               debug_cb=None):
        """Full decode step for slots [0:n]. Mutates tok_in/pos_in/seqlen in place.

        out_bufs: {"token": int64[n] buffer for sampled tokens}
        """
        mc = self.mc
        kvh, hd, bs = mc.num_key_value_heads, mc.head_dim, self.bs
        sl = slice(0, n)
        tok = tok_in[sl]
        pos = pos_in[sl]
        lens = seqlen[sl]

        bt = self.block_table[sl]
        idx = self._kv_flat_idx(bt, pos, bs)

        cos, sin = self._rope_cs(pos)
        h = F.embedding(tok, self.embed)

        for li, lay in enumerate(self.layers):
            k_flat_l = self.k_cache[li].view(-1, kvh * hd)
            v_flat_l = self.v_cache[li].view(-1, kvh * hd)
            r = h
            x = _rmsnorm(h, lay["in_ln"], mc.rms_norm_eps)
            qkv = lay["qkv"](x)
            q = qkv[:, : self.qd].view(n, mc.num_attention_heads, hd)
            k = qkv[:, self.qd: self.qd + self.kd].view(n, kvh, hd)
            v = qkv[:, self.qd + self.kd:].view(n, kvh, hd)
            q = _rmsnorm(q, lay["q_norm"], mc.rms_norm_eps)
            k = _rmsnorm(k, lay["k_norm"], mc.rms_norm_eps)
            q = self._apply_rope(q, cos, sin)
            k = self._apply_rope(k, cos, sin)
            k_flat_l.index_copy_(0, idx, k.reshape(n, kvh * hd))
            v_flat_l.index_copy_(0, idx, v.reshape(n, kvh * hd))

            att = torch.empty_like(q)
            paged_decode_attention(q, self.k_cache[li], self.v_cache[li],
                                   bt, lens, att)
            h = r + lay["o"](att.reshape(n, self.qd))
            r = h
            x = _rmsnorm(h, lay["post_ln"], mc.rms_norm_eps)
            gu = lay["gate_up"](x)
            g, u = gu.chunk(2, dim=-1)
            h = r + lay["down"](F.silu(g) * u)
            if debug_cb is not None:
                debug_cb(li, h, att)

        h = _rmsnorm(h, self.P["final_norm"], mc.rms_norm_eps)
        logits = self.P["lm"](h)                    # [n, vocab]
        if logits_buf is not None:
            logits_buf[:n].copy_(logits)
        sampled = torch.argmax(logits, dim=-1)      # [n] int64
        out_bufs["token"][:n].copy_(sampled)
        tok_in[sl].copy_(sampled)
        pos_in[sl] += 1
        seqlen[sl] += 1
