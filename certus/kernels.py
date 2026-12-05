"""Triton kernels for Certus.

Single kernel: paged flash-decode attention. The block table lives on the
device and is mutated in place between CUDA-graph replays, so the graph
stays pointer-static while sequence lengths/positions change freely.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_decode_attn_kernel(
    Q, K, V, Out, BlockTable, CtxLens,
    stride_qb, stride_qh,
    stride_kb, stride_kt, stride_kh,
    stride_vb, stride_vt, stride_vh,
    stride_ob, stride_oh,
    stride_btb,
    SM_SCALE,
    NUM_Q_HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    HD: tl.constexpr,
    BS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    ctx = tl.load(CtxLens + b)

    g_offs = tl.arange(0, GROUPS)
    d_offs = tl.arange(0, HD)
    q_heads = kvh * GROUPS + g_offs

    q_ptrs = Q + b * stride_qb + q_heads[:, None] * stride_qh + d_offs[None, :]
    q = tl.load(q_ptrs)  # [GROUPS, HD] bf16

    m_i = tl.full([GROUPS], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([GROUPS], dtype=tl.float32)
    acc = tl.zeros([GROUPS, HD], dtype=tl.float32)

    n_blocks = tl.cdiv(ctx, BS)
    row_in_blk = tl.arange(0, BS)
    for blk in range(0, n_blocks):
        phys = tl.load(BlockTable + b * stride_btb + blk)
        offs_n = blk * BS + row_in_blk
        mask_n = offs_n < ctx

        k_ptrs = K + phys * stride_kb + row_in_blk[:, None] * stride_kt + kvh * stride_kh + d_offs[None, :]
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)  # [BS, HD]
        s = tl.dot(q, tl.trans(k)).to(tl.float32) * SM_SCALE  # [GROUPS, BS]
        s = tl.where(mask_n[None, :], s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = V + phys * stride_vb + row_in_blk[:, None] * stride_vt + kvh * stride_vh + d_offs[None, :]
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)  # [BS, HD]
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    acc = acc / tl.where(l_i == 0, 1.0, l_i)[:, None]
    o_ptrs = Out + b * stride_ob + q_heads[:, None] * stride_oh + d_offs[None, :]
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty))


# ---------------------------------------------------------------------------
# Fused per-layer pointwise kernels. Decode at n=1 on GB10 is kernel-LATENCY
# bound (~1200 tiny kernels/step), so every pointwise chain must be ONE launch.
# Numerics mirror the eager torch ops exactly: fp32 math, bf16 round at the
# same points torch rounds (after norm-cast, before weight-mul; silu before u-mul).
# ---------------------------------------------------------------------------

@triton.jit
def _add_rmsnorm_kernel(X, R, W, OUT, RES, n_cols, eps, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    base = row * n_cols
    x = tl.load(X + base + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R + base + cols, mask=mask, other=0.0).to(tl.float32)
    h = (x + r).to(RES.dtype.element_ty)   # eager: r + x produces a bf16 h
    h_used = h.to(tl.float32)              # ...and the norm reads that bf16 h
    tl.store(RES + base + cols, h, mask=mask)
    var = tl.sum(h_used * h_used, 0) / n_cols
    inv = tl.rsqrt(var + eps)
    hn = (h_used * inv).to(tl.bfloat16).to(tl.float32)      # torch: (xf*inv).to(dt)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + base + cols, (hn * w).to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _qk_norm_rope_kernel(Q, KIN, KCACHE, INV_FREQ, POS, IDX, QW, KW,
                         eps,
                         q_row_stride, k_row_stride, kc_row_stride,
                         NQ: tl.constexpr, NKV: tl.constexpr,
                         HD: tl.constexpr, HALF: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    offs = tl.arange(0, HD)
    if head < NQ:
        src = Q + row * q_row_stride + head * HD
        dst = src
        w_ptr = QW
    else:
        idx = tl.load(IDX + row)
        src = KIN + row * k_row_stride + (head - NQ) * HD
        dst = KCACHE + idx * kc_row_stride + (head - NQ) * HD
        w_ptr = KW

    x = tl.load(src + offs).to(tl.float32)
    var = tl.sum(x * x, 0) / HD
    inv = tl.rsqrt(var + eps)
    xn = (x * inv).to(tl.bfloat16).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    xn = (xn * w).to(tl.bfloat16).to(tl.float32)

    # rope: partner dim mirrored across the halves, cos/sin at offs % HALF
    part = tl.where(offs < HALF, offs + HALF, offs - HALF)
    xp = tl.load(src + part).to(tl.float32)
    wp = tl.load(w_ptr + part).to(tl.float32)
    xn_part = ((xp * inv).to(tl.bfloat16).to(tl.float32) * wp).to(tl.bfloat16).to(tl.float32)

    pos = tl.load(POS + row).to(tl.float32)
    invf = tl.load(INV_FREQ + offs % HALF)
    ang = pos * invf
    c = tl.cos(ang)
    s = tl.sin(ang)
    sign = tl.where(offs < HALF, -1.0, 1.0)
    out = xn * c + sign * xn_part * s
    tl.store(dst + offs, out.to(tl.bfloat16))


@triton.jit
def _silu_mul_kernel(GU, OUT, inter, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < inter
    g = tl.load(GU + row * 2 * inter + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU + row * 2 * inter + inter + offs, mask=mask, other=0.0).to(tl.float32)
    sil = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)  # torch silu rounds bf16
    tl.store(OUT + row * inter + offs, (sil * u).to(OUT.dtype.element_ty), mask=mask)


def add_rmsnorm(x: torch.Tensor, res: torch.Tensor, w: torch.Tensor,
                eps: float) -> torch.Tensor:
    rows, n_cols = x.shape
    out = torch.empty_like(x)
    _add_rmsnorm_kernel[(rows,)](x, res, w, out, res, n_cols, eps,
                                 BLOCK_N=triton.next_power_of_2(n_cols),
                                 num_warps=8 if n_cols >= 2048 else 4)
    return out


def qk_norm_rope(q, k, k_cache_flat, qw, kw, inv_freq, pos, idx, eps,
                 kv_cache_row_stride):
    """q: view [n, NQ, HD] (row stride = qkv row stride); k: [n, NKV, HD].
    Norms+ropes q in place; norms+ropes k and writes it straight into
    k_cache_flat rows given by idx (skips the dead k buffer entirely)."""
    n, nq, hd = q.shape
    nkv = k.shape[1]
    _qk_norm_rope_kernel[(n, nq + nkv)](
        q, k, k_cache_flat, inv_freq, pos, idx, qw, kw, eps,
        q.stride(0), k.stride(0), kv_cache_row_stride,
        NQ=nq, NKV=nkv, HD=hd, HALF=hd // 2, num_warps=1)


def silu_mul(gu: torch.Tensor, inter: int) -> torch.Tensor:
    rows = gu.shape[0]
    out = torch.empty((rows, inter), dtype=gu.dtype, device=gu.device)
    _silu_mul_kernel[(rows,)](gu, out, inter,
                              BLOCK_N=triton.next_power_of_2(inter),
                              num_warps=8)
    return out


def paged_decode_attention(
    q: torch.Tensor,        # [B, num_q_heads, HD] bf16 (contiguous heads dim)
    k_cache: torch.Tensor,  # [num_blocks, BS, num_kv_heads, HD]
    v_cache: torch.Tensor,  # same layout
    block_table: torch.Tensor,  # [max_seqs, max_blocks] int32, device
    ctx_lens: torch.Tensor,     # [max_seqs] int32, device
    out: torch.Tensor,          # [B, num_q_heads, HD] bf16 out buffer
) -> None:
    b, num_q_heads, hd = q.shape
    _, bs, num_kv_heads, _ = k_cache.shape
    groups = num_q_heads // num_kv_heads
    assert groups * num_kv_heads == num_q_heads
    block_n = 64 if bs >= 64 else bs
    grid = (b, num_kv_heads)
    _paged_decode_attn_kernel[grid](
        q, k_cache, v_cache, out, block_table, ctx_lens,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        out.stride(0), out.stride(1),
        block_table.stride(0),
        hd ** -0.5,
        NUM_Q_HEADS=num_q_heads, GROUPS=groups, HD=hd, BS=bs, BLOCK_N=block_n,
        num_warps=4, num_stages=1,
    )
