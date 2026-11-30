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
