###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright contributors to the vLLM project
#
# Adapted from vLLM (https://github.com/vllm-project/vllm)
# Source: vllm/models/minimax_m3/amd/ops/sparse_attn.py and the scale handling of
# vllm/models/minimax_m3/common/ops/sparse_attn.py (_kv_scale_args), vLLM 0.34.0
# Modified by Advanced Micro Devices, Inc. for the AKLR project.
# Modified for aklr/plugins/vllm/models/minimax_m3/sparse_attn: the prefill kernel as is, its launcher
# with gfx950's launch configuration fixed (SUB_K 64, one warp, MFMA 16x16, kpack 2, one stage)
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of AKLR (see LICENSE).
###############################################################################

"""vLLM's block-sparse GQA prefill kernel for MiniMax-M3 on ROCm, for the baseline to run without vLLM."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["minimax_m3_sparse_attn"]

SPARSE_BLOCK_SIZE = 128
_FP8_DTYPES = (
    torch.float8_e4m3fn,
    torch.float8_e4m3fnuz,
    torch.float8_e5m2,
    torch.float8_e5m2fnuz,
)
_KV_SCALE_NONE = 0
_KV_SCALE_SCALAR = 1
_KV_SCALE_PER_TOKEN_HEAD = 2
# gfx950's: SPARSE_BLOCK_SIZE // 2 and _sparse_attn_prefill_kwargs() on MI3xx
_SPARSE_ATTN_SUB_K = SPARSE_BLOCK_SIZE // 2
_SPARSE_ATTN_PREFILL_KWARGS = {"num_warps": 1, "matrix_instr_nonkdim": 16, "kpack": 2, "num_stages": 1}


def _kv_scale_args(
    output: torch.Tensor,
    num_kv_heads: int,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int, int]:
    if k_scale is None and v_scale is None:
        return output, output, 0, 0, 0, 0, _KV_SCALE_NONE
    if k_scale is None or v_scale is None:
        raise ValueError("k_scale and v_scale must be both provided or both None")
    if k_scale.device != output.device or v_scale.device != output.device:
        raise ValueError("k_scale and v_scale must be on the same device as output")
    if k_scale.numel() == 1 and v_scale.numel() == 1:
        return k_scale, v_scale, 0, 0, 0, 0, _KV_SCALE_SCALAR
    if k_scale.dim() == 2 and v_scale.dim() == 2:
        if k_scale.shape[0] != num_kv_heads or v_scale.shape[0] != num_kv_heads:
            raise ValueError(f"per-token/head KV scales must have shape [{num_kv_heads}, max_kv_tokens]")
        if k_scale.shape != v_scale.shape:
            raise ValueError("k_scale and v_scale must have matching shapes")
        return (
            k_scale,
            v_scale,
            k_scale.stride(0),
            k_scale.stride(1),
            v_scale.stride(0),
            v_scale.stride(1),
            _KV_SCALE_PER_TOKEN_HEAD,
        )
    raise ValueError(
        "MiniMax-M3 sparse attention supports scalar KV scales or "
        "[num_kv_heads, max_kv_tokens] per-token/head scales"
    )


@triton.heuristics(
    {
        "BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"]),
        "BLOCK_SIZE_H": lambda args: triton.next_power_of_2(args["gqa_group_size"]),
        "BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["max_topk"]),
        "BLOCK_SIZE_QH": lambda args: args["BLOCK_SIZE_Q"] * triton.next_power_of_2(args["gqa_group_size"]),
    }
)
@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def _gqa_sparse_fwd_kernel(
    q_ptr,  # [total_q, num_heads, head_dim]
    kv_cache_ptr,  # main cache: [num_blocks, num_kv_heads, 128, 2*head_dim]
    k_scale_ptr,
    v_scale_ptr,
    t_ptr,  # topk_idx: [num_kv_heads, total_q, topk]
    o_ptr,  # [total_q, num_heads, head_dim]
    block_table_ptr,  # [num_reqs, max_blocks]
    cu_seqlens_q,
    cu_seqblocks_q,
    seq_lens,
    prefix_lens,
    num_kv_heads,
    gqa_group_size,
    head_dim,
    max_topk,
    num_q_loop,
    sm_scale,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_kv_blk,
    stride_kv_h,
    stride_kv_pos,
    stride_kv_d,
    stride_ks_h,
    stride_ks_t,
    stride_vs_h,
    stride_vs_t,
    stride_th,
    stride_tn,
    stride_tk,
    stride_on,
    stride_oh,
    stride_od,
    stride_bt_b,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,  # == SPARSE_BLOCK_SIZE (128)
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_QH: tl.constexpr,
    USE_FP8: tl.constexpr,  # fp8 KV cache: dequantize K/V to q.dtype on load
    KV_SCALE_MODE: tl.constexpr,  # 0: none, 1: scalar, 2: [kv_head, token]
    SUB_K: tl.constexpr,  # CDNA only: KV sub-tile width (see _IS_MI3XX)
):
    sm_scale_log2e = sm_scale * 1.4426950409
    pid_q = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_h = pid_kh * gqa_group_size
    q_start = tl.load(cu_seqlens_q + pid_b)
    q_len = tl.load(cu_seqlens_q + pid_b + 1) - q_start
    q_block_start = tl.load(cu_seqblocks_q + pid_b)
    q_block_len = tl.load(cu_seqblocks_q + pid_b + 1) - q_block_start
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)
    if pid_q * num_q_loop >= q_block_len:
        return
    real_q_loop = min(num_q_loop, q_block_len - pid_q * num_q_loop)
    bt_row = block_table_ptr + pid_b * stride_bt_b
    off_d = tl.arange(0, BLOCK_SIZE_D)
    d_mask = off_d < head_dim
    for j in range(real_q_loop):
        pid_q_j = pid_q * num_q_loop + j
        t_ptr_j = t_ptr + (q_block_start + pid_q_j) * stride_tn + pid_kh * stride_th
        off_t = tl.arange(0, BLOCK_SIZE_T)
        topk_idx = tl.load(t_ptr_j + off_t * stride_tk, mask=off_t < max_topk, other=-1)
        real_topk = tl.sum((topk_idx >= 0).to(tl.int32), axis=0)
        q_desc = tl.make_tensor_descriptor(
            base=q_ptr + q_start * stride_qn + pid_h * stride_qh,
            shape=[q_len, gqa_group_size, head_dim],
            strides=[stride_qn, stride_qh, stride_qd],
            block_shape=[BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_D],
            padding_option="zero",
        )

        q = q_desc.load([pid_q_j * BLOCK_SIZE_Q, 0, 0])
        m_i = tl.full((BLOCK_SIZE_QH,), float("-inf"), dtype=tl.float32)
        lse_i = tl.full((BLOCK_SIZE_QH,), float("-inf"), dtype=tl.float32)
        acc_o = tl.zeros((BLOCK_SIZE_QH, BLOCK_SIZE_D), dtype=tl.float32)
        q = tl.reshape(q, BLOCK_SIZE_QH, BLOCK_SIZE_D)

        # CDNA: process each 128-token KV block in SUB_K-token sub-tiles so
        # each QK/PV MFMA is right-sized. Numerically equivalent to the dense
        # path below (flash-softmax reassociation).
        NUM_SUB: tl.constexpr = BLOCK_SIZE_K // SUB_K
        for _ in tl.range(real_topk):
            blk = tl.load(t_ptr_j).to(tl.int32)
            t_ptr_j = t_ptr_j + stride_tk
            c = blk * BLOCK_SIZE_K
            page = tl.load(bt_row + blk).to(tl.int64)
            kv_base = kv_cache_ptr + page * stride_kv_blk + pid_kh * stride_kv_h
            for sub_i in range(NUM_SUB):
                off_sub = tl.arange(0, SUB_K) + sub_i * SUB_K
                pos_sub = c + off_sub
                pos_mask_sub = pos_sub < seq_len
                k_sub = tl.load(
                    kv_base + off_sub[None, :] * stride_kv_pos + off_d[:, None] * stride_kv_d,
                    mask=d_mask[:, None] & pos_mask_sub[None, :],
                    other=0.0,
                )
                if USE_FP8:
                    k_sub = k_sub.to(q.dtype)
                    if KV_SCALE_MODE == 1:
                        k_sub = (k_sub * tl.load(k_scale_ptr)).to(q.dtype)
                    elif KV_SCALE_MODE == 2:
                        k_scale = tl.load(
                            k_scale_ptr
                            + pid_kh * stride_ks_h
                            + (page * BLOCK_SIZE_K + off_sub) * stride_ks_t,
                            mask=pos_mask_sub,
                            other=1.0,
                        )
                        k_sub = (k_sub * k_scale[None, :]).to(q.dtype)
                off_q_sub = (
                    tl.arange(0, BLOCK_SIZE_Q)[:, None]
                    + pid_q_j * BLOCK_SIZE_Q
                    + prefix_len
                    - off_sub[None, :]
                )
                qk_sub = tl.zeros((BLOCK_SIZE_Q, BLOCK_SIZE_H, SUB_K), dtype=tl.float32)
                # causal: q_abs_pos - k_off >= block_start (c)
                qk_sub += tl.where(off_q_sub[:, None, :] >= c, 0, float("-inf"))
                qk_sub = tl.reshape(qk_sub, BLOCK_SIZE_QH, SUB_K)
                qk_sub += tl.dot(q, k_sub) * sm_scale_log2e
                qk_sub += tl.where(pos_mask_sub[None, :], 0, float("-inf"))
                m_ij = tl.maximum(m_i, tl.max(qk_sub, axis=1))
                p_sub = tl.exp2(qk_sub - m_ij[:, None])
                l_ij = tl.sum(p_sub, axis=1)
                acc_o = acc_o * tl.exp2(m_i - m_ij)[:, None]
                v_sub = tl.load(
                    kv_base + off_sub[:, None] * stride_kv_pos + (head_dim + off_d[None, :]) * stride_kv_d,
                    mask=pos_mask_sub[:, None] & d_mask[None, :],
                    other=0.0,
                )
                if USE_FP8:
                    v_sub = v_sub.to(q.dtype)
                    if KV_SCALE_MODE == 1:
                        v_sub = (v_sub * tl.load(v_scale_ptr)).to(q.dtype)
                    elif KV_SCALE_MODE == 2:
                        v_scale = tl.load(
                            v_scale_ptr
                            + pid_kh * stride_vs_h
                            + (page * BLOCK_SIZE_K + off_sub) * stride_vs_t,
                            mask=pos_mask_sub,
                            other=1.0,
                        )
                        v_sub = (v_sub * v_scale[:, None]).to(q.dtype)
                acc_o += tl.dot(p_sub.to(v_sub.dtype), v_sub)
                m_i = m_ij
                lse_i = m_ij + tl.log2(tl.exp2(lse_i - m_ij) + l_ij)
        acc_o = acc_o * tl.exp2(m_i - lse_i)[:, None]
        acc_o = tl.reshape(acc_o, BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_D)
        o_desc = tl.make_tensor_descriptor(
            base=o_ptr + q_start * stride_on + pid_h * stride_oh,
            shape=[q_len, gqa_group_size, head_dim],
            strides=[stride_on, stride_oh, stride_od],
            block_shape=[BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_D],
        )

        o_desc.store(
            offsets=[pid_q_j * BLOCK_SIZE_Q, 0, 0],
            value=acc_o.to(o_ptr.dtype.element_ty),
        )


@torch.no_grad()
def minimax_m3_sparse_attn(
    q: torch.Tensor,  # [total_q, num_heads, head_dim]
    kv_cache: torch.Tensor,  # [num_blocks, num_kv_heads, 128, 2*head_dim]
    topk_idx: torch.Tensor,  # [num_kv_heads, total_q, topk]
    block_table: torch.Tensor,  # [batch, max_blocks]
    cu_seqlens_q: torch.Tensor,  # [batch+1] int32
    seq_lens: torch.Tensor,  # [batch] int32
    prefix_lens: torch.Tensor,  # [batch] int32
    max_query_len: int,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,  # [total_q, num_heads, head_dim]
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> None:
    """GQA block-sparse attention over the selected blocks. block_size_q == 1."""
    total_q, num_heads, head_dim = q.shape
    batch = cu_seqlens_q.shape[0] - 1
    topk = topk_idx.shape[-1]
    gqa_group_size = num_heads // num_kv_heads
    use_fp8 = kv_cache.dtype in _FP8_DTYPES
    (
        k_scale_arg,
        v_scale_arg,
        stride_ks_h,
        stride_ks_t,
        stride_vs_h,
        stride_vs_t,
        kv_scale_mode,
    ) = (
        _kv_scale_args(output, num_kv_heads, k_scale, v_scale)
        if use_fp8
        else (
            output,
            output,
            0,
            0,
            0,
            0,
            _KV_SCALE_NONE,
        )
    )
    grid = (max_query_len, num_kv_heads, batch)
    _gqa_sparse_fwd_kernel[grid](
        q,
        kv_cache,
        k_scale_arg,
        v_scale_arg,
        topk_idx,
        output,
        block_table,
        cu_seqlens_q,
        cu_seqlens_q,  # cu_seqblocks_q == cu_seqlens_q when block_size_q == 1
        seq_lens,
        prefix_lens,
        num_kv_heads,
        gqa_group_size,
        head_dim,
        topk,
        1,  # num_q_loop
        sm_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        kv_cache.stride(3),
        stride_ks_h,
        stride_ks_t,
        stride_vs_h,
        stride_vs_t,
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_idx.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        block_table.stride(0),
        BLOCK_SIZE_Q=1,
        BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
        USE_FP8=use_fp8,
        KV_SCALE_MODE=kv_scale_mode,
        SUB_K=_SPARSE_ATTN_SUB_K,
        **_SPARSE_ATTN_PREFILL_KWARGS,
    )
