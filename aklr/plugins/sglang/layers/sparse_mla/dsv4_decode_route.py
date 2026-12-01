# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Route: DeepSeek-V4.1's sparse decode as one launch where that is faster.

sglang's aiter_sparse_decode_fwd runs aiter's gluon pa_decode_sparse with skip_reduce and then, for split-K, its
own reduce with the inverse RoPE folded in, or, with one split, a standalone inverse-RoPE launch. aiter's driver
applies the inverse RoPE in its own epilogue. Measured on MI355X at DSv4.1's decode shapes (work_r7/attn):

  - at most two key tiles (the SWA layers and the SWA + c128 layers at 8k): one split with aiter's epilogue,
    bitwise sglang's result, 1.2-1.3x;
  - the SWA + c4 top-k layers and the DSpark draft: the split count that measured fastest at the row count, or
    sglang's own path where that was fastest (bf16-rounding-level differences from sglang's fp32 partials).

AKLR_DSV4_SPARSE_DECODE=0 turns it off; =bitwise keeps only the bitwise case."""

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers import switch

ENV_SPARSE_DECODE = "AKLR_DSV4_SPARSE_DECODE"
# the model's inverse-RoPE frequencies, a buffer that outlives every step, by the address it keeps
_COS_SIN: dict[int, object] = {}
_BLOCK_K = 64


def _splits_topk(heads: int, n: int) -> int | None:
    """Split count for the layers with 512 extra keys (SWA + ratio-4 top-k, and SWA + ratio-128, whose list
    is as wide and mostly -1), None for sglang's own path. Past 256 rows sglang's own split count changes
    and its path slows by a third: one launch stays ahead to 384 rows, the widest verify batch measured."""
    if heads == 32:
        if 13 <= n <= 64:
            return 4
        if 65 <= n <= 128:
            return 2
        if 129 <= n <= 384:
            return 1
    elif heads == 16:
        if 80 <= n <= 128:
            return 4
        if 129 <= n <= 384:
            return 2
    return None


def _cos_sin(freqs_real):
    import torch

    key = freqs_real.data_ptr()
    table = _COS_SIN.get(key)
    if table is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        f = freqs_real.view(freqs_real.shape[0], -1, 2).float()
        table = _COS_SIN[key] = torch.cat([f[..., 0], f[..., 1]], dim=-1).contiguous()
    return table


@sglang_route("sglang.srt.layers.attention.hip_flash_mla.aiter_sparse_decode_fwd", versions=("0.5.23",))
def _aiter_sparse_decode_fwd(
    q,
    k_cache,
    indices,
    attn_sink,
    softmax_scale,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    inv_rope=None,
    topk_length=None,
    extra_topk_length=None,
    **_,
):
    import torch
    from aiter.ops.triton.attention.pa_decode_sparse import pa_decode_sparse
    from sglang.srt.layers.attention import hip_flash_mla as hfm

    mode = switch(ENV_SPARSE_DECODE, "0", "1", "bitwise")
    if mode == "0" or k_cache.dim() != 4 or k_cache.shape[2] != 1 or k_cache.shape[-1] != 584:
        return FallbackReason.OUT_OF_CONTRACT
    b, s, heads, d = q.shape
    n = b * s
    if n >= hfm._AITER_SPARSE_SINGLE_SPLIT_MIN_TOKENS or hfm.hip_attn_kv_splits() > 0:
        return FallbackReason.OUT_OF_CONTRACT
    if q.dtype != torch.bfloat16 or indices.dtype != torch.int32 or not indices.is_contiguous():
        return FallbackReason.OUT_OF_CONTRACT
    main_keys = indices.shape[-1]
    extra_keys = extra_indices_in_kvcache.shape[-1] if extra_k_cache is not None else 0
    tiles = max(-(-main_keys // _BLOCK_K), -(-extra_keys // _BLOCK_K))
    if inv_rope is not None and tiles <= 2:
        splits = 1
    elif mode == "bitwise":
        return FallbackReason.OUT_OF_CONTRACT
    elif inv_rope is not None and extra_keys == 512:
        splits = _splits_topk(heads, n)
    elif inv_rope is None and extra_k_cache is None and heads == 64 and 17 <= n <= 64:
        splits = 1
    else:
        splits = None
    if splits is None:
        return FallbackReason.NO_WORKLOAD
    kwargs = {}
    if extra_k_cache is not None:
        if (
            extra_k_cache.dim() != 4
            or extra_k_cache.shape[2] != 1
            or extra_indices_in_kvcache.dtype != torch.int32
        ):
            return FallbackReason.OUT_OF_CONTRACT
        kwargs.update(
            extra_cache=extra_k_cache.view(torch.uint8).squeeze(2),
            extra_indices=extra_indices_in_kvcache.reshape(-1),
            extra_indptr=hfm._uniform_indptr(n, extra_keys, str(q.device)),
        )
    if inv_rope is not None:
        table = _cos_sin(inv_rope[0])
        if table is None:
            return FallbackReason.NOT_WARMED
        kwargs.update(inv_rope_positions=inv_rope[1].reshape(-1)[:n], inv_rope_cos_sin_cache=table)
    out = pa_decode_sparse(
        q.reshape(n, heads, d),
        k_cache.view(torch.uint8).squeeze(2),
        indices.reshape(-1),
        hfm._uniform_indptr(n, main_keys, str(q.device)),
        attn_sink,
        softmax_scale,
        kv_splits=splits,
        **kwargs,
    )
    return out.view(b, s, heads, d), None
