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

With 64 heads (DP attention) and a compressed list (the SWA + ratio-4 top-k layers), the call is first offered
to dsv4_sparse_decode@1.0, whose kernel serves the decode row counts its schemas list (a per-row-count split,
heads-per-program and combine plan); a call it does not serve continues as above. sglang hands both pools over as
the fp8 view of its uint8 pages (kv_cache_dtype fp8_e4m3): the op gets them as uint8, the same bytes. Under
AKLR_TRACE a call the route cannot offer the op is traced as the op's out_of_contract, with the missed guard named
once per process.

AKLR_DSV4_SPARSE_DECODE=0 turns it off; =bitwise keeps only the bitwise case."""

from __future__ import annotations

import logging

from aklr.core.runtime.dispatch import FallbackReason, trace
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers import switch

ENV_SPARSE_DECODE = "AKLR_DSV4_SPARSE_DECODE"
# the model's inverse-RoPE frequencies, a buffer that outlives every step, by the address it keeps
_COS_SIN: dict[int, object] = {}
_BLOCK_K = 64
_LOGGER = logging.getLogger(__name__)
# the op guards whose miss AKLR_TRACE already named in this process
_GUARDS_TRACED: set[str] = set()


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


def _op_guard(q, k_cache, indices, extra_k_cache, extra_indices) -> str | None:
    """The first of dsv4_sparse_decode@1.0's call conditions this call misses, None if it meets them all. The
    pools may come as sglang's fp8 view of its uint8 pages (kv_cache_dtype fp8_e4m3): any 1-byte dtype."""
    import torch

    if q.dtype != torch.bfloat16:
        return "q not bf16"
    if not q.is_contiguous():
        return "q not contiguous"
    if k_cache.element_size() != 1:
        return "k_cache not 1-byte"
    if extra_k_cache.dim() != 4 or extra_k_cache.shape[2] != 1 or extra_k_cache.shape[-1] != 584:
        return "extra_k_cache not (pages, page_size, 1, 584)"
    if extra_k_cache.element_size() != 1:
        return "extra_k_cache not 1-byte"
    if extra_indices is None:
        return "no extra_indices"
    if indices.dtype != torch.int32 or not indices.is_contiguous():
        return "indices not contiguous int32"
    if extra_indices.dtype != torch.int32 or not extra_indices.is_contiguous():
        return "extra_indices not contiguous int32"
    return None


def _trace_guard(guard, q, k_cache, indices, extra_k_cache, extra_indices) -> None:
    """Under AKLR_TRACE, the op's fallback as the op layer names it, and once per guard the guard with the
    call's tensors."""
    tracer = trace()
    if tracer is None:
        return
    if tracer.is_op:
        from aklr.plugins.sglang.layers.sparse_mla.contract import DSV4_SPARSE_DECODE

        tracer.op(DSV4_SPARSE_DECODE, None, FallbackReason.OUT_OF_CONTRACT)
    if guard in _GUARDS_TRACED:
        return
    _GUARDS_TRACED.add(guard)
    tensors = {
        "q": q,
        "k_cache": k_cache,
        "indices": indices,
        "extra_k_cache": extra_k_cache,
        "extra_indices": extra_indices,
    }
    _LOGGER.warning(
        "[aklr route] dsv4_decode_route: dsv4_sparse_decode@1.0 not called: %s (%s)",
        guard,
        "; ".join(
            f"{name} -" if t is None else f"{name} {tuple(t.shape)} {t.dtype} stride {t.stride()}"
            for name, t in tensors.items()
        ),
    )


def _sparse_decode_op(q, k_cache, indices, attn_sink, softmax_scale, extra_k_cache, extra_indices, inv_rope):
    """The call as one dsv4_sparse_decode@1.0 call, [n, heads, 512]; a FallbackReason where the op does not
    take it (the op's dispatch then names Points it has no schema for; a guard missed here is traced as
    out_of_contract with no Point)."""
    import torch

    from aklr.plugins.sglang.layers.sparse_mla.api import dsv4_sparse_decode

    guard = _op_guard(q, k_cache, indices, extra_k_cache, extra_indices)
    if guard is not None:
        _trace_guard(guard, q, k_cache, indices, extra_k_cache, extra_indices)
        return FallbackReason.OUT_OF_CONTRACT
    b, s, heads, d = q.shape
    n = b * s
    rope = {}
    if inv_rope is not None:
        rope = {"freqs": inv_rope[0], "positions": inv_rope[1].reshape(-1)[:n]}
    return dsv4_sparse_decode(
        q=q.view(n, heads, d),
        kv_cache=k_cache.view(torch.uint8),
        indices=indices.view(n, -1),
        extra_kv_cache=extra_k_cache.view(torch.uint8),
        extra_indices=extra_indices.view(n, -1),
        attn_sink=attn_sink,
        sm_scale=softmax_scale,
        **rope,
        kv_cache_layout="padded_pages",
    )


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
    if mode == "1" and extra_k_cache is not None:
        out = _sparse_decode_op(
            q, k_cache, indices, attn_sink, softmax_scale, extra_k_cache, extra_indices_in_kvcache, inv_rope
        )
        if not isinstance(out, FallbackReason):
            return out.view(b, s, heads, d), None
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
