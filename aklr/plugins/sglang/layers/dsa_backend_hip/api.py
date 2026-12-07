# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.dsa_backend_hip.contract import DSA_SPARSE_MLA_FP8_DS_PREFILL, KV_ROW_BYTES

__all__ = ["dsa_sparse_mla_fp8_ds_prefill"]

_LOGGER = logging.getLogger(__name__)
# the token counts each outcome of the route was logged at: a server's prefill steps take any token count, so an
# outcome is logged at its first _SIZES_LOGGED of them
_LOGGED: dict[tuple[str, str], set[int]] = {}
_SIZES_LOGGED = 8
# whether the pool's scales are powers of two, by the process_model_config it was read from (a server has one)
_POWER_OF_TWO_SCALES: dict[object, bool] = {}
_NOT_POWER_OF_TWO = "the pool's scales are not powers of two: sglang rounds them so for Kimi-K3.1 alone"


@api(DSA_SPARSE_MLA_FP8_DS_PREFILL)
def dsa_sparse_mla_fp8_ds_prefill(q, kv_cache, indices, sm_scale=192**-0.5, output=None, lse=None): ...


def _query(q_nope, q_rope):
    """The one dense [tokens, heads, 576] query q_nope and q_rope are views of, as sglang slices them where it
    fuses the RoPE with the KV write (no decode context parallelism); None for any other pair."""
    tokens, heads, _ = q_nope.shape
    whole = (heads * 576, 576, 1)
    if (
        q_nope.stride() != whole
        or q_rope.stride() != whole
        or q_rope.untyped_storage().data_ptr() != q_nope.untyped_storage().data_ptr()
        or q_rope.data_ptr() != q_nope.data_ptr() + 512 * q_nope.element_size()
    ):
        return None
    return q_nope.as_strided((tokens, heads, 576), whole)


def _scales_are_powers_of_two():
    """Whether this server's fp8_ds_mla pool holds power-of-two scales, as the kernel needs (its QK takes a scale's
    exponent alone, so a mantissa would be dropped). sglang rounds them so (kv_scale_ue8m0, set from is_kimi_k31 in
    kv_cache_configurator.py) for Kimi-K3.1 alone: another model's pool on the same build keeps amax / 448 as it is.
    Before sglang has published its configuration there is no verdict yet, and the call stays on sglang."""
    try:
        from sglang.srt.configs.model_config import is_kimi_k31
        from sglang.srt.runtime_context import process_model_config
    except ImportError:
        return False
    verdict = _POWER_OF_TWO_SCALES.get(process_model_config)
    if verdict is None:
        try:
            verdict = bool(is_kimi_k31(process_model_config().hf_config))
        except (RuntimeError, ValueError):
            return False
        _POWER_OF_TWO_SCALES[process_model_config] = verdict
    return verdict


def _log(does, what, q_nope, q_rope, kv, indices, d_v):
    """One WARNING line for an outcome of the route (it serves, or stands aside for a reason) at a token count,
    with the call's operands: without it a server's log does not say which kernel its prefill ran."""
    tokens = q_nope.shape[0]
    sizes = _LOGGED.setdefault((does, what), set())
    if tokens in sizes or len(sizes) >= _SIZES_LOGGED:
        return
    sizes.add(tokens)
    operands = [
        f"{name} {str(tensor.dtype).removeprefix('torch.')} {list(tensor.shape)} strides {list(tensor.stride())}"
        for name, tensor in (("q_nope", q_nope), ("q_rope", q_rope), ("kv", kv), ("indices", indices))
    ]
    operands.append(f"d_v {d_v}")
    if len(sizes) == _SIZES_LOGGED:
        operands[-1] += "; its further token counts are not logged"
    _LOGGER.warning(
        "aklr dsa_sparse_mla_fp8_ds_prefill %s at %d tokens: %s (%s)", does, tokens, what, ", ".join(operands)
    )


# sglang's own gfx950 kernel (python/sglang/kernels/jit/csrc/attention/sparse_mla_prefill_gfx950.cuh);
# triton_sparse_mla_fwd imports it at each call, once supports_sparse_mla_prefill_gfx950 holds
@sglang_route(
    "sglang.kernels.ops.attention.dsa.sparse_mla_prefill_gfx950.sparse_mla_prefill_gfx950",
    versions=("0.5.24.dev809",),
)
def _sparse_mla_prefill_gfx950(q_nope, q_rope, kv, indices, sm_scale, d_v=512, return_lse=False, stages=2):
    """One op call on what the target's own wrapper hands its kernel: the query as one [tokens, heads, 576], the
    pool as [slots, 656] bytes, the indices as [tokens, topk] int32; ([1, tokens, heads, 512] bf16[, lse]) as
    the target returns them. sglang calls it only where supports_sparse_mla_prefill_gfx950 holds (656-byte rows,
    bf16 q, at most 16 heads), with q_nope and q_rope in either of two forms, which its kernel reads by their
    strides: the views of one query (see _query), taken in place; or, under decode context parallelism
    (forward_absorb_rocm_core without the fused RoPE), the absorb's [heads, tokens, 512] output transposed and
    a q_rope of its own, which the op takes copied into one query. Indices that are not dense int32 are made so,
    as the target's wrapper makes them. The copies are made once the op has said it takes the call. The
    pipeline depth (stages) is the target's own choice, not the op's. A pool whose scales are not powers of two (a
    model other than Kimi-K3.1 on this build) stays on sglang. Each outcome is logged (see _log)."""
    said = (q_nope, q_rope, kv, indices, d_v)
    if not _scales_are_powers_of_two():
        _log("stands aside", _NOT_POWER_OF_TWO, *said)
        return FallbackReason.OUT_OF_CONTRACT
    tokens, heads = q_nope.shape[:2]
    if (
        d_v != 512
        or q_nope.dtype != q_rope.dtype
        or q_nope.shape != (tokens, heads, 512)
        or q_rope.shape != (tokens, heads, 64)
    ):
        _log("stands aside", FallbackReason.OUT_OF_CONTRACT.value, *said)
        return FallbackReason.OUT_OF_CONTRACT
    q = _query(q_nope, q_rope)
    rows = indices.squeeze(1) if indices.dim() == 3 else indices
    dense_rows = rows.dtype == torch.int32 and rows.is_contiguous()
    arguments = {
        "q": q_nope.new_empty((tokens, heads, 576)) if q is None else q,
        "kv_cache": kv.view(torch.uint8).reshape(kv.shape[0], KV_ROW_BYTES),
        "indices": rows if dense_rows else rows.new_empty(rows.shape, dtype=torch.int32),
        "sm_scale": float(sm_scale),
    }
    if q is None or not dense_rows:
        reason = dsa_sparse_mla_fp8_ds_prefill.fallback_reason(**arguments)
        if reason is not None:
            _log("stands aside", reason.value, *said)
            return reason
        if q is None:
            # two copies, not a torch.cat: of an input that is not dense, cat places each value by divisions
            arguments["q"][..., :512] = q_nope
            arguments["q"][..., 512:] = q_rope
        if not dense_rows:
            arguments["indices"].copy_(rows)
    result = dsa_sparse_mla_fp8_ds_prefill(**arguments)
    if isinstance(result, FallbackReason):
        _log("stands aside", result.value, *said)
        return result
    _log("serves", "q copied into one tensor" if q is None else "q in place", *said)
    output, token_lse = result
    return (output.unsqueeze(0), token_lse) if return_lse else output.unsqueeze(0)
