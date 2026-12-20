# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import math
import weakref

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.dsa_backend_hip.contract import DSA_SPARSE_MLA_FP8_DS_PREFILL, KV_ROW_BYTES

__all__ = ["dsa_sparse_mla_fp8_ds_prefill"]

# whether the pool's scales are powers of two, by the process_model_config it was read from (a server has one); an
# entry goes with its key
_POWER_OF_TWO_SCALES: weakref.WeakKeyDictionary[object, bool] = weakref.WeakKeyDictionary()
# whether the loaded model keeps them at most 2**7, by the same key (see _load_weights)
_SCALES_UNDER_CEILING: weakref.WeakKeyDictionary[object, bool] = weakref.WeakKeyDictionary()
# the latent size up to which sglang's ue8m0 writer, 2**ceil(log2(amax / 448)), makes a scale of at most 2**7: the
# kernel clamps a larger one (P * scale is fp16)
_LATENT_LIMIT = 448 * 2**7


@api(DSA_SPARSE_MLA_FP8_DS_PREFILL)
def dsa_sparse_mla_fp8_ds_prefill(
    q, kv_nope, kv_scales, kv_rope, indices, sm_scale=192**-0.5, storage="row_major", output=None, lse=None
): ...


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


def _kimi_k31():
    """Whether the server's model is Kimi-K3.1, the one model whose pool sglang writes with power-of-two scales
    (kv_scale_ue8m0, set from is_kimi_k31 in kv_cache_configurator.py), another model's pool on the same build
    keeping amax / 448 as it is; None before sglang has published its configuration."""
    from sglang.srt.configs.model_config import is_kimi_k31
    from sglang.srt.runtime_context import process_model_config

    try:
        return bool(is_kimi_k31(process_model_config().hf_config))
    except (RuntimeError, ValueError):
        return None


def _scales_fit():
    """Whether this server's fp8_ds_mla pool holds scales the kernel takes: powers of two (its QK takes a scale's
    exponent alone, so a mantissa would be dropped), as sglang rounds them for Kimi-K3.1 alone (_kimi_k31); and at
    most 2**7, as _load_weights finds from the model's weights. Before sglang has published its configuration, or
    for a model its loader did not load through load_weights, there is no verdict yet, and the call stays on
    sglang."""
    from sglang.srt.runtime_context import process_model_config

    verdict = _POWER_OF_TWO_SCALES.get(process_model_config)
    if verdict is None:
        verdict = _kimi_k31()
        if verdict is None:
            return False
        _POWER_OF_TWO_SCALES[process_model_config] = verdict
    return verdict and _SCALES_UNDER_CEILING.get(process_model_config, False)


@sglang_route(
    "sglang.srt.models.kimi_k3.KimiK3LinearForCausalLM.load_weights", versions=("1.0.0",), around=True
)
def _load_weights(orig, self, weights):
    """sglang's load, then whether the latents this model writes to its pool keep every scale at most 2**7. An MLA
    layer writes its kv_a_layernorm's output, an RMSNorm's, y_i = g_i * x_i / sqrt(mean(x**2) + eps), so
    |y_i| <= sqrt(d) * |g_i| (as x_i**2 <= sum(x**2)): each layer's sqrt(d) * max|g|, bf16's rounding on top, at
    most _LATENT_LIMIT bounds every scale its rows get. Kimi-K3.1's largest is about 117, against 57344."""
    loaded = orig(self, weights)
    from sglang.srt.runtime_context import process_model_config

    largest = max(
        (
            float(module.weight.detach().abs().max()) * math.sqrt(module.weight.shape[-1])
            for name, module in self.named_modules()
            if name.endswith("kv_a_layernorm")
        ),
        default=math.inf,
    )
    _SCALES_UNDER_CEILING[process_model_config] = largest * (1 + 2**-8) <= _LATENT_LIMIT
    contract_id = DSA_SPARSE_MLA_FP8_DS_PREFILL.contract_id
    if (
        _SCALES_UNDER_CEILING[process_model_config]
        and _kimi_k31()
        and contract_id not in env.disabled_contracts()
    ):
        # the bound holds for the weights loaded here: sglang's model-owned guard has it refuse an online update
        # before writing, as one could take a scale past 2**7 under a graph captured with the op
        self._derived_weight_cache_error = (
            "Online weight updates are not supported while AKLR serves Kimi-K3.1's sparse MLA prefill: it serves "
            "on a bound on the KV pool's scales found from kv_a_layernorm as the weights loaded, which an update "
            f"would not recheck in captured graphs. Restart with AKLR_DISABLE={contract_id} to allow online updates."
        )
    return loaded


# sglang's own gfx950 kernel (python/sglang/kernels/jit/csrc/attention/sparse_mla_prefill_gfx950.cuh);
# triton_sparse_mla_fwd imports it at each call, once supports_sparse_mla_prefill_gfx950 holds
@sglang_route(
    "sglang.kernels.ops.attention.dsa.sparse_mla_prefill_gfx950.sparse_mla_prefill_gfx950",
    versions=("1.0.0",),
)
def _sparse_mla_prefill_gfx950(q_nope, q_rope, kv, indices, sm_scale, d_v=512, return_lse=False):
    """One op call on what the target's own wrapper hands its kernel: the query as one [tokens, heads, 576], the
    pool as [slots, 656] bytes, the indices as [tokens, topk] int32; ([1, tokens, heads, 512] bf16[, lse]) as
    the target returns them. sglang calls it only where supports_sparse_mla_prefill_gfx950 holds (656-byte rows,
    bf16 q_nope and q_rope, a 64-wide q_rope, at most 16 heads, d_v 512), which the route takes as given, with
    q_nope and q_rope in either of two forms, which its kernel reads by their strides: the views of one query
    (see _query), taken in place; or, under decode context parallelism (forward_absorb_rocm_core without the
    fused RoPE), the absorb's [heads, tokens, 512] output transposed and a q_rope of its own, which the op takes
    copied into one query. Indices that are not dense int32 are made so, as the target's wrapper makes them. The
    op is asked first, on the buffers the copies go to (it keys a call by its operands' layout and device), and
    the copies are made once it takes the call. A pool whose scales are not known to be powers of two up to 2**7
    (see _scales_fit) stays on sglang."""
    if not _scales_fit():
        return FallbackReason.OUT_OF_CONTRACT
    tokens, heads = q_nope.shape[:2]
    q = _query(q_nope, q_rope)
    rows = indices.squeeze(1) if indices.dim() == 3 else indices
    dense_rows = rows.dtype == torch.int32 and rows.is_contiguous()
    rows_kv = kv.view(torch.uint8).reshape(kv.shape[0], KV_ROW_BYTES)
    kv_nope = rows_kv[:, :512].view(torch.float8_e4m3fn)
    kv_scales = rows_kv[:, 512:528].view(torch.float32)
    kv_rope = rows_kv[:, 528:].view(torch.bfloat16)
    arguments = {
        "q": q_nope.new_empty((tokens, heads, 576)) if q is None else q,
        "kv_nope": kv_nope,
        "kv_scales": kv_scales,
        "kv_rope": kv_rope,
        "storage": "strided_rows",
        "indices": rows if dense_rows else rows.new_empty(rows.shape, dtype=torch.int32),
        "sm_scale": float(sm_scale),
    }
    if q is None or not dense_rows:
        reason = dsa_sparse_mla_fp8_ds_prefill.fallback_reason(**arguments)
        if reason is not None:
            return reason
        if q is None:
            # two copies, not a torch.cat: of an input that is not dense, cat places each value by divisions
            arguments["q"][..., :512] = q_nope
            arguments["q"][..., 512:] = q_rope
        if not dense_rows:
            arguments["indices"].copy_(rows)
    result = dsa_sparse_mla_fp8_ds_prefill(**arguments)
    if isinstance(result, FallbackReason):
        return result
    output, token_lse = result
    return (output.unsqueeze(0), token_lse) if return_lse else output.unsqueeze(0)
