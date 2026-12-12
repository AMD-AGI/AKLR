# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A verify step's mHC boundaries (fused post + next pre) on AKLR's HIP decode kernels at the row counts its tuned
table does not list (7 x batch: 14, 21, 28, 35, 42), where SGLang runs aiter's pair.

At the attention-side boundary (7..64 rows) the kernels are a copy of AKLR's (``gfx950/mhc_decode_quant.cuh``) whose
RMSNorm also writes the normed row quantized as wqkv_a's linear would (1x128 fp8, transposed fp32 scale), so that
quant kernel goes; from ``SPLITS56_ROWS`` rows the projection runs in 56 K splits instead of 112. At the FFN-side
boundary (9..64 rows) AKLR's HIP schema itself runs. Numerics are AKLR's kernels' (residual exact, the layer input
within 1 bf16 ulp of aiter's, the mixes within ``MIX_REL``); the quant is bitwise wqkv_a's. Checked at the first
eager call of each."""

from __future__ import annotations

import torch

from aklr.plugins.sglang.monokernels.deepseek_v4_pro.glue import (
    agreed,
    bf16_ulps,
    load,
    refused,
    route,
    routed,
)

QUANT, QUANT56, WIDE = "mhc_quant", "mhc_quant56", "mhc_wide"
SPLITS56_ROWS = 21
SCHEMA = "mhc_fused_post_pre_has_norm_weight_hidden_size7168"
MIX_REL = 1e-4

SGLANG_READS = {
    # the boundary this piece serves, called positionally; SGLang's x_quant when the norm is fused
    "srt/models/deepseek_v4_platform_stage.py": (
        "self.hc_attn_fn,",
        "        else:\n            x_quant = None",
        "hidden_states = self.self_attn(\n                x=hidden_states,",
    ),
    "srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py": (
        "aiter_result = try_aiter_fused_mhc_post_pre(\n        layer_input,\n        residual,\n        post,\n"
        "        comb,\n        hc_fn,\n        hc_scale,\n        hc_base,\n        rms_eps,\n        hc_eps,\n"
        "        hc_post_mult,\n        sinkhorn_iters,\n        norm_weight,\n        norm_eps,\n    )",
    ),
    # the operand wqkv_a takes pre-quantized, as the unfused norm makes it
    "srt/models/deepseek_common/amd/deepseek_v4_hip.py": (
        "if layer.fused_rmsnorm_fp8_quant and allow_aiter_quant:",
    ),
    "srt/layers/quantization/fp8_utils.py": (
        "q_input, x_scale = aiter_per1x128_quant(\n            input_2d,\n            quant_dtype=aiter.dtypes.fp8,\n"
        "            transpose_scale=emit_bpreshuffle_scale,",
    ),
}

_LAYER: list = []  # the decoder layer whose forward runs
_WIDE: list = []  # [(AKLR's table, its HIP runnable) or None], once looked up


def _quant(splits, x, residual, post, comb, hc_fn, hc_scale, hc_base, eps, norm_weight, norm_eps):
    m, dev, hidden = x.shape[0], x.device, x.shape[1]
    rms_eps, hc_eps, hc_post_mult, sinkhorn_iters = eps
    out = (torch.empty_like(residual), torch.empty_like(x), post.new_empty(m, 4), comb.new_empty(m, 4, 4))
    q = torch.empty(m, hidden, dtype=torch.float8_e4m3fn, device=dev)
    scale = torch.empty(hidden // 128, m, dtype=torch.float32, device=dev)
    entry = f"MhcDecodeQuantKernel<{splits}, {4 if splits == 112 else 8}>::run"
    load("mhc_decode_quant.cuh", entry, str(splits)).run(
        x, residual, post.contiguous(), comb.contiguous(), hc_fn, hc_scale.contiguous(), hc_base.contiguous(),
        norm_weight, torch.empty(splits, m, 32, dtype=torch.float32, device=dev),
        torch.empty(splits, m, dtype=torch.float32, device=dev), out[2], out[3], out[1], out[0], q.view(torch.uint8),
        scale, rms_eps, hc_eps, hc_eps, hc_post_mult, sinkhorn_iters, norm_eps if norm_eps is not None else rms_eps,
    )  # fmt: skip
    # [m, G] indexing over the [G, m] bytes (view_aiter_fused_rms_transposed_fp8_scale's layout)
    out[1]._aklr_x_quant = (q, torch.as_strided(scale, (m, hidden // 128), (1, m)))
    return out


def _wide(x, residual, post, comb, hc_fn, hc_scale, hc_base, eps, norm_weight, norm_eps):
    if not _WIDE:
        from aklr.core.runtime.dispatch import DispatcherRegistry
        from aklr.plugins.aiter.provider.mhc.contract import MHC_FUSED_POST_PRE

        table = DispatcherRegistry.default().dispatcher(MHC_FUSED_POST_PRE).table
        if table is None:  # AKLR off, or its tables not loaded yet
            return None
        runs = [
            r
            for r in table.runnables.values()
            if r.metadata.build_type == "hip" and r.metadata.schema_name == SCHEMA
        ]
        _WIDE.append((table, runs[0]) if runs else None)
    if _WIDE[0] is None:
        return None
    table, runnable = _WIDE[0]
    rms_eps, hc_eps, hc_post_mult, sinkhorn_iters = eps
    call = {
        "x": x, "residual": residual, "post_mix": post.contiguous(), "comb_mix": comb.contiguous(),
        "proj_weight": hc_fn, "mix_scale": hc_scale, "mix_bias": hc_base, "rms_eps": rms_eps, "pre_eps": hc_eps,
        "sinkhorn_eps": hc_eps, "post_multiplier": hc_post_mult, "sinkhorn_iters": sinkhorn_iters,
        "norm_weight": norm_weight, "norm_eps": norm_eps if norm_eps is not None else rms_eps,
    }  # fmt: skip
    outputs = ("next_residual", "layer_input", "next_post_mix", "next_comb_mix")
    key = table.fast_key(
        {**call, **dict.fromkeys(("next_post_mix", "next_comb_mix", "layer_input", "next_residual"))}
    )
    # outside AKLR's contract, or a row count its table serves itself
    if key is None or table.match_key(key) in table.runnables:
        return None
    m = x.shape[0]
    call.update(
        next_residual=torch.empty_like(residual), layer_input=torch.empty_like(x), next_post_mix=post.new_empty(m, 4),
        next_comb_mix=comb.new_empty(m, 4, 4),
    )  # fmt: skip
    runnable(**call)
    return tuple(call[k] for k in outputs)


def _why(ours, sglang) -> str | None:
    """``ours`` against SGLang's boundary (and the quant, where ours made one, against wqkv_a's of our input)."""
    if ours is None or sglang is None:
        return "SGLang's boundary or AKLR's schema declined these operands"
    residual, layer_input, post, comb = ours
    if not torch.equal(residual, sglang[0]):
        return "the residual differs"
    if (ulps := bf16_ulps(layer_input, sglang[1])) > 1.0:
        return f"the layer input is {ulps:.1f} bf16 ulps off"
    for name, a, b in (("post", post, sglang[2]), ("comb", comb, sglang[3])):
        b = b.reshape(a.shape)
        if ((a - b).abs() > MIX_REL * b.abs().clamp(min=1e-3)).any():
            return f"the {name} mix differs"
    if (x_quant := getattr(layer_input, "_aklr_x_quant", None)) is not None:
        import aiter
        from sglang.srt.layers.quantization.fp8_utils import (
            aiter_per1x128_quant,
            view_aiter_fused_rms_transposed_fp8_scale,
        )

        q, scale = aiter_per1x128_quant(layer_input, quant_dtype=aiter.dtypes.fp8, transpose_scale=True)
        if not (
            torch.equal(x_quant[0].view(torch.uint8), q.view(torch.uint8))
            and torch.equal(x_quant[1], view_aiter_fused_rms_transposed_fp8_scale(scale))
        ):
            return "the fp8 quant differs from wqkv_a's"
    return None


def _quantizes(layer) -> bool:
    """Whether the attention's dense projections take a pre-quantized operand with fp32 transposed scales."""
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_hip import _x_quant_e8m0

    return (
        layer.fused_rmsnorm_fp8_quant and fp8_utils._use_aiter_bpreshuffle_gfx95 and not _x_quant_e8m0(layer)
    )


def _boundary(orig, *args, **kwargs):
    if kwargs or len(args) != 13:
        return orig(*args, **kwargs)
    (x, residual, post, comb, hc_fn, hc_scale, hc_base, rms_eps, hc_eps, hc_post_mult, sinkhorn_iters, norm_weight,
     norm_eps) = args  # fmt: skip
    layer, m = (_LAYER[-1] if _LAYER else None), x.shape[0]
    if layer is None or not routed() or norm_weight is None:
        return orig(*args)
    operands = (x, residual, post.squeeze(-1) if post.ndim == 3 else post, comb, hc_fn, hc_scale, hc_base)
    eps = (rms_eps, hc_eps, hc_post_mult, sinkhorn_iters)
    if hc_fn is layer.hc_attn_fn and 7 <= m <= 64 and _quantizes(layer):
        splits = 56 if m >= SPLITS56_ROWS else 112
        name = QUANT56 if splits == 56 else QUANT

        def quant():
            return _quant(splits, *operands, eps, norm_weight, norm_eps)

        if not refused(name) and agreed(name, lambda: _why(quant(), orig(*args))):
            return (*quant(), True)
    if (
        9 <= m <= 64
        and not refused(WIDE)
        and agreed(WIDE, lambda: _why(_wide(*operands, eps, norm_weight, norm_eps), orig(*args)))
    ):
        if (out := _wide(*operands, eps, norm_weight, norm_eps)) is not None:
            return (*out, True)
    return orig(*args)


def _decoder(orig, layer, *args, **kwargs):
    _LAYER.append(layer)
    try:
        return orig(layer, *args, **kwargs)
    finally:
        _LAYER.pop()


def _attention(orig, attn, *args, **kwargs):
    """The attention's x_quant: the boundary's fp8 copy of its input, when it made one."""
    x = kwargs.get("x")
    if routed() and x is not None and kwargs.get("x_quant") is None and hasattr(x, "_aklr_x_quant"):
        kwargs["x_quant"] = x._aklr_x_quant
    return orig(attn, *args, **kwargs)


def install() -> None:
    from sglang.srt.models import deepseek_v4_platform_stage as stage
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_fused_mhc as fused_mhc
    from sglang.srt.models.deepseek_v4 import MQALayer

    route(stage.NonCudaDecoderMixin, "forward", _decoder)
    route(fused_mhc, "try_aiter_fused_mhc_post_pre", _boundary)
    route(MQALayer, "forward", _attention)
