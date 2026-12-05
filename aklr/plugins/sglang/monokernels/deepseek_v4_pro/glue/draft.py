# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark draft block's small kernels:

- its fp8 block-scale GEMMs (the kv and q projections) below 16 rows take the shape's 16-row tuned kernel, where
  aiter's table has no row and runs its untuned default (~3x slower): another tiling of the same GEMM, within 1
  bf16 ulp of the default's output;
- the activation's 1x128 fp8 quant is made once for the two projections reading it (each quantizes the same x);
- its LM-head mixer (hc_head) is the target's HIP kernel (``gfx950/hc_head.cuh``) instead of ~15 torch ops,
  within 1 bf16 ulp.

The draft forward runs under ``drafting`` (the draft member's build routes it); the head runs after it, on
every draft block."""

from __future__ import annotations

import contextlib
import contextvars
import weakref

from aklr.plugins.sglang.monokernels.deepseek_v4_pro.glue import agreed, bf16_ulps, hc_head, refused, route

GEMM, HEAD = "draft_gemm_rows", "draft_hc_head"
# aiter's bpreshuffle table starts at this many rows
TUNED_ROWS = 16

SGLANG_READS = {
    # the projections' GEMM and quant, through these module names
    "srt/layers/quantization/fp8_utils.py": (
        "q_input, x_scale = aiter_per1x128_quant(",
        "gemm_a8w8_blockscale_op = gemm_a8w8_blockscale_bpreshuffle",
    ),
    # the draft's head
    "srt/models/deepseek_v4_dspark.py": (
        "def collapse_hc_head(self, x: torch.Tensor) -> torch.Tensor:",
        "return hc_head_torch(\n            x,\n            last.hc_head_fn,\n            last.hc_head_scale,\n"
        "            last.hc_head_base,\n            norm_eps=self.norm_eps,\n            hc_eps=self.hc_eps,",
    ),
}

_DRAFTING: contextvars.ContextVar[bool] = contextvars.ContextVar("aklr_v4pro_drafting", default=False)
_PAD_ROWS: contextvars.ContextVar[bool] = contextvars.ContextVar("aklr_v4pro_pad_rows", default=False)
_QUANT: list = []  # the last quant: (its activation's base, the call's key, its output)


@contextlib.contextmanager
def drafting():
    token = _DRAFTING.set(True)
    try:
        yield
    finally:
        _DRAFTING.reset(token)


def _config(orig, m, *args, **kwargs):
    """aiter's tuned config: below its first row, the 16-row one, while a draft GEMM asks."""
    config = orig(m, *args, **kwargs)
    if config is None and m < TUNED_ROWS and _PAD_ROWS.get():
        config = orig(TUNED_ROWS, *args, **kwargs)
    return config


def _gemm(orig, xq, wq, x_scale, w_scale, *args, **kwargs):
    if not _DRAFTING.get() or xq.shape[0] >= TUNED_ROWS or refused(GEMM):
        return orig(xq, wq, x_scale, w_scale, *args, **kwargs)

    def padded():
        token = _PAD_ROWS.set(True)
        try:
            return orig(xq, wq, x_scale, w_scale, *args, **kwargs)
        finally:
            _PAD_ROWS.reset(token)

    def why():
        ulps = bf16_ulps(padded(), orig(xq, wq, x_scale, w_scale, *args, **kwargs))
        return None if ulps <= 1.0 else f"{ulps:.1f} bf16 ulps from aiter's default"

    if not agreed(GEMM, why):
        return orig(xq, wq, x_scale, w_scale, *args, **kwargs)
    return padded()


def _quant(orig, x, *args, **kwargs):
    """The same activation quantized the same way twice in a draft layer (by its kv and q projections, each from
    a view of it): the second call takes the first's result."""
    if not _DRAFTING.get():
        return orig(x, *args, **kwargs)
    base = x if x._base is None else x._base
    key = (
        x.shape,
        x.stride(),
        x.storage_offset(),
        x._version,
        args,
        sorted(kwargs.items(), key=lambda kv: kv[0]),
    )
    if _QUANT and _QUANT[0][0]() is base and _QUANT[0][1] == key:
        return _QUANT.pop()[2]
    out = orig(x, *args, **kwargs)
    _QUANT[:] = [(weakref.ref(base), key, out)]
    return out


def _collapse(orig, model, x):
    last = model.stages[-1]
    args = (
        x.contiguous(),
        last.hc_head_fn,
        last.hc_head_scale,
        last.hc_head_base,
        model.norm_eps,
        model.hc_eps,
    )
    if model.hc_pre_from_prev_sublayer or x.numel() == 0 or x.dim() != 3 or refused(HEAD):
        return orig(model, x)

    def why():
        ulps = bf16_ulps(hc_head.run(*args), orig(model, x))
        return None if ulps <= 1.0 else f"{ulps:.1f} bf16 ulps from SGLang's"

    if not agreed(HEAD, why):
        return orig(model, x)
    return hc_head.run(*args)


def install() -> None:
    from aiter.ops import gemm_op_a8w8
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

    route(gemm_op_a8w8, "get_CKGEMM_config", _config)
    route(fp8_utils, "gemm_a8w8_blockscale_bpreshuffle", _gemm)
    route(fp8_utils, "aiter_per1x128_quant", _quant)
    route(DeepseekV4ForCausalLMDSpark, "collapse_hc_head", _collapse)
