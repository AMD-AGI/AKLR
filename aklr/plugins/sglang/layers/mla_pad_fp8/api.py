# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang 1.0.0's aiter MLA prefill pads each of q, k and v to 16 heads (repeat, cut, contiguous) and casts it to fp8;
mla_pad_fp8 writes the padded fp8 tensor in one launch. The route around _mla_fp8_prefill_attn_ps marks the call, and
pad_heads, which the decode and verify paths call too, serves the op only under that mark: the cast that follows then
finds fp8 and is skipped."""

from __future__ import annotations

import contextvars

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.mla_pad_fp8.contract import MLA_PAD_FP8
from aklr.plugins.sglang.layers.mla_pad_fp8.reference import PADDED_HEADS

__all__ = ["mla_pad_fp8"]

# the prefill rows the launch is measured at; any other row count stays with sglang
ROWS = (8192, 16384)

_IN_PREFILL = contextvars.ContextVar("aklr_mla_pad_fp8", default=False)

_BACKEND = "sglang.srt.layers.attention.aiter_backend.AiterAttnBackend"


@api(MLA_PAD_FP8)
def mla_pad_fp8(x, out=None): ...


@sglang_route(f"{_BACKEND}._mla_fp8_prefill_attn_ps", versions=("1.0.0",), around=True)
def _mla_fp8_prefill(orig, self, q, k, v, layer, ps):
    token = _IN_PREFILL.set(q.shape[0] in ROWS)
    try:
        return orig(self, q, k, v, layer, ps)
    finally:
        _IN_PREFILL.reset(token)


@sglang_route(f"{_BACKEND}.pad_heads", versions=("1.0.0",), around=True)
def _pad_heads(orig, self, x, padded):
    if not (_IN_PREFILL.get() and takes(x, padded)):
        return orig(self, x, padded)
    dense = x
    if not x.is_contiguous():
        # A value slice of the fused projection has its heads apart. The copy is made only for a call the op
        # serves, asked about with a dense view of x's own memory, which nothing reads.
        heads, dim = x.shape[1:]
        if mla_pad_fp8.fallback_reason(x=x.as_strided(x.shape, (heads * dim, dim, 1))) is not None:
            return orig(self, x, padded)
        dense = x.contiguous()
    out = mla_pad_fp8(x=dense)
    return orig(self, x, padded) if isinstance(out, FallbackReason) else out


def takes(x, padded) -> bool:
    """Whether the op stands for pad_heads and the fp8 cast after it on x."""
    import torch

    if not (
        padded == PADDED_HEADS
        and x.dim() == 3
        and x.dtype == torch.bfloat16
        and x.shape[0] in ROWS
        and x.shape[1] < PADDED_HEADS
        and x.shape[2] % 16 == 0
    ):
        return False
    from sglang.srt.layers.attention import aiter_backend

    # the cast after pad_heads is to the backend's fp8, which the op's output has to be
    return aiter_backend.fp8_dtype == torch.float8_e4m3fn
