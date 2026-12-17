# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's own call site of aiter's per-token FP8 GEMM, served by AKLR's ``gemm_a8w8``.

sglang's per-token FP8 linear (``fp8_utils.apply_fp8_linear``) calls aiter's ``gemm_a8w8_bpreshuffle``
through a global of its module. With aiter's plugin interface AKLR serves that op as a provider
(``aklr.plugins.aiter.provider``); the aiter of sglang's ROCm images has no such interface, so the call
never reaches AKLR there. This route takes the call at sglang's global instead, under the conditions of
the provider's selector: what ``gemm_a8w8`` does not serve stays aiter's."""

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.aiter.provider.gemm.api import gemm_a8w8
from aklr.plugins.sglang.hook import sglang_route

__all__: list[str] = []


def _per_row(scale, rows: int) -> bool:
    """A fp32 scale per row of ``rows``: (rows, 1), or the (rows,) AKLR's contract takes too."""
    return scale.dtype == torch.float32 and tuple(scale.shape) in ((rows, 1), (rows,))


@sglang_route(
    "sglang.srt.layers.quantization.fp8_utils.gemm_a8w8_bpreshuffle",
    versions=("0.5.23", "1.0.0"),
    # sglang 0.5.23 and 1.0.0 import aiter's GEMM only under this switch (SGLANG_USE_AITER on ROCm, not gfx1250)
    when="sglang.srt.layers.quantization.fp8_utils._use_aiter",
)
def _gemm_a8w8_bpreshuffle(*args, **kwargs):
    # sglang's global is aiter's wrapper, which takes (*args, **kwargs) for aiter's gemm_a8w8_bpreshuffle
    return _serve(*args, **kwargs)


def _serve(XQ, WQ, x_scale, w_scale, bias=None, dtype=torch.bfloat16, check=False):  # noqa: N803
    # check is aiter's debug flag; aiter raises on a bias and reads a wider weight as K zero-padded; AKLR's
    # scales are fp32 per token and per output column, its weight the (n, k) rows aiter's shuffle left
    if (
        check
        or bias is not None
        or XQ.dtype != torch.float8_e4m3fn
        or WQ.dtype != XQ.dtype
        or XQ.dim() != 2
        or WQ.dim() != 2
        or WQ.shape[1] != XQ.shape[1]
        or not WQ.is_contiguous()
        or not _per_row(x_scale, XQ.shape[0])
        or not _per_row(w_scale, WQ.shape[0])
    ):
        return FallbackReason.OUT_OF_CONTRACT
    # gemm_a8w8 tells a shuffled weight by is_shuffled, which sglang's tensor does not carry: a view carries
    # the mark, and sglang's tensor is left as it was
    shuffled = WQ.view(WQ.shape)
    shuffled.is_shuffled = True
    return gemm_a8w8(XQ, shuffled, x_scale, w_scale, out_dtype=dtype)
