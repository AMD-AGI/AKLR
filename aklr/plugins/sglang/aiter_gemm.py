# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's own call sites of aiter's FP8 GEMMs, served by AKLR's ``gemm_a8w8`` (per token) and
``gemm_a8w8_blockwise_scaled`` (a scale per block).

sglang's per-token FP8 linear (``fp8_utils.apply_fp8_linear``) calls aiter's ``gemm_a8w8_bpreshuffle``
through a global of its module. With aiter's plugin interface AKLR serves that op as a provider
(``aklr.plugins.aiter.provider``); the aiter of sglang's ROCm images has no such interface, so the call
never reaches AKLR there. This route takes the call at sglang's global instead, under the conditions of
the provider's selector: what ``gemm_a8w8`` does not serve stays aiter's.

sglang's block-scaled FP8 linear (``fp8_utils.aiter_w8a8_block_fp8_linear``) calls aiter's
``gemm_a8w8_blockscale_bpreshuffle`` through a global of the same module, after quantizing the activations per
1 x 128 in an aiter call of its own (or taking them quantized from a fused norm): the second route takes that
call the same way, for ``gemm_a8w8_blockwise_scaled`` on a shuffled weight."""

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.aiter.provider.gemm.api import gemm_a8w8, gemm_a8w8_blockwise_scaled
from aklr.plugins.sglang.hook import sglang_route

__all__: list[str] = []


def _per_row(scale, rows: int) -> bool:
    """A fp32 scale per row of ``rows``: (rows, 1), or the (rows,) AKLR's contract takes too."""
    return scale.dtype == torch.float32 and tuple(scale.shape) in ((rows, 1), (rows,))


@sglang_route("sglang.srt.layers.quantization.fp8_utils.gemm_a8w8_bpreshuffle", versions=("0.5.23", "1.0.0"))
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


@sglang_route(
    "sglang.srt.layers.quantization.fp8_utils.gemm_a8w8_blockscale_bpreshuffle", versions=("0.5.23", "1.0.0")
)
def _gemm_a8w8_blockscale_bpreshuffle(*args, **kwargs):
    # sglang's global is aiter's wrapper, which takes (*args, **kwargs) for aiter's gemm_a8w8_blockscale_bpreshuffle
    return _serve_blockscale(*args, **kwargs)


def _serve_blockscale(XQ, WQ, x_scale, w_scale, dtype=torch.bfloat16, out=None):  # noqa: N803
    # the conditions of the aiter provider's selector for this op: aiter also takes e8m0 scales (sglang's
    # mxscale linears call this global too), AKLR's contract has fp32 ones; aiter reads x_scale's bytes
    # column-major, which AKLR's is_row_major marker would read row-major
    if (
        x_scale.dtype != torch.float32
        or w_scale.dtype != torch.float32
        or getattr(x_scale, "is_row_major", False)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    # x_scale holds aiter's column-major bytes (sglang's view of them has strides (1, rows)), AKLR's default
    # for a shuffled weight; sglang quantizes the activations in a call of its own, which stays aiter's
    return gemm_a8w8_blockwise_scaled(
        XQ, WQ, x_scale, w_scale, out_dtype=dtype, out=out, operand_format="none:preshuffled"
    )
