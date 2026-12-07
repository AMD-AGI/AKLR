# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.deepseek_v4_wo_a.contract import DEEPSEEK_V4_WO_A_MXFP8

__all__ = ["deepseek_v4_wo_a_mxfp8"]


@api(DEEPSEEK_V4_WO_A_MXFP8)
def deepseek_v4_wo_a_mxfp8(o, wo_a, quantized=None, scales=None, *, storage="row_major"): ...


def _row_stride_specialized(o):
    # Triton compiles the kernel per class of the row stride, a multiple of 16 or not; one class keeps a graph
    # capture on the binary its warm-up compiled
    return o.stride(0) % 16 == 0


@sglang_route(
    "sglang.srt.models.deepseek_common.amd.deepseek_v4_hip.wo_a_fp8_grid_matmul",
    versions=("0.5.23", ">=1.0.0.dev20261206,<=1.0.0"),
)
def _wo_a_fp8_grid_matmul(o, wo_a, fp8_grid, emit_fp8=False):
    """V4.1's wo_a on gfx950 when wo_b takes MXFP8 activations, returned as sglang's Mxfp8Activation;
    the bf16 and fp8-grid outputs, a row stride off a multiple of 16, a process without sglang's fork of the
    GEMM, and batch-invariant or deterministic inference (the op's K split depends on the row count) stay on
    sglang."""
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_gfx95_dense as dense
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_hip import wo_a_split_k_allowed

    if (
        fp8_grid
        or not emit_fp8
        or not wo_a_split_k_allowed()
        or not _row_stride_specialized(o)
        or dense._wo_a_fp8_grid_gemm is None
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = deepseek_v4_wo_a_mxfp8(o, wo_a, storage="strided_rows")
    if isinstance(out, FallbackReason):
        return out
    quantized, scales = out
    return dense.Mxfp8Activation(quantized, scales)


# sglang's verify regime ends here: its small-batch and bf16-bmm paths serve 2-384 rows (MI355X, TP4, weight out of
# the caches: the op's one launch 5.8 against 8.8 us at 6 rows, 19.1 against 20.5 us at 288)
_TP4_VERIFY_MAX_ROWS = 384


@sglang_route(
    "sglang.srt.models.deepseek_v4._apply_wo_a_bf16_matmul",
    versions=("0.5.23", ">=1.0.0.dev20261206,<=1.0.0"),
)
def _apply_wo_a_bf16_matmul(
    o,
    wo_a,
    is_decode,
    is_target_verify=False,
    fuse_mxfp8_quant=False,
    is_prefill=False,
    fast_path=False,
    fp8_grid=False,
    emit_fp8=False,
):
    """V4.1's verify rows at TP4 (two groups a rank), where sglang runs its two-launch small-batch GEMM or a bf16
    bmm and wo_b quantizes the result in a launch of its own: the op's one launch hands wo_b its MXFP8 operand,
    as sglang's Mxfp8Activation. Other row counts, outputs and setups (batch-invariant or deterministic
    inference: the op's K split depends on the row count) stay on sglang."""
    import torch
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_gfx95_dense as dense
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_hip import wo_a_split_k_allowed

    if (
        not (fast_path and is_target_verify and emit_fp8)
        or fp8_grid
        or fuse_mxfp8_quant
        or not 2 <= o.shape[0] <= _TP4_VERIFY_MAX_ROWS
        or o.shape[1:] != (2, 4096)
        or tuple(wo_a.shape) != (2, 1024, 4096)
        or o.dtype != torch.bfloat16
        or wo_a.dtype != torch.bfloat16
        or o.stride(2) != 1
        or o.stride(1) != 4096
        or not _row_stride_specialized(o)
        or not wo_a.is_contiguous()
        or not wo_a_split_k_allowed()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = deepseek_v4_wo_a_mxfp8(o, wo_a, storage="strided_rows")
    if isinstance(out, FallbackReason):
        return out
    quantized, scales = out
    return dense.Mxfp8Activation(quantized, scales)
