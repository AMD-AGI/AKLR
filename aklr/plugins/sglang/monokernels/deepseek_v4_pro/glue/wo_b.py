# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The attention output projection wo_b (N 7168, K 2048) at up to 28 rows as SGLang's small-M fp8 GEMM with the
1x128 activation quant inside (``gfx950/smallm_fp8_bs.hip``: SGLang's kernel with m-tiles over grid.y and this
shape's tiles), where SGLang's table has no row for the shape and runs aiter's quant and block-scale GEMM. Both
are correctly rounded results of the same quantized operands in another summation order: within 1 bf16 ulp of
SGLang's, checked at the first eager call."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path

import torch

from aklr.plugins.sglang.monokernels.deepseek_v4_pro.glue import (
    GFX950,
    agreed,
    bf16_ulps,
    refused,
    route,
    routed,
)

NAME = "wo_b"
# (N, K) -> (max rows, m-tiles, n-tiles, steps, waves): the kernels smallm_fp8_bs.hip instantiates
SHAPES = {(7168, 2048): ((14, 1, 2, 2, 16), (28, 1, 4, 2, 16))}

SGLANG_READS = {
    # the small-M kernel is tried first, through this module name, and None hands the call to aiter's GEMM
    "srt/layers/quantization/fp8_utils.py": (
        "out = smallm.try_smallm_fp8_bs_linear(input_2d, weight, weight_scale)\n        if out is not None:",
    ),
    # the launch's argument block
    "kernels/ops/gemm/smallm_fp8_blockscale_gfx950/__init__.py": (
        '("x", "w", "ws", "out")] + [\n        (n, ctypes.c_int32) for n in ("M", "N", "lda")',
    ),
}

_MODULE: list = []
_FNS: dict = {}


def _fn(cfg):
    from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib, hipcc_path

    if not _MODULE:
        co = str(Path(tempfile.mkdtemp()) / "smallm_fp8_bs.co")
        cmd = [
            hipcc_path(),
            "--genco",
            "--offload-arch=gfx950",
            "-O3",
            "-o",
            co,
            str(GFX950 / "smallm_fp8_bs.hip"),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        module = ctypes.c_void_p()
        check_hip(hip_lib().hipModuleLoad(ctypes.byref(module), co.encode()), "load")
        _MODULE.append(module)
    if cfg not in _FNS:
        _FNS[cfg] = HipKernel(_MODULE[0], "smallm_fp8_bs_m{}_n{}_s{}_w{}".format(*cfg)).fn
    return _FNS[cfg]


def _gemm(x, weight, w_scale, cfg) -> torch.Tensor:
    from sglang.kernels.jit.utils.hipcc import check_hip, hip_lib
    from sglang.kernels.ops.gemm.smallm_fp8_blockscale_gfx950 import Args

    mt, nt, _, waves = cfg
    (m, _), n = x.shape, weight.shape[0]
    out = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    args = Args(*(t.data_ptr() for t in (x, weight, w_scale, out)), m, n, x.stride(0))
    params = (ctypes.c_void_p * 1)(ctypes.addressof(args))
    grid = (n // (16 * nt), (m + 16 * mt - 1) // (16 * mt), 1)
    stream = torch.cuda.current_stream().cuda_stream
    check_hip(
        hip_lib().hipModuleLaunchKernel(_fn(cfg), *grid, 64 * waves, 1, 1, 0, stream, params, None), "launch"
    )
    return out


def _why(x, weight, w_scale, cfg) -> str | None:
    from sglang.srt.layers.quantization.fp8_utils import aiter_w8a8_block_fp8_linear

    ulps = bf16_ulps(
        _gemm(x, weight, w_scale, cfg), aiter_w8a8_block_fp8_linear(x, weight, [128, 128], w_scale)
    )
    return None if ulps <= 1.0 else f"{ulps:.1f} bf16 ulps from SGLang's GEMM"


def _smallm(orig, x, weight, w_scale):
    out = orig(x, weight, w_scale)
    if out is not None or not routed() or refused(NAME):
        return out
    (m, k), n = x.shape, weight.shape[0]
    cfg = next((c[1:] for c in SHAPES.get((n, k), ()) if m <= c[0]), None)
    # the conditions SGLang's own small-M call checks, for this kernel's operands
    if (
        cfg is None
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or x.stride(0) % 8
        or x.data_ptr() % 16
        or not getattr(weight, "is_shuffled", False)
        or not agreed(NAME, lambda: _why(x, weight, w_scale, cfg))
    ):
        return None
    return _gemm(x, weight, w_scale, cfg)


def install() -> None:
    from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx950 as smallm

    route(smallm, "try_smallm_fp8_bs_linear", _smallm)
