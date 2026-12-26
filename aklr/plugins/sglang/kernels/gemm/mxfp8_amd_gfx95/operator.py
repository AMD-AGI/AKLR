# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.kernels import sgl_kernel
from aklr.plugins.sglang.kernels.gemm.mxfp8_amd_gfx95.baseline import DotScaledMxfp8LinearBaseline
from aklr.plugins.sglang.kernels.gemm.mxfp8_amd_gfx95.initializer import DotScaledMxfp8LinearInitializer
from aklr.plugins.sglang.kernels.gemm.mxfp8_amd_gfx95.reference import DotScaledMxfp8LinearReference

BF16 = (torch.bfloat16,)
E8M0 = (torch.uint8,)  # a scale 2**(byte - 127)

m = Axis(name="m", description="tokens")
n = Axis(name="n", description="output columns")
k = Axis(name="k", description="reduction length")
k_blocks = Axis(name="k_blocks", description="k / 32: one scale per 32 values along k")


@sgl_kernel(
    target="sglang.kernels.ops.gemm.mxfp8_amd_gfx95.dot_scaled_mxfp8_blockscaled_linear",
    version="==1.0.0",
)
class DotScaledMxfp8Linear(Operator):
    """sglang's dense MXFP8 linear on gfx950, dot_scaled_mxfp8_blockscaled_linear."""

    name = "sglang.dot_scaled_mxfp8_blockscaled_linear@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "out = mxfp8(input) @ (weight * 2**(weight_scale - 127)).T, summed in fp32 and rounded to bf16."
            " mxfp8 takes each 32 values of a row to fp8 e4m3 at one scale, 2**ceil(log2(amax / 448)). Of the"
            " function's other ways (an input quantized before, a bias, another dtype) none is taken"
        ),
        inputs={
            "input": Tensor(shape=(m, k), dtypes=BF16, description="activations, a row a token"),
            "weight": Tensor(shape=(n, k), dtypes=(torch.float8_e4m3fn,), description="weights, row-major"),
            "weight_scale": Tensor(
                shape=(n, k_blocks), dtypes=E8M0, description="scale per 32 values of a row of weight"
            ),
            "input_scale": Tensor(
                shape=(m, k_blocks),
                dtypes=E8M0,
                description="the scales of an input that is fp8 already: not taken",
                optional=True,
            ),
            "bias": Tensor(shape=(n,), dtypes=BF16, description="added to out: not taken", optional=True),
            "output_dtype": Scalar(
                type=torch.dtype,
                values=BF16,
                description="dtype of out; left out, input's",
                optional=True,
                default=None,
            ),
        },
        outputs={"out": Tensor(shape=(m, n), dtypes=BF16, description="the product", mutable=True)},
    )

    reference = DotScaledMxfp8LinearReference
    baseline = DotScaledMxfp8LinearBaseline
    initializer = DotScaledMxfp8LinearInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: input_scale and bias left out, a scale per 32 values, the
        tensors contiguous, and sglang's batch-invariant ops off, which deterministic inference turns on: a
        kernel may split k by the count of rows.
        """
        if not super().supports(call) or call["input_scale"] is not None or call["bias"] is not None:
            return False
        sizes = cls.axis_sizes(call)
        if sizes["k"] != 32 * sizes["k_blocks"]:
            return False
        if not all(call[name].is_contiguous() for name in ("input", "weight", "weight_scale")):
            return False
        from sglang.srt.batch_invariant_ops import (  # on use: AKLR also loads without sglang
            is_batch_invariant_mode_enabled,
        )

        return not is_batch_invariant_mode_enabled()
