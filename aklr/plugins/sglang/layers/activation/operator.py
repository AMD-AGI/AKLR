# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Tensor
from aklr.plugins.sglang.layers.activation.baseline import SiluAndMulBaseline
from aklr.plugins.sglang.layers.activation.initializer import SiluAndMulInitializer
from aklr.plugins.sglang.layers.activation.reference import SiluAndMulReference

BF16 = (torch.bfloat16,)

m = Axis(name="m", description="tokens")
n = Axis(name="n", description="columns of x, even: the gate's, then as many of the up projection's")
d = Axis(name="d", description="columns of out: n / 2")


class SiluAndMul(Operator):
    """sglang's SiluAndMul, the activation of an MLP whose gate and up projections are one layer."""

    name = "sglang.silu_and_mul@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "out = silu(x[:, :d]) * x[:, d:], d = n / 2: the forward_cuda of sglang's SiluAndMul, which"
            " its forward runs on AMD GPUs, on a row a token. Of the shapes sglang's takes (any number of"
            " axes before the last) only this is taken"
        ),
        inputs={
            "x": Tensor(shape=(m, n), dtypes=BF16, description="the gate and up projections' output, merged")
        },
        outputs={
            "out": Tensor(shape=(m, d), dtypes=BF16, description="silu(x[:, :d]) * x[:, d:]", mutable=True)
        },
    )

    reference = SiluAndMulReference
    baseline = SiluAndMulBaseline
    initializer = SiluAndMulInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and x has an even number of columns: sglang's raises on an odd one."""
        return super().supports(call) and call["x"].shape[1] % 2 == 0

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows, columns = call["x"].shape
        return {"out": torch.empty(rows, columns // 2, dtype=torch.bfloat16, device="meta")}
