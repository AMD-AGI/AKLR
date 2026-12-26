# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.minimax_m3.layers.dspark_swiglu_mxfp8.baseline import (
    MiniMaxM3DSparkSwigluMxfp8Baseline,
)
from aklr.plugins.vllm.models.minimax_m3.layers.dspark_swiglu_mxfp8.initializer import (
    MiniMaxM3DSparkSwigluMxfp8Initializer,
)
from aklr.plugins.vllm.models.minimax_m3.layers.dspark_swiglu_mxfp8.reference import (
    MiniMaxM3DSparkSwigluMxfp8Reference,
)

m = Axis(name="m", description="tokens")
gate_up = Axis(name="gate_up", description="2 * i: the gate's columns, then the up half's")
i = Axis(name="i", description="intermediate size of this rank")
groups = Axis(name="groups", description="32-groups of i, an MXFP8 scale each")


class MiniMaxM3DSparkSwigluMxfp8(Operator):
    """The activation of MiniMax-M3's DSpark draft MLP, in MXFP8 for the down projection."""

    name = "vllm.minimax_m3_dspark_swiglu_mxfp8@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "gate = min(gate_up[:, :i], limit), up = clamp(gate_up[:, i:], -limit, limit), and act = gate *"
            " sigmoid(alpha * gate) * (up + beta), in float32. x_q, x_scale = act in MXFP8: the scale of 32"
            " columns is 2 ** (e - 8), e the exponent of their largest magnitude, one more above 1.75 * 2 **"
            " e, and the codes are the columns over it, to the nearest e4m3. This is what"
            " MiniMaxM3DSparkMLP.forward (vllm/models/minimax_m3/common/dspark.py) runs between its"
            " projections: vLLM's SiluAndMulWithClamp, then the down projection's mxfp8_e4m3_quantize of its"
            " input"
        ),
        inputs={
            "gate_up": Tensor(
                shape=(m, gate_up), dtypes=(torch.bfloat16,), description="the output of gate_up_proj"
            ),
            "limit": Scalar(type=float, description="act_fn.swiglu_limit"),
            "alpha": Scalar(type=float, description="act_fn.alpha"),
            "beta": Scalar(type=float, description="act_fn.beta"),
        },
        outputs={
            "x_q": Tensor(
                shape=(m, i),
                dtypes=(torch.float8_e4m3fn,),
                description="down_proj's input in MXFP8: its codes",
                mutable=True,
            ),
            "x_scale": Tensor(
                shape=(m, groups),
                dtypes=(torch.uint8,),
                description="x_q's e8m0 scales: 2 ** (byte - 127) for 32 columns",
                mutable=True,
            ),
        },
    )

    initializer = MiniMaxM3DSparkSwigluMxfp8Initializer
    reference = MiniMaxM3DSparkSwigluMxfp8Reference
    baseline = MiniMaxM3DSparkSwigluMxfp8Baseline

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows, columns = call["gate_up"].shape
        return {
            "x_q": torch.empty((rows, columns // 2), dtype=torch.float8_e4m3fn, device="meta"),
            "x_scale": torch.empty((rows, columns // 64), dtype=torch.uint8, device="meta"),
        }

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether both halves are whole groups of 32 columns."""
        return super().supports(call) and call["gate_up"].shape[1] % 64 == 0
