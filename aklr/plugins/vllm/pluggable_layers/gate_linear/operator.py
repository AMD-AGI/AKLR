# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.gate_linear.baseline import GateLinearBaseline
from aklr.plugins.vllm.pluggable_layers.gate_linear.initializer import GateLinearInitializer
from aklr.plugins.vllm.pluggable_layers.gate_linear.reference import GateLinearReference

BF16 = (torch.bfloat16,)
F32 = (torch.float32,)

m = Axis(name="m", description="tokens")
n = Axis(name="n", description="experts the gate routes among")
k = Axis(name="k", description="hidden size")


class GateLinear(Operator):
    """vLLM's GateLinear, the gate of an MoE layer: the linear layer that scores the experts for a token."""

    name = "vllm.gate_linear@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "output = x @ weight.T in float32, returned with a bias of None: the forward of vLLM's"
            " GateLinear as GLM-5.3 builds it, a bf16 weight, no bias, float32 scores. x is forward's"
            " argument, the rest what the layer holds, read by forward. Of the layers vLLM builds otherwise"
            " (a float32 or quantized weight, a bias, the weight's dtype or none for the output, the output"
            " returned alone) none is taken"
        ),
        inputs={
            "x": Tensor(shape=(m, k), dtypes=BF16, description="hidden states, a row a token"),
            "weight": Tensor(
                shape=(n, k),
                dtypes=BF16,
                description="the layer's weight; a layer with a quantized weight has none, and is not taken",
            ),
            "bias": Tensor(
                shape=(n,),
                dtypes=BF16,
                description="the layer's bias; only a layer without one is taken, its bias None",
                optional=True,
            ),
            "out_dtype": Scalar(
                type=torch.dtype, values=F32, description="the layer's out_dtype, the dtype of output"
            ),
            "return_bias": Scalar(
                type=bool,
                values=(True,),
                description="the layer's return_bias: whether forward returns a bias beside output",
            ),
        },
        outputs={
            "output": Tensor(shape=(m, n), dtypes=F32, description="x @ weight.T", mutable=True),
            "output_bias": Tensor(
                shape=(n,),
                dtypes=BF16,
                description="the bias a layer that skips adding it returns; None here",
                optional=True,
                mutable=True,
            ),
        },
    )

    reference = GateLinearReference
    baseline = GateLinearBaseline
    initializer = GateLinearInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """As Operator's, with an x that vLLM has quantized already by its type: a QuantizedActivation has no
        hash, and supports takes none.
        """
        x = call["x"]
        return super().fingerprint(call if isinstance(x, torch.Tensor) else call | {"x": type(x)})

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the layer has no bias."""
        return super().supports(call) and call["bias"] is None

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Supported gates return FP32 logits and no bias."""
        shape = (*call["x"].shape[:-1], call["weight"].shape[0])
        return {"output": torch.empty(shape, dtype=call["out_dtype"], device="meta")}
