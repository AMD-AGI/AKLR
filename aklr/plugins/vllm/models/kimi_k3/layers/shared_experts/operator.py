# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.shared_experts.baseline import KimiK3SharedExpertsBaseline
from aklr.plugins.vllm.models.kimi_k3.layers.shared_experts.initializer import KimiK3SharedExpertsInitializer
from aklr.plugins.vllm.models.kimi_k3.layers.shared_experts.reference import KimiK3SharedExpertsReference

BF16 = (torch.bfloat16,)
UNQUANTIZED = ("UnquantizedLinearMethod",)

m = Axis(name="m", description="tokens")
k = Axis(name="k", description="hidden size")
k_in = Axis(
    name="k_in",
    description="x's columns: k for hidden states, i for an input the merged MoE front has already activated",
)
g = Axis(name="g", description="rows of gate_up_weight on this GPU: its gate rows, then its up rows")
i = Axis(name="i", description="the shared experts' intermediate size on this GPU")


def _quant_method(layer: str) -> Scalar:
    return Scalar(
        type=str,
        values=UNQUANTIZED,
        description=f"the class name of {layer}.quant_method; a quantized or transformed layer is not taken",
    )


class KimiK3SharedExperts(Operator):
    """The shared experts of a Kimi-K3 latent-MoE layer on one GPU of a tensor-parallel server: the forward
    of the KimiMLP that vLLM's KimiMoE builds for them, from the hidden states to this GPU's partial, which
    the MoE adds to the routed experts' output before its all-reduce.
    """

    name = "vllm.kimi_k3_shared_experts@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "output = down(situ(gate, up)) with gate, up = x @ gate_up_weight.T split in two halves, each"
            " linear rounded to bf16: the forward of vLLM's KimiMLP (vllm/models/kimi_k3/amd/linear.py) as"
            " KimiMoE builds it for the shared experts, with unquantized weights and reduce_results False."
            " situ(gate, up) = beta tanh(gate / beta) sigmoid(gate) linear_beta tanh(up / linear_beta),"
            " computed in float32 and rounded to bf16, as vLLM's SituAndMul does it; output = that @"
            " down_weight.T, this GPU's partial, which no collective sums. x is forward's argument, the rest"
            " what the layer holds: gate_up_proj.weight, down_proj.weight, act_fn.beta, act_fn.linear_beta,"
            " down_proj.reduce_results and the two quant_methods. Not taken: an x of other than k columns"
            " (the activated input the merged MoE front passes, which vLLM only down-projects), a quantized"
            " layer, reduce_results True"
        ),
        inputs={
            "x": Tensor(shape=(m, k_in), dtypes=BF16, description="forward's argument, a row a token"),
            "gate_up_weight": Tensor(
                shape=(g, k),
                dtypes=BF16,
                description="gate_up_proj.weight: this GPU's gate rows, then up rows",
            ),
            "down_weight": Tensor(
                shape=(k, i), dtypes=BF16, description="down_proj.weight: this GPU's columns"
            ),
            "beta": Scalar(type=float, description="act_fn.beta: the gate's soft clip"),
            "linear_beta": Scalar(
                type=float, description="act_fn.linear_beta: the up projection's soft clip"
            ),
            "reduce_results": Scalar(
                type=bool,
                values=(False,),
                description="down_proj.reduce_results: whether forward all-reduces the output over the GPUs",
            ),
            "gate_up_quant_method": _quant_method("gate_up_proj"),
            "down_quant_method": _quant_method("down_proj"),
        },
        outputs={
            "output": Tensor(
                shape=(m, k),
                dtypes=BF16,
                description="this GPU's partial of the shared experts",
                mutable=True,
            ),
        },
    )

    reference = KimiK3SharedExpertsReference
    baseline = KimiK3SharedExpertsBaseline
    initializer = KimiK3SharedExpertsInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and x has the hidden size's columns and gate_up_weight a gate and an up row for
        each column of down_weight.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return sizes["k_in"] == sizes["k"] and sizes["g"] == 2 * sizes["i"]
