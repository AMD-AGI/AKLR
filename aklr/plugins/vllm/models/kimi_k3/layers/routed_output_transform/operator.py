# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.routed_output_transform.baseline import (
    KimiRoutedOutputTransformBaseline,
)
from aklr.plugins.vllm.models.kimi_k3.layers.routed_output_transform.initializer import (
    KimiRoutedOutputTransformInitializer,
)
from aklr.plugins.vllm.models.kimi_k3.layers.routed_output_transform.reference import (
    KimiRoutedOutputTransformReference,
)

BF16 = (torch.bfloat16,)

m = Axis(name="m", description="tokens")
latent = Axis(name="latent", description="the routed experts' latent size, routed_expert_hidden_size")
h = Axis(name="h", description="hidden size")


class KimiRoutedOutputTransform(Operator):
    """The output transform of a Kimi-K3 latent-MoE layer on one GPU: the forward of the
    KimiRoutedOutputTransform that vLLM's KimiMoE builds, from the routed experts' latent output to the
    hidden size, which the MoE runner adds to the shared experts' output.
    """

    name = "vllm.kimi_k3_routed_output_transform@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "output = up(norm(hidden_states)): the forward of vLLM's KimiRoutedOutputTransform"
            " (vllm/models/kimi_k3/amd/linear.py) as KimiMoE builds it with a replicated, unquantized"
            " routed_expert_up_proj (row_sharded False). norm is vLLM's RMSNorm, routed_expert_norm,"
            " present when the model's latent_moe_use_norm is set: x / sqrt(mean(x^2) + norm_eps) in"
            " float32, rounded to bf16, times norm_weight, rounded to bf16, as vLLM's ir.ops.rms_norm"
            " computes it; without it the projection takes hidden_states as they are. up is"
            " hidden_states' rows times up_weight.T, rounded to bf16, with no bias. hidden_states is"
            " forward's argument, the latent output the MoE runner has already all-reduced over the GPUs;"
            " the rest is what the layer holds: up_proj.weight, row_sharded, up_proj.quant_method and"
            " norm.weight and norm.variance_epsilon, the last two None without a norm. Not taken: a"
            " row-sharded ColumnParallelLinear, whose forward all-gathers the output over the GPUs, and a"
            " quantized up_proj"
        ),
        inputs={
            "hidden_states": Tensor(
                shape=(m, latent),
                dtypes=BF16,
                description="forward's argument: the routed experts' latent output, a row a token",
            ),
            "up_weight": Tensor(shape=(h, latent), dtypes=BF16, description="up_proj.weight, whole"),
            "row_sharded": Scalar(
                type=bool,
                values=(False,),
                description="row_sharded: whether up_proj is a ColumnParallelLinear holding this GPU's rows",
            ),
            "up_quant_method": Scalar(
                type=str,
                values=("UnquantizedLinearMethod",),
                description="the class name of up_proj.quant_method; a quantized layer is not taken",
            ),
            "norm_weight": Tensor(
                shape=(latent,),
                dtypes=BF16,
                description="norm.weight; None when the layer has no norm",
                optional=True,
            ),
            "norm_eps": Scalar(
                type=float,
                description="norm.variance_epsilon; None when the layer has no norm",
                optional=True,
            ),
        },
        outputs={
            "output": Tensor(
                shape=(m, h),
                dtypes=BF16,
                description="the routed experts' output at the hidden size, a new tensor",
                mutable=True,
            ),
        },
    )

    reference = KimiRoutedOutputTransformReference
    baseline = KimiRoutedOutputTransformBaseline
    initializer = KimiRoutedOutputTransformInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and norm_weight and norm_eps both given or both None."""
        if not super().supports(call):
            return False
        return (call["norm_weight"] is None) == (call["norm_eps"] is None)
