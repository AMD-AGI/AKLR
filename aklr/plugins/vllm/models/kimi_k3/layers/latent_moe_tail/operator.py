# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.latent_moe_tail.baseline import (
    KimiK3LatentMoETailBaseline,
    KimiK3LatentUpProjBaseline,
)
from aklr.plugins.vllm.models.kimi_k3.layers.latent_moe_tail.initializer import (
    KimiK3LatentMoETailInitializer,
    KimiK3LatentUpProjInitializer,
)
from aklr.plugins.vllm.models.kimi_k3.layers.latent_moe_tail.reference import (
    KimiK3LatentMoETailReference,
    KimiK3LatentUpProjReference,
)
from aklr.plugins.vllm.models.kimi_k3.layout import is_dense

m = Axis(name="m", description="tokens")
h = Axis(name="h", description="hidden size")
latent = Axis(name="latent", description="the routed experts' width")
columns = Axis(name="columns", description="the hidden columns this rank projects to")


class KimiK3LatentMoETail(DistOperator):
    """The end of a latent MoE layer of Kimi-K3."""

    name = "vllm.kimi_k3_latent_moe_tail@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "latent = the sum of fused_output over the ranks, in bf16. normed = latent *"
            " rsqrt(mean(latent ** 2) + eps) * norm_weight, rounded to bf16, and normed @ up_weight.T"
            " is added in float32 to this rank's columns of shared_output, rank * columns and on, and"
            " rounded to bf16. out = the sum of shared_output over the ranks, the same on every rank."
            " This is vLLM's ROCmLatentMoERunner._shard_up_proj_tail"
            " (vllm/models/kimi_k3/amd/latent_moe_runner.py)"
        ),
        inputs={
            "fused_output": Tensor(
                shape=(m, latent),
                dtypes=(torch.bfloat16,),
                description="this rank's part of the routed experts' output",
            ),
            "shared_output": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="this rank's part of the shared experts' output",
                mutable=True,
            ),
            "up_weight": Tensor(
                shape=(columns, latent),
                dtypes=(torch.bfloat16,),
                description="this rank's rows of up_proj.weight",
            ),
            "norm_weight": Tensor(
                shape=(latent,), dtypes=(torch.bfloat16,), description="routed_expert_norm.weight"
            ),
            "eps": Scalar(type=float, description="routed_expert_norm.variance_epsilon"),
        },
        outputs={
            "out": Tensor(
                shape=(m, h), dtypes=(torch.bfloat16,), description="the MoE's output", mutable=True
            ),
        },
    )

    reference = KimiK3LatentMoETailReference
    baseline = KimiK3LatentMoETailBaseline
    initializer = KimiK3LatentMoETailInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every tensor is contiguous."""
        return super().supports(call) and is_dense(call)


class KimiK3LatentUpProj(Operator):
    """What the end of a latent MoE layer of Kimi-K3 computes between its two sums over the ranks."""

    name = "vllm.kimi_k3_latent_up_proj@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "normed = latent * rsqrt(mean(latent ** 2) + eps) * norm_weight, rounded to bf16, and"
            " normed @ up_weight.T is added in float32 to hidden_shard, and rounded to bf16. This is"
            " what vLLM's ROCmLatentMoERunner._shard_up_proj_tail"
            " (vllm/models/kimi_k3/amd/latent_moe_runner.py) runs between its all-reduces"
        ),
        inputs={
            "latent": Tensor(
                shape=(m, latent),
                dtypes=(torch.bfloat16,),
                description="the routed experts' output, summed over the GPUs",
            ),
            "hidden_shard": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16,),
                description="this rank's columns of its shared experts' output, a slice of wider rows",
                mutable=True,
            ),
            "up_weight": Tensor(
                shape=(columns, latent),
                dtypes=(torch.bfloat16,),
                description="this rank's rows of up_proj.weight",
            ),
            "norm_weight": Tensor(
                shape=(latent,), dtypes=(torch.bfloat16,), description="routed_expert_norm.weight"
            ),
            "eps": Scalar(type=float, description="routed_expert_norm.variance_epsilon"),
        },
        outputs={
            "normed": Tensor(
                shape=(m, latent), dtypes=(torch.bfloat16,), description="the normed rows", mutable=True
            ),
        },
    )

    reference = KimiK3LatentUpProjReference
    baseline = KimiK3LatentUpProjBaseline
    initializer = KimiK3LatentUpProjInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether the tensors are contiguous, hidden_shard but for the distance between its rows."""
        return super().supports(call) and is_dense(call, hidden_shard=1)
