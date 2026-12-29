# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.mamba_mixer2.baseline import Mixer2RMSNormGatedBaseline
from aklr.plugins.vllm.custom_ops.mamba_mixer2.initializer import Mixer2RMSNormGatedInitializer
from aklr.plugins.vllm.custom_ops.mamba_mixer2.reference import Mixer2RMSNormGatedReference

m = Axis(name="m", description="tokens")
k = Axis(name="k", description="this rank's hidden size: the layer's full_hidden_size / tp_size")


class Mixer2RMSNormGated(DistOperator):
    """vLLM's Mixer2RMSNormGated, Mamba2's gated RMSNorm, on one rank of its TP group."""

    name = "vllm.mixer2_rms_norm_gated@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = weight * RMSNorm(x * silu(gate)) over each group_size columns of the layer's full"
            " hidden size, eps variance_epsilon: the forward of vLLM's Mixer2RMSNormGated. x * silu(gate) is"
            " in float32, rounded to x's dtype before weight; without use_rms_norm, out = x * silu(gate) in"
            " x's dtype and there is no weight. A rank holds k = n_groups * group_size / tp_size columns."
            " With one group over tp_size > 1 ranks the ranks sum their squares (vLLM's TP all-reduce); where"
            " tp_size divides n_groups each rank normalizes its own groups. The ranks are torch.distributed's"
            " group, which is the layer's TP group: tp_size is the number of ranks. Left to vLLM: n_groups"
            " that tp_size does not divide, which vLLM all-gathers and MambaMixer2 does not build, and"
            " another tp_size. x and gate are forward's arguments, the rest the layer's; weight, None"
            " without use_rms_norm, is moved last"
        ),
        inputs={
            "x": Tensor(
                shape=(m, k),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the SSM's output, this rank's columns",
            ),
            "gate": Tensor(
                shape=(m, k),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gate, this rank's columns",
            ),
            "tp_size": Scalar(type=int, description="the layer's tp_size: the number of ranks"),
            "n_groups": Scalar(type=int, description="the layer's n_groups, of the full hidden size"),
            "group_size": Scalar(type=int, description="the layer's group_size: the columns of a group"),
            "variance_epsilon": Scalar(type=float, description="the layer's variance_epsilon"),
            "use_rms_norm": Scalar(type=bool, description="the layer's use_rms_norm"),
            "weight": Tensor(
                shape=(k,),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                optional=True,
                description="the layer's weight, this rank's part; None without use_rms_norm",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, k),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gated norm",
                mutable=True,
            ),
        },
    )

    reference = Mixer2RMSNormGatedReference
    baseline = Mixer2RMSNormGatedBaseline
    initializer = Mixer2RMSNormGatedInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As DistOperator's, for tensors of one dtype and groups that tile the full hidden size."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        tp_size, n_groups, group_size = call["tp_size"], call["n_groups"], call["group_size"]
        dtypes = {value.dtype for value in call.values() if isinstance(value, torch.Tensor)}
        return (
            len(dtypes) == 1
            and (call["weight"] is not None) == call["use_rms_norm"]
            and tp_size == sizes["ranks"]
            and n_groups > 0
            and n_groups * group_size == sizes["k"] * tp_size
            and (n_groups == 1 or n_groups % tp_size == 0)
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """out of x's shape, in the dtype vLLM's weight * x gives: x's without a weight."""
        x, weight = call["x"], call["weight"]
        dtype = (
            x.dtype
            if weight is None or not call["use_rms_norm"]
            else torch.promote_types(weight.dtype, x.dtype)
        )
        return {"out": torch.empty(x.shape, dtype=dtype, device="meta")}
