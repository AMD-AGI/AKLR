# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Operators of the methods of vLLM's MoERunner that run after the fused MoE custom op."""

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.moe_runner.baseline import (
    MoERunnerRoutedScaleBaseline,
    MoERunnerZeroExpertOutputBaseline,
)
from aklr.plugins.vllm.pluggable_layers.moe_runner.initializer import (
    MoERunnerRoutedScaleInitializer,
    MoERunnerZeroExpertOutputInitializer,
)
from aklr.plugins.vllm.pluggable_layers.moe_runner.reference import (
    MoERunnerRoutedScaleReference,
    MoERunnerZeroExpertOutputReference,
)

m = Axis(name="m", description="tokens")
s = Axis(name="s", description="columns of the shared experts' output")
f = Axis(name="f", description="columns of the routed experts' output")
h = Axis(name="h", description="hidden size")


class MoERunnerRoutedScale(Operator):
    """vLLM's MoERunner._maybe_apply_routed_scale_to_output."""

    name = "vllm.moe_runner_routed_scale@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The _maybe_apply_routed_scale_to_output of vLLM's MoERunner, which MoERunner.forward calls on "
            "the outputs of the fused MoE custom op, after any shared-output all-reduce and before the routed"
            " output transform. Where routed_scale_mode is output_fp16_guard, shared_output is given and "
            "fused_output is float16, shared_output is multiplied in place by 1.0 / routed_scaling_factor; "
            "otherwise fused_output is multiplied in place by routed_scaling_factor. Nothing else is written "
            "and nothing is returned: vLLM's method returns its two arguments, the same tensors. A "
            "routed_scaling_factor of 1.0, with which vLLM's method writes nothing (every runner whose "
            "routed_scale_mode is router, as FusedMoEFactory builds it), and tensors that are not contiguous,"
            " such as fused_output cut to its unpadded columns, are left to vLLM. routed_scale_mode is the "
            "value of the runner's RoutedScaleMode, routed_scaling_factor the runner's attribute"
        ),
        inputs={
            "fused_output": Tensor(
                shape=(m, f),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                mutable=True,
                description="the routed experts' output",
            ),
            "routed_scaling_factor": Scalar(type=float, description="the runner's routed_scaling_factor"),
            "routed_scale_mode": Scalar(
                type=str,
                values=("router", "output", "output_fp16_guard"),
                description="the value of the runner's routed_scale_mode, a RoutedScaleMode",
            ),
            "shared_output": Tensor(
                shape=(m, s),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                optional=True,
                mutable=True,
                description="the shared experts' output, None for a runner without shared experts",
            ),
        },
        outputs={},
    )

    reference = MoERunnerRoutedScaleReference
    baseline = MoERunnerRoutedScaleBaseline
    initializer = MoERunnerRoutedScaleInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for a scale other than 1.0 and contiguous tensors."""
        if not super().supports(call):
            return False
        shared_output = call["shared_output"]
        return (
            call["routed_scaling_factor"] != 1.0
            and call["fused_output"].is_contiguous()
            and (shared_output is None or shared_output.is_contiguous())
        )


class MoERunnerZeroExpertOutput(Operator):
    """vLLM's MoERunner._maybe_add_zero_expert_output under a ZeroExpertRouter."""

    name = "vllm.moe_runner_zero_expert_output@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The _maybe_add_zero_expert_output of vLLM's MoERunner whose router is a ZeroExpertRouter, the "
            "last step of MoERunner.forward, after the final all-reduce and the cut to the unpadded columns: "
            "output = result + zero_expert_output, a new tensor. zero_expert_output is the router's "
            "_zero_expert_output, which its _compute_routing set for this forward; vLLM's method reads it "
            "through the router's zero_expert_output, which sets it back to None, as the caller does after a "
            "kernel. Nothing passed in is written. Other routers, a router holding no zero experts' output "
            "and tensors of two dtypes are left to vLLM"
        ),
        inputs={
            "result": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the MoE's combined, reduced output",
            ),
            "zero_expert_output": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the router's _zero_expert_output",
            ),
        },
        outputs={
            "output": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                mutable=True,
                description="result plus it",
            ),
        },
    )

    reference = MoERunnerZeroExpertOutputReference
    baseline = MoERunnerZeroExpertOutputBaseline
    initializer = MoERunnerZeroExpertOutputInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for result and zero_expert_output of one dtype."""
        return super().supports(call) and call["result"].dtype == call["zero_expert_output"].dtype

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """The sum in the dtype torch promotes the two to, also of a call left to vLLM."""
        result = call["result"]
        dtype = torch.promote_types(result.dtype, call["zero_expert_output"].dtype)
        return {"output": torch.empty(result.shape, dtype=dtype, device="meta")}
