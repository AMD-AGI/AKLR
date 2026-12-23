# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import ZeroExpertRouter
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.moe_runner import operator


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.fused_moe.runner.moe_runner.MoERunner", version="==0.35.0"
)
class AklrMoERunner(MoERunner):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's MoERunner with two steps of its forward served by AKLR, each the kernel picked for a call the
    operator supports, else vLLM's own method: the routed scale, applied in place, and the zero experts'
    output added. vLLM's subclasses of MoERunner keep their own class.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # under torch.compile the dispatcher's custom op leaves out shared_output where it is None
        def vllm_routed_scale(
            fused_output: torch.Tensor,
            routed_scaling_factor: float,
            routed_scale_mode: str,
            shared_output: torch.Tensor | None = None,
        ) -> None:
            MoERunner._maybe_apply_routed_scale_to_output(self, shared_output, fused_output)

        def vllm_zero_expert_output(result: torch.Tensor, zero_expert_output: torch.Tensor) -> torch.Tensor:
            return MoERunner._maybe_add_zero_expert_output(self, result)  # type: ignore[no-any-return]  # vLLM's

        self._dispatch_routed_scale = dispatcher(operator.MoERunnerRoutedScale, fallback=vllm_routed_scale)
        self._dispatch_zero_expert_output = dispatcher(
            operator.MoERunnerZeroExpertOutput, fallback=vllm_zero_expert_output
        )

    def _maybe_apply_routed_scale_to_output(
        self,
        shared_output: torch.Tensor | None,
        fused_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        call = (fused_output, self.routed_scaling_factor, self.routed_scale_mode.value, shared_output)
        # A scale of 1.0 writes nothing; vLLM keeps it, and strided tensors, out of the custom op.
        if not operator.MoERunnerRoutedScale.supports(
            operator.MoERunnerRoutedScale.definition.bind(call, {})
        ):
            return MoERunner._maybe_apply_routed_scale_to_output(  # type: ignore[no-any-return]  # vLLM's method
                self, shared_output, fused_output
            )
        # the operator writes one of the two in place; vLLM's method returns both, the same tensors
        self._dispatch_routed_scale(*call)
        return shared_output, fused_output

    def _maybe_add_zero_expert_output(self, result: torch.Tensor) -> torch.Tensor:
        zero_expert_output = (
            self.router._zero_expert_output if isinstance(self.router, ZeroExpertRouter) else None
        )
        call = (result, zero_expert_output)
        # without a ZeroExpertRouter holding its output, vLLM's method returns result or fails as it does
        if not operator.MoERunnerZeroExpertOutput.supports(
            operator.MoERunnerZeroExpertOutput.definition.bind(call, {})
        ):
            return MoERunner._maybe_add_zero_expert_output(self, result)  # type: ignore[no-any-return]  # vLLM's
        output = self._dispatch_zero_expert_output(*call)
        # what reading the router's zero_expert_output does, which a kernel's call leaves to its caller
        self.router._zero_expert_output = None
        return output  # type: ignore[no-any-return]  # the dispatcher returns the output
