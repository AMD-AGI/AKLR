# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The routed output transform of a Kimi-K3 latent-MoE layer, AKLR's in the place of the
KimiRoutedOutputTransform that vLLM's KimiMoE builds, in the servers it is written for.
"""

from typing import Any

import torch
from vllm import envs
from vllm.models.kimi_k3.amd.linear import KimiRoutedOutputTransform

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.kimi_k3.layers.routed_output_transform import operator


class AklrKimiRoutedOutputTransform(KimiRoutedOutputTransform):  # type: ignore[misc]  # vLLM's class
    """The routed experts' latent norm and up projection, their forward served by AKLR: the kernel picked
    for a call, else vLLM's own. It holds vLLM's norm and up_proj and its row_sharded, which vLLM's MoE
    runner and specialized decode read directly where they do not call forward.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.KimiRoutedOutputTransform,
            fallback=lambda hidden_states, *held: KimiRoutedOutputTransform.forward(self, hidden_states),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        norm = self.norm
        # a quantized linear may have no weight: None, which the operator does not take
        return self._dispatch(
            hidden_states,
            getattr(self.up_proj, "weight", None),
            self.row_sharded,
            self.up_proj.quant_method.__class__.__name__,
            None if norm is None else norm.weight,
            None if norm is None else norm.variance_epsilon,
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config, such as "tensor parallel size 8
        row-shards routed_expert_up_proj". With any, the MoE is built with vLLM's KimiRoutedOutputTransform.
        """
        config = vllm_config.model_config.hf_text_config
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        reasons = []
        if config.routed_expert_hidden_size is None:
            reasons.append("the model's MoE is not latent: it has no routed_expert_hidden_size")
        # KimiMoE's shard_up_proj, which builds a ColumnParallelLinear whose forward all-gathers its output
        if (
            tp_size > 1
            and config.hidden_size % tp_size == 0
            and config.num_shared_experts is not None
            and config.routed_scaling_factor == 1.0
        ):
            reasons.append(f"tensor parallel size {tp_size} row-shards routed_expert_up_proj")
        if vllm_config.lora_config is not None:
            reasons.append("LoRA is on, which adds to the layers' outputs")
        if envs.VLLM_BATCH_INVARIANT:
            reasons.append("VLLM_BATCH_INVARIANT is on")
        return reasons
