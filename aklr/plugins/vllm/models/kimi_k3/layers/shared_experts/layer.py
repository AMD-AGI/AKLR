# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The shared experts of a Kimi-K3 latent-MoE layer, AKLR's in the place of the KimiMLP that vLLM's KimiMoE
builds for them, in the servers it is written for.
"""

from typing import Any

import torch
from vllm import envs
from vllm.models.kimi_k3.amd.linear import KimiMLP

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.kimi_k3.layers.shared_experts import operator


class AklrKimiK3SharedExperts(KimiMLP):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """The shared experts of SiTU with a soft-clipped up projection, their forward served by AKLR: the
    kernel picked for a call, else vLLM's own. A call the operator does not take, such as the activated
    input of the merged MoE front or a quantized layer, is vLLM's too.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.KimiK3SharedExperts,
            fallback=lambda x, *held: KimiMLP.forward(self, x),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # a quantized linear may have no weight: None, which the operator does not take
        return self._dispatch(
            x,
            getattr(self.gate_up_proj, "weight", None),
            getattr(self.down_proj, "weight", None),
            self.act_fn.beta,
            self.act_fn.linear_beta,
            self.down_proj.reduce_results,
            self.gate_up_proj.quant_method.__class__.__name__,
            self.down_proj.quant_method.__class__.__name__,
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config, such as "the model's
        hidden_act is silu, not situ". With any, the MoE is built with vLLM's KimiMLP.
        """
        config = vllm_config.model_config.hf_text_config
        reasons = []
        if config.hidden_act != "situ":
            reasons.append(f"the model's hidden_act is {config.hidden_act}, not situ")
        if config.activation_situ_linear_beta is None:
            reasons.append("the model has no activation_situ_linear_beta")
        if vllm_config.lora_config is not None:
            reasons.append("LoRA is on, which adds to the layers' outputs")
        if envs.VLLM_BATCH_INVARIANT:
            reasons.append("VLLM_BATCH_INVARIANT is on")
        return reasons
