# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The shared expert of a DeepSeek-V4 MoE, AKLR's in the place of vLLM's DeepseekV4MLP in the servers it
is written for.
"""

from typing import Any

import torch
from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.deepseek_v4.layers.shared_expert import operator
from aklr.plugins.vllm.models.deepseek_v4.server_config import (
    dtype_disable_reasons,
    fp8_linear_disable_reasons,
)


class AklrDeepseekV4SharedExpert(DeepseekV4MLP):  # type: ignore[misc]  # vLLM's class
    """The shared expert of a bfloat16 model of block-128 fp8 linears, its forward served by AKLR: the
    kernel picked for a call, else vLLM's own.

    Its gate-up weight is in one of two layouts. vLLM preshuffles it once the weights are loaded, in the
    main model with aiter on (prepare_gateup_preshuffle sets _gateup_scale), and its forward reads it so.
    Each layout has an operator, and forward takes the one vLLM's forward would take.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        swiglu_limit: float | None = None,
        quant_config: Any = None,
        reduce_results: bool = True,
        is_sequence_parallel: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__(
            hidden_size,
            intermediate_size,
            hidden_act,
            swiglu_limit,
            quant_config,
            reduce_results,
            is_sequence_parallel,
            prefix,
        )
        self._dispatch = dispatcher(
            operator.DeepseekV4SharedExpertFp8, fallback=lambda x, *held: DeepseekV4MLP.forward(self, x)
        )
        self._dispatch_preshuffled = dispatcher(
            operator.DeepseekV4SharedExpertFp8Preshuffled,
            fallback=lambda x, *held: DeepseekV4MLP.forward(self, x),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._gateup_scale is None:
            return self._dispatch(
                x,
                self.gate_up_proj.weight,
                self.gate_up_proj.weight_scale_inv,
                self.down_proj.weight,
                self.down_proj.weight_scale_inv,
                self.act_fn.swiglu_limit,
            )
        return self._dispatch_preshuffled(
            x,
            self.gate_up_proj.weight,
            self._gateup_scale,
            self.down_proj.weight,
            self.down_proj.weight_scale_inv,
            self.act_fn.swiglu_limit,
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config. With any, the MoE is built
        with vLLM's shared expert.
        """
        reasons = dtype_disable_reasons(vllm_config) + fp8_linear_disable_reasons(vllm_config)
        if getattr(vllm_config.model_config.hf_config, "swiglu_limit", None) is None:
            reasons.append("the config has no swiglu_limit, so the activation is not clamped")
        return reasons
