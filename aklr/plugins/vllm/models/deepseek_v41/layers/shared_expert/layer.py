# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The shared expert of a DeepSeek-V4.1 MoE, AKLR's in the place of vLLM's DeepseekV4MLP in the servers it
is written for.
"""

from typing import Any

import torch
from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.deepseek_v41.layers.shared_expert import operator
from aklr.plugins.vllm.models.deepseek_v41.server_config import (
    dtype_disable_reasons,
    lora_disable_reasons,
    mxfp8_linear_disable_reasons,
)


class AklrDeepseekV41SharedExpert(DeepseekV4MLP):  # type: ignore[misc]  # vLLM's class
    """The shared expert of a bfloat16 model of MXFP8 linears of 32 x 32 blocks, its forward served by
    AKLR: the kernel picked for a call, else vLLM's own.

    DeepSeek-V4.1 never runs vLLM's prepare_gateup_preshuffle, so forward takes vLLM's path of the two
    linears. Each linear's kernel preshuffles its weight once the weights are loaded where aiter has tuned
    its GEMM for the shape (weight_preshuffled), and forward hands the operator what each GEMM reads.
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
            operator.DeepseekV41SharedExpertMxfp8, fallback=lambda x, *held: DeepseekV4MLP.forward(self, x)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up_preshuffled = getattr(self.gate_up_proj, "weight_preshuffled", None)
        down_preshuffled = getattr(self.down_proj, "weight_preshuffled", None)
        return self._dispatch(
            x,
            self.gate_up_proj.weight if gate_up_preshuffled is None else gate_up_preshuffled,
            self.gate_up_proj.weight_scale,
            gate_up_preshuffled is not None,
            self.down_proj.weight if down_preshuffled is None else down_preshuffled,
            self.down_proj.weight_scale,
            down_preshuffled is not None,
            self.act_fn.swiglu_limit,
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config. With any, the MoE is built
        with vLLM's shared expert.
        """
        reasons = (
            dtype_disable_reasons(vllm_config)
            + lora_disable_reasons(vllm_config)
            + mxfp8_linear_disable_reasons(vllm_config)
        )
        if vllm_config.kernel_config.moe_backend == "aiter_mega_moe":
            reasons.append(
                "the MoE backend is aiter_mega_moe, whose mHC seam can hand the shared expert its input"
                " already quantized"
            )
        if getattr(vllm_config.model_config.hf_config, "swiglu_limit", None) is None:
            reasons.append("the config has no swiglu_limit, so the activation is not clamped")
        return reasons
