# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The dense MLP of a GLM-5.3 decoder layer, AKLR's in the place of vLLM's DeepseekV2MLP in the servers it is
written for: the first first_k_dense_replace layers, which have no MoE.
"""

from typing import Any

import torch
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP
from vllm.platforms.rocm import on_gfx942, on_gfx950

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.glm53.layers.mlp import operator
from aklr.plugins.vllm.models.glm53.server_config import fp8_weights_disable_reasons


class AklrGlm53MLPFp8(DeepseekV2MLP):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """The dense MLP of fp8 weights with a scale per 128 x 128 block, its forward served by AKLR: the kernel
    picked for a call, else vLLM's own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.Glm53MLPFp8, fallback=lambda x, *held: DeepseekV2MLP.forward(self, x)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(
            x,
            self.gate_up_proj.weight,
            self.gate_up_proj.weight_scale_inv,
            self.down_proj.weight,
            self.down_proj.weight_scale_inv,
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config, such as "the GPU is not gfx942
        or gfx950". With any, the server is built with vLLM's MLP.

        Here: the weights are not fp8 with a scale per 128 x 128 block, a dense layer's linear is left
        unquantized by the checkpoint, the GPU is another, where vLLM may lay the weights out otherwise
        (gfx1250 shuffles them), or aiter's linears are off: vLLM's own quantization of an input then scales
        e4m3fnuz to 224, aiter's to 240.
        """
        reasons = fp8_weights_disable_reasons(vllm_config)
        if not reasons:
            quant = vllm_config.quant_config
            dense_layers = range(vllm_config.model_config.hf_config.first_k_dense_replace)
            prefixes = [
                f"model.layers.{index}.mlp.{linear}"
                for index in dense_layers
                for linear in ("gate_up_proj", "down_proj")
            ]
            reasons += [
                f"the checkpoint leaves {prefix} unquantized"
                for prefix in prefixes
                if is_layer_skipped(
                    prefix=prefix,
                    ignored_layers=quant.ignored_layers,
                    fused_mapping=quant.packed_modules_mapping,
                    match_mode=quant.ignored_layers_match_mode,
                )
            ]
        if not (on_gfx942() or on_gfx950()):
            reasons.append("the GPU is not gfx942 or gfx950")
        if not rocm_aiter_ops.is_linear_fp8_enabled():
            reasons.append("aiter's linears are off, VLLM_ROCM_USE_AITER=1 is required")
        return reasons
