# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The two GELU MLPs of MiniMax-M3's vision tower, AKLR's in the place of vLLM's MiniMaxVLMultiModalProjector
and MiniMaxVLPatchMerger where each GPU holds them whole: at tensor parallel size 1, or with the vision
encoder data parallel.
"""

from typing import Any

import torch
from vllm import envs
from vllm.models.minimax_m3.common.vision_tower import MiniMaxVLMultiModalProjector, MiniMaxVLPatchMerger

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.minimax_m3.layers.vision_mlp import operator


def _config_disable_reasons(vllm_config: Any) -> list[str]:
    """Reasons why the operator's MLP is not the one vLLM builds of this config: the weights are quantized,
    split over GPUs, not bf16, or the activation is not the exact GELU.
    """
    model_config = vllm_config.model_config
    reasons = []
    if envs.VLLM_BATCH_INVARIANT:
        reasons.append("VLLM_BATCH_INVARIANT is on")
    if vllm_config.quant_config is not None:
        reasons.append(f"the checkpoint is quantized ({vllm_config.quant_config.get_name()})")
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    tp_mode = model_config.multimodal_config.mm_encoder_tp_mode
    if tp_size > 1 and tp_mode != "data":
        reasons.append(
            f"tensor parallel size {tp_size} splits the MLP over GPUs and sums it, --mm-encoder-tp-mode"
            f" data is required, not {tp_mode}"
        )
    if model_config.dtype != torch.bfloat16:
        reasons.append(f"the model's dtype is {model_config.dtype}, not bfloat16")
    activation = getattr(model_config.hf_config.vision_config, "projector_hidden_act", "gelu")
    if activation.lower() != "gelu":
        reasons.append(f"the projector's activation is {activation}, not gelu")
    return reasons


class AklrMiniMaxVLMultiModalProjector(MiniMaxVLMultiModalProjector):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's MiniMaxVLMultiModalProjector with forward served by AKLR: the kernel picked for a call, else
    vLLM's own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.VisionGeluMLP, fallback=lambda x, *held: MiniMaxVLMultiModalProjector.forward(self, x)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(
            x, self.linear_1.weight, self.linear_2.weight, self.linear_1.bias, self.linear_2.bias
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config, such as "the checkpoint is
        quantized". With any, the server is built with vLLM's projector.
        """
        return _config_disable_reasons(vllm_config)


class AklrMiniMaxVLPatchMerger(MiniMaxVLPatchMerger):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's MiniMaxVLPatchMerger with forward served by AKLR: the kernel picked for a call, else vLLM's
    own. The operator takes the rows vLLM's forward merges, each spatial_merge_size ** 2 patches side by side.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        def native(merged: torch.Tensor, *held: torch.Tensor | None) -> torch.Tensor:
            # vLLM's forward merges the patches itself, so it is given them unmerged
            patches = merged.reshape(-1, merged.shape[-1] // self.spatial_merge_size**2)
            return MiniMaxVLPatchMerger.forward(self, patches)

        self._dispatch = dispatcher(operator.VisionGeluMLP, fallback=native)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # vLLM's merge: (N, text_hidden_size) -> (N // spatial_merge_size ** 2, the rest)
        merged = x.reshape(x.shape[0] // (self.spatial_merge_size**2), -1)
        return self._dispatch(
            merged, self.linear_1.weight, self.linear_2.weight, self.linear_1.bias, self.linear_2.bias
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config, such as "the checkpoint is
        quantized". With any, the server is built with vLLM's patch merger.
        """
        return _config_disable_reasons(vllm_config)
