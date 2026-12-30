# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from contextlib import ExitStack
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.plugins.vllm.models.deepseek_v41.vision.vllm_modules import vllm_vision_module

# the vision heads of the config the module is built from: any divide a single GPU, so w1 and w2 are whole
_HEADS = 1


def merged_rows(n_vit_h: int, n_vit_w: int, downsample_ratio: int) -> int:
    """The rows the aligner makes of an n_vit_h x n_vit_w grid: one for each cell of the padded grid."""
    return math.ceil(n_vit_h / downsample_ratio) * math.ceil(n_vit_w / downsample_ratio)


class DeepseekV41AlignerBaseline(Baseline):
    """vLLM's DeepseekV4Aligner.forward on a module of the call's sizes holding its weights and biases."""

    def run(
        self,
        x: torch.Tensor,
        n_vit_h: int,
        n_vit_w: int,
        w1_weight: torch.Tensor,
        w1_bias: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_bias: torch.Tensor,
        downsample_ratio: int,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.models.deepseek_v4.common.vision import DeepseekV4Aligner

            config = (
                ("vision_dim", x.shape[1]),
                ("vision_downsample_ratio", downsample_ratio),
                ("hidden_size", w2_weight.shape[0]),
                ("vision_n_heads", _HEADS),
            )
            module = vllm_vision_module("DeepseekV4Aligner", config)
            # the module is one for every call of its sizes, the weights a call's own
            module.w1.weight.data = w1_weight
            module.w1.bias.data = w1_bias
            module.w2.weight.data = w2_weight
            module.w2.bias.data = w2_bias
            return DeepseekV4Aligner.forward(module, x, n_vit_h, n_vit_w)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """w1's and w2's multiply-adds over the rows made, two FLOPs each."""
        rows = merged_rows(inputs["n_vit_h"], inputs["n_vit_w"], inputs["downsample_ratio"])
        weights = inputs["w1_weight"].numel() + inputs["w2_weight"].numel()
        return {"TFLOPS": 2 * rows * weights / ms / 1e9}
