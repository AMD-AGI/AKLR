# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from contextlib import ExitStack
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.plugins.vllm.models.deepseek_v41.vision.vllm_modules import vllm_vision_module

# the vision heads of the config the module is built from: any divide a single GPU, so w1 and w2 are whole
_HEADS = 1


class DeepseekV41VisionMLPBaseline(Baseline):
    """vLLM's DeepseekV4VisionMLP.forward on a module of the call's sizes holding its weights."""

    def run(self, x: torch.Tensor, w1_weight: torch.Tensor, w2_weight: torch.Tensor) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.models.deepseek_v4.common.vision import DeepseekV4VisionMLP

            config = (
                ("vision_dim", x.shape[1]),
                ("vision_inter_dim", w2_weight.shape[1]),
                ("vision_n_heads", _HEADS),
            )
            module = vllm_vision_module("DeepseekV4VisionMLP", config)
            # the module is one for every call of its sizes, the weights a call's own
            module.w1.weight.data = w1_weight
            module.w2.weight.data = w2_weight
            return DeepseekV4VisionMLP.forward(module, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """w1's and w2's multiply-adds, two FLOPs each."""
        tokens = inputs["x"].shape[0]
        weights = inputs["w1_weight"].numel() + inputs["w2_weight"].numel()
        return {"TFLOPS": 2 * tokens * weights / ms / 1e9}
