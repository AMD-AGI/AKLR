# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from contextlib import ExitStack
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.plugins.vllm.models.deepseek_v41.vision.vllm_modules import vllm_vision_module


class DeepseekV41VisionPatchEmbedBaseline(Baseline):
    """vLLM's DeepseekV4PatchEmbed.forward on a module of the call's sizes holding its weight and bias."""

    def run(self, patches: torch.Tensor, proj_weight: torch.Tensor, proj_bias: torch.Tensor) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.models.deepseek_v4.common.vision import DeepseekV4PatchEmbed

            config = (("vision_patch_size", patches.shape[2]), ("vision_dim", proj_weight.shape[0]))
            module = vllm_vision_module("DeepseekV4PatchEmbed", config)
            # the module is one for every call of its sizes, the weights a call's own
            module.proj.weight.data = proj_weight
            module.proj.bias.data = proj_bias
            return DeepseekV4PatchEmbed.forward(module, patches)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        tokens, (dim, features) = inputs["patches"].shape[0], inputs["proj_weight"].shape
        return {"TFLOPS": 2 * tokens * dim * features / ms / 1e9}
