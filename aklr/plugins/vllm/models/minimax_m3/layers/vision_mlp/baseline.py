# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import os
import tempfile
from contextlib import ExitStack
from typing import Any

import torch

from aklr.core.operator import Baseline


class VisionGeluMLPBaseline(Baseline):
    """The forward of vLLM's MiniMaxVLMultiModalProjector, of a layer of these sizes built on one GPU,
    holding the weights given: its linears' unquantized GEMMs and vLLM's GELU, as vLLM picks them. The patch
    merger's forward is the same after its merge of rows, a view.
    """

    def run(
        self,
        x: torch.Tensor,
        linear_1_weight: torch.Tensor,
        linear_2_weight: torch.Tensor,
        linear_1_bias: torch.Tensor | None,
        linear_2_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            mid, k = linear_1_weight.shape
            n = linear_2_weight.shape[0]
            layer, forward = _vllm_projector(k, mid, n, linear_1_bias is not None)
            # the layer is one for every call of its sizes, the weights a call's own
            layer.linear_1.weight.data = linear_1_weight
            layer.linear_2.weight.data = linear_2_weight
            if linear_1_bias is not None:
                layer.linear_1.bias.data = linear_1_bias
                layer.linear_2.bias.data = linear_2_bias
            return forward(layer, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the two GEMMs."""
        rows, k = inputs["x"].shape
        mid, n = inputs["linear_1_weight"].shape[0], inputs["linear_2_weight"].shape[0]
        return {"TFLOPS": 2 * rows * mid * (k + n) / ms / 1e9}


@functools.cache
def _vllm_projector(k: int, mid: int, n: int, bias: bool) -> tuple[Any, Any]:
    """A layer of vLLM's MiniMaxVLMultiModalProjector of these sizes, as one GPU holds it whole, and a
    forward that runs vLLM's own code of the class on it. Built at tensor parallel size 1 in a default config:
    where there is no group, one of a single GPU is set up.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.models.minimax_m3.common.vision_tower import MiniMaxVLMultiModalProjector
    from vllm.platforms import current_platform

    vllm_config = VllmConfig()
    with set_current_vllm_config(vllm_config):
        try:
            parallel_state.get_tp_group()
        except AssertionError:  # vLLM's way of telling there is no group
            handle, store = tempfile.mkstemp()  # the group's store: a file, for one process
            os.close(handle)
            parallel_state.init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{store}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            parallel_state.initialize_model_parallel(1, 1)
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)  # as vLLM's loader sets it while it builds a model
        try:
            layer = MiniMaxVLMultiModalProjector(
                vision_hidden_size=k,
                text_hidden_size=n,
                projector_hidden_size=mid,
                multimodal_projector_bias=bias,
                projector_hidden_act="gelu",
                prefix="vision_tower.multi_modal_projector",
            ).to(torch.get_default_device())
        finally:
            torch.set_default_dtype(default)

    def forward(layer: Any, x: torch.Tensor) -> torch.Tensor:
        with set_current_vllm_config(vllm_config):
            return MiniMaxVLMultiModalProjector.forward(layer, x)

    return layer, forward
