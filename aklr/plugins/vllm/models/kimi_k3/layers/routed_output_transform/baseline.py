# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import os
import tempfile
from contextlib import ExitStack
from typing import Any

import torch

from aklr.core.operator import Baseline

# Where vLLM's layer is built: its own weights are replaced by a call's at once, so they take no GPU memory.
HOST = torch.device("cpu")


class KimiRoutedOutputTransformBaseline(Baseline):
    """vLLM's KimiRoutedOutputTransform.forward on a layer of vLLM's built as KimiMoE builds it with a
    replicated up projection, for the call's sizes and norm on one GPU, holding the call's weights. Which
    GEMM and which RMSNorm kernel vLLM runs are its own picks, by the GPU and the server's environment.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        up_weight: torch.Tensor,
        row_sharded: bool,
        up_quant_method: str,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float | None = None,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.config import set_current_vllm_config
            from vllm.models.kimi_k3.amd.linear import (
                KimiRoutedOutputTransform,
            )

            hidden, latent = up_weight.shape
            layer, vllm_config = _vllm_routed_output_transform(latent, hidden, norm_eps)
            layer.up_proj.weight.data = up_weight
            if layer.norm is not None:
                layer.norm.weight.data = norm_weight
            with set_current_vllm_config(vllm_config):
                # vLLM's class's own function: where AKLR's plugin has vLLM build its subclass, not
                # AKLR's forward
                return KimiRoutedOutputTransform.forward(layer, hidden_states)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the up projection."""
        flops = 2 * inputs["hidden_states"].shape[0] * inputs["up_weight"].numel()
        return {"TFLOPS": flops / ms / 1e9}


@functools.cache
def _vllm_routed_output_transform(latent: int, hidden: int, norm_eps: float | None) -> tuple[Any, Any]:
    """A KimiRoutedOutputTransform of vLLM's of these sizes, built in bf16 on HOST as KimiMoE builds it with
    a replicated up projection, with an RMSNorm of norm_eps or none, and the config it is built under. vLLM
    asks which GPU of the model's the process is: where there is no group, one of a single GPU is set up.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.models.kimi_k3.amd.linear import KimiRoutedOutputTransform
    from vllm.platforms import current_platform

    prefix = "model.layers.1.block_sparse_moe"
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
            with HOST:
                norm = None if norm_eps is None else RMSNorm(latent, eps=norm_eps)
                up_proj = ReplicatedLinear(
                    latent,
                    hidden,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.routed_expert_up_proj",
                )
                layer = KimiRoutedOutputTransform(norm, up_proj, row_sharded=False)
        finally:
            torch.set_default_dtype(default)
    return layer, vllm_config
