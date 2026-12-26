# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import os
import tempfile
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline

# Where vLLM's layers are built: their weights are replaced by a call's at once, so they take no GPU memory.
HOST = torch.device("cpu")


class GDNOutputProjectionBaseline(Baseline):
    """vLLM's QwenGatedDeltaNetAttention._output_projection on the norm and out_proj of vLLM's that the
    layer builds, an RMSNormGated and a RowParallelLinear for the call's sizes, eps and gate on one GPU,
    holding the call's weights. The method reads only those two. Which RMSNormGated path and which GEMM vLLM
    runs are its own picks, by the GPU and the server's environment.
    """

    def run(
        self,
        core_attn_out: torch.Tensor,
        z: torch.Tensor,
        norm_weight: torch.Tensor,
        out_weight: torch.Tensor,
        norm_eps: float,
        norm_activation: str,
        norm_before_gate: bool,
        tp_size: int,
        out_proj_class: str,
        out_quant_method: str,
        norm_group_size: int | None = None,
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
            from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
                QwenGatedDeltaNetAttention,
            )

            hidden, value_dim = out_weight.shape
            layer, vllm_config = _vllm_norm_and_out_proj(
                value_dim, hidden, norm_weight.shape[0], norm_eps, norm_activation
            )
            layer.norm.weight.data = norm_weight
            layer.out_proj.weight.data = out_weight
            with set_current_vllm_config(vllm_config):
                return QwenGatedDeltaNetAttention._output_projection(layer, core_attn_out, z)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the projection."""
        flops = 2 * inputs["core_attn_out"].shape[0] * inputs["out_weight"].numel()
        return {"TFLOPS": flops / ms / 1e9}


@functools.cache
def _vllm_norm_and_out_proj(
    value_dim: int, hidden: int, head_v_dim: int, eps: float, activation: str
) -> tuple[Any, Any]:
    """vLLM's RMSNormGated and RowParallelLinear built in bf16 on HOST as QwenGatedDeltaNetAttention builds
    its norm and out_proj, unquantized at tensor parallel size 1, held as the method reads them, and the
    config they are built under. vLLM asks which GPU of the model's the process is: where there is no group,
    one of a single GPU is set up.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.layernorm import RMSNormGated
    from vllm.model_executor.layers.linear import RowParallelLinear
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
            with HOST:
                norm = RMSNormGated(
                    head_v_dim, eps=eps, group_size=None, norm_before_gate=True, activation=activation
                )
                out_proj = RowParallelLinear(
                    value_dim,
                    hidden,
                    bias=False,
                    input_is_parallel=True,
                    reduce_results=True,
                    quant_config=None,
                    prefix="model.layers.0.linear_attn.out_proj",
                )
        finally:
            torch.set_default_dtype(default)
    return SimpleNamespace(norm=norm, out_proj=out_proj), vllm_config
