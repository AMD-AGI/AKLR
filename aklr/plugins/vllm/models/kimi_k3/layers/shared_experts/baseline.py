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


class KimiK3SharedExpertsBaseline(Baseline):
    """vLLM's KimiMLP.forward on a layer of vLLM's built as KimiMoE builds the shared experts, for the
    call's sizes and betas on one GPU, holding the call's weights. A GPU of a tensor-parallel server holds
    the same sizes of its share, and with reduce_results False it computes the same. Which GEMMs and which
    SiTU kernel vLLM runs are its own picks, by the GPU and the server's environment.
    """

    def run(
        self,
        x: torch.Tensor,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        beta: float,
        linear_beta: float,
        reduce_results: bool,
        gate_up_quant_method: str,
        down_quant_method: str,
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
            from vllm.models.kimi_k3.amd.linear import KimiMLP

            hidden, intermediate = down_weight.shape
            layer, vllm_config = _vllm_kimi_mlp(hidden, intermediate, beta, linear_beta)
            layer.gate_up_proj.weight.data = gate_up_weight
            layer.down_proj.weight.data = down_weight
            with set_current_vllm_config(vllm_config):
                # vLLM's class's own function: where AKLR's plugin has vLLM build its subclass, not
                # AKLR's forward
                return KimiMLP.forward(layer, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the two GEMMs."""
        tokens = inputs["x"].shape[0]
        flops = 2 * tokens * (inputs["gate_up_weight"].numel() + inputs["down_weight"].numel())
        return {"TFLOPS": flops / ms / 1e9}


@functools.cache
def _vllm_kimi_mlp(hidden: int, intermediate: int, beta: float, linear_beta: float) -> tuple[Any, Any]:
    """A KimiMLP of vLLM's of these sizes, built in bf16 on HOST as KimiMoE builds the shared experts, and
    the config it is built under. vLLM asks which GPU of the model's the process is: where there is no
    group, one of a single GPU is set up.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.models.kimi_k3.amd.linear import KimiMLP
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
                layer = KimiMLP(
                    hidden_size=hidden,
                    intermediate_size=intermediate,
                    hidden_act="situ",
                    quant_config=None,
                    reduce_results=False,
                    prefix="model.layers.1.block_sparse_moe.shared_experts",
                    activation_situ_beta=beta,
                    activation_situ_linear_beta=linear_beta,
                )
        finally:
            torch.set_default_dtype(default)
    return layer, vllm_config
