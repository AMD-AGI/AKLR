# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import os
import tempfile
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline

# what vLLM reads of DeepSeek-V4.1-Flash's quantization_config
QUANTIZATION = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [32, 32],
    "scale_fmt": "ue8m0",
    "expert_dtype": "fp4",
}


class DeepseekV41SharedExpertMxfp8Baseline(Baseline):
    """vLLM's DeepseekV4MLP.forward on a module of the call's sizes holding its weights, each linear's
    weight_preshuffled the call's weight where the call says it is preshuffled, else None.
    """

    def run(
        self,
        x: torch.Tensor,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        gate_up_preshuffled: bool,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        down_preshuffled: bool,
        swiglu_limit: float,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM reads its cached settings at construction and on each call. Restore the
        # environment first, then refresh the cache for the next operator in this worker.
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.config import set_current_vllm_config
            from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP

            module, vllm_config = _vllm_shared_expert(
                down_weight.shape[0], down_weight.shape[1], swiglu_limit
            )
            # the module is one for every call of its sizes, the weights a call's own; a preshuffled weight
            # is both weight and weight_preshuffled, as vLLM's kernel leaves it when it preshuffles in place
            held = (
                (module.gate_up_proj, gate_up_weight, gate_up_scale, gate_up_preshuffled),
                (module.down_proj, down_weight, down_scale, down_preshuffled),
            )
            for linear, weight, scale, preshuffled in held:
                linear.weight.data = weight
                linear.weight_scale.data = scale
                linear.weight_preshuffled = weight if preshuffled else None
            with set_current_vllm_config(vllm_config):
                return DeepseekV4MLP.forward(module, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """gate_up_proj's and down_proj's multiply-adds, two FLOPs each."""
        tokens = inputs["x"].shape[0]
        weights = inputs["gate_up_weight"].numel() + inputs["down_weight"].numel()
        return {"TFLOPS": 2 * tokens * weights / ms / 1e9}


@functools.cache
def _vllm_shared_expert(hidden: int, intermediate: int, swiglu_limit: float) -> tuple[Any, Any]:
    """vLLM's DeepseekV4MLP of these sizes as a DeepSeek-V4.1 MoE builds its shared expert on one GPU, its
    weights processed as vLLM's loader has them processed, and the config to call it under.

    The module is built under the caller's VLLM_ROCM_USE_AITER=1, as a DeepSeek-V4.1 server on ROCm runs,
    under a default config but for the model's dtype and expert_dtype, which the linears read while they are
    built. Its linear layers ask which GPU of the model's the process is: where there is no group, one of a
    single GPU is set up, so nothing is split. Each linear's weight_scale is loaded the same in each 32
    rows, as vLLM's loader repeats a checkpoint's scale of a 32 x 32 block, so that vLLM's kernel keeps one
    scale a block.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import RocmDotScaledMxfp8LinearKernel
    from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP
    from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config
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
        # what the linears read of a server's model config while they are built
        vllm_config.model_config = SimpleNamespace(
            dtype=torch.bfloat16, hf_config=SimpleNamespace(expert_dtype="fp4"), quantization_config=None
        )
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)  # as vLLM's loader sets it while it builds a model
        try:
            module = DeepseekV4MLP(
                hidden_size=hidden,
                intermediate_size=intermediate,
                hidden_act="silu",
                swiglu_limit=swiglu_limit,
                quant_config=DeepseekV4FP8Config.from_config(QUANTIZATION),
                reduce_results=False,
                prefix="model.layers.0.ffn.shared_experts",
            ).to(torch.get_default_device())
            # what vLLM's loader has each linear do once the weights are in
            for linear in (module.gate_up_proj, module.down_proj):
                kernel = linear.quant_method.kernel
                if not isinstance(kernel, RocmDotScaledMxfp8LinearKernel):
                    raise RuntimeError(
                        f"vLLM picked {type(kernel).__name__} for a linear of weight"
                        f" {list(linear.weight.shape)}, not RocmDotScaledMxfp8LinearKernel: the GPU is not"
                        " gfx95x or aiter has tuned its own MXFP8 kernel for the shape"
                    )
                linear.weight.data.zero_()
                linear.weight_scale.data.fill_(127)  # e8m0 of 1, the same in each 32 rows
                linear.quant_method.process_weights_after_loading(linear)
        finally:
            torch.set_default_dtype(default)
    vllm_config.model_config = None
    return module, vllm_config
