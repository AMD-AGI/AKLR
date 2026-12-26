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

# what vLLM reads of a DeepSeek-V4 checkpoint's quantization_config
QUANTIZATION = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "scale_fmt": "ue8m0",
    "weight_block_size": [128, 128],
}


class DeepseekV4SharedExpertFp8Baseline(Baseline):
    """vLLM's DeepseekV4MLP.forward on a module of the call's sizes holding its weights, the gate-up
    weight row by row.
    """

    preshuffled = False  # whether vLLM's prepare_gateup_preshuffle has run on the module

    def run(
        self,
        x: torch.Tensor,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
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
                down_weight.shape[0], down_weight.shape[1], swiglu_limit, self.preshuffled
            )
            # the module is one for every call of its sizes, the weights a call's own
            module.gate_up_proj.weight.data = gate_up_weight
            if self.preshuffled:
                module._gateup_scale = gate_up_scale
            else:
                module.gate_up_proj.weight_scale_inv.data = gate_up_scale
            module.down_proj.weight.data = down_weight
            module.down_proj.weight_scale_inv.data = down_scale
            with set_current_vllm_config(vllm_config):
                return DeepseekV4MLP.forward(module, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """gate_up_proj's and down_proj's multiply-adds, two FLOPs each."""
        tokens = inputs["x"].shape[0]
        weights = inputs["gate_up_weight"].numel() + inputs["down_weight"].numel()
        return {"TFLOPS": 2 * tokens * weights / ms / 1e9}


class DeepseekV4SharedExpertFp8PreshuffledBaseline(DeepseekV4SharedExpertFp8Baseline):
    """As DeepseekV4SharedExpertFp8Baseline, on a module whose gate-up weight vLLM preshuffled: aiter's
    group_fp8_quant and gemm_a8w8_blockscale_bpreshuffle.
    """

    preshuffled = True


@functools.cache
def _vllm_shared_expert(
    hidden: int, intermediate: int, swiglu_limit: float, preshuffled: bool
) -> tuple[Any, Any]:
    """vLLM's DeepseekV4MLP of these sizes as a DeepSeek-V4 MoE builds its shared expert on one GPU, its
    weights processed as vLLM's loader has them processed, and the config to call it under.

    The module is built with aiter on (VLLM_ROCM_USE_AITER), as a DeepSeek-V4 server on ROCm runs, under a
    default config but for the model's dtype and expert_dtype, which the fp8 linears read while they are
    built. Its linear layers ask which GPU of the model's the process is: where there is no group, one of a
    single GPU is set up, so nothing is split. With preshuffled, vLLM's prepare_gateup_preshuffle has run on
    it, as the main model's process_weights_after_loading has it run.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP
    from vllm.models.deepseek_v4.quant_config import DeepseekV4FP8Config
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
        # what the fp8 linears read of a server's model config while they are built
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
        finally:
            torch.set_default_dtype(default)
        # what vLLM's loader has each linear do once the weights are in, then the main model
        for linear in (module.gate_up_proj, module.down_proj):
            linear.weight.data.zero_()
            linear.weight_scale_inv.data.view(torch.uint8).fill_(127)  # e8m0 of 1
            linear.quant_method.process_weights_after_loading(linear)
        if preshuffled:
            module.prepare_gateup_preshuffle()
            if module._gateup_scale is None:
                raise RuntimeError(
                    "vLLM did not preshuffle the gate-up weight: aiter is off or the GPU is gfx1250"
                )
    vllm_config.model_config = None
    return module, vllm_config
