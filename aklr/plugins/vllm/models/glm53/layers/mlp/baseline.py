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

# what vLLM reads of GLM-5.3's quantization_config
QUANTIZATION = {
    "quant_method": "fp8",
    "fmt": "e4m3",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
}


class Glm53MLPFp8Baseline(Baseline):
    """The forward of vLLM's DeepseekV2MLP, of a layer built as a GLM-5.3 server builds a dense layer's MLP
    on one of its GPUs, holding the weights given: Fp8LinearMethod's kernels for fp8 blocks and vLLM's
    SiluAndMul, as vLLM picks them.
    """

    def run(
        self,
        x: torch.Tensor,
        gate_up_weight: torch.Tensor,
        gate_up_weight_scale_inv: torch.Tensor,
        down_weight: torch.Tensor,
        down_weight_scale_inv: torch.Tensor,
    ) -> torch.Tensor:
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM reads its cached settings at construction and on each call. Restore the
        # environment first, then refresh the cache for the next operator in this worker.
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            hidden, intermediate = down_weight.shape
            layer, forward = _vllm_mlp(hidden, intermediate)
            # the layer is one for every call of its sizes, the weights a call's own
            layer.gate_up_proj.weight.data = gate_up_weight
            layer.gate_up_proj.weight_scale_inv.data = gate_up_weight_scale_inv
            layer.down_proj.weight.data = down_weight
            layer.down_proj.weight_scale_inv.data = down_weight_scale_inv
            return forward(layer, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the two GEMMs."""
        tokens, hidden = inputs["x"].shape
        rows = inputs["gate_up_weight"].shape[0] + inputs["down_weight"].shape[1]
        return {"TFLOPS": 2 * tokens * hidden * rows / ms / 1e9}


@functools.cache
def _vllm_mlp(hidden: int, intermediate: int) -> tuple[Any, Any]:
    """A layer of vLLM's DeepseekV2MLP of these sizes on one GPU, as a GLM-5.3 server builds it, and a
    forward that runs vLLM's own code of the class on it.

    The config is a default one but for the model's dtype, which Fp8LinearMethod reads. A tensor
    parallel size of 1 makes the layer of the sizes one GPU of a larger server holds; where there is no
    group, one of a single GPU is set up.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP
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
        vllm_config.model_config = SimpleNamespace(dtype=torch.bfloat16)
        try:
            layer = DeepseekV2MLP(
                hidden_size=hidden,
                intermediate_size=intermediate,
                hidden_act="silu",
                quant_config=Fp8Config.from_config(QUANTIZATION),
                reduce_results=False,
                prefix="model.layers.0.mlp",
            ).to(torch.get_default_device())
        finally:
            torch.set_default_dtype(default)
            vllm_config.model_config = None
        # what vLLM's loader has each linear do once the weights are in
        for linear in (layer.gate_up_proj, layer.down_proj):
            linear.weight.data.zero_()
            linear.weight_scale_inv.data.fill_(1.0)
            linear.quant_method.process_weights_after_loading(linear)

    def forward(layer: Any, x: torch.Tensor) -> torch.Tensor:
        with set_current_vllm_config(vllm_config):
            return DeepseekV2MLP.forward(layer, x)

    return layer, forward
