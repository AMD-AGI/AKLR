# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import os
import tempfile
from typing import Any

import torch

from aklr.plugins.vllm.vllm_baseline import VllmBaseline


class GateLinearBaseline(VllmBaseline):
    """The forward of vLLM's GateLinear, of a layer built as GLM-5.3's MoE builds its gate, holding the
    weight given: which of its GEMMs vLLM runs is the layer's to pick, by the GPU and the dtypes.
    """

    compiled = False  # one GEMM: nothing to fuse

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
        return_bias: bool,
    ) -> Any:
        layer, forward = _vllm_gate_linear(weight.shape, weight.dtype, out_dtype, return_bias)
        layer.weight.data = weight  # the layer is one for every call of its shape, the weight a call's own
        return forward(layer, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        m, k = inputs["x"].shape
        n = inputs["weight"].shape[0]
        return {"TFLOPS": 2 * m * n * k / ms / 1e9}


@functools.cache
def _vllm_gate_linear(
    shape: torch.Size, dtype: torch.dtype, out_dtype: torch.dtype, return_bias: bool
) -> tuple[Any, Any]:
    """A layer of vLLM's GateLinear without a bias, its weight of this shape and dtype, and vLLM's forward
    of the class, which runs vLLM's own code on the layer also where AKLR's plugin has vLLM build its
    subclass.

    It is built under a default config. vLLM asks which GPU of the model's the process is: where there is
    no group, one of a single GPU is set up.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.platforms import current_platform

    with set_current_vllm_config(VllmConfig()):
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
        n, k = shape
        layer = GateLinear(k, n, out_dtype=out_dtype, params_dtype=dtype, return_bias=return_bias)
    return layer, GateLinear.forward
