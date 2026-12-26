# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from contextlib import ExitStack
from typing import Any

import torch

from aklr.core.operator import Baseline


class QuantFP8Baseline(Baseline):
    """The forward of vLLM's QuantFP8, of an object built with the call's settings under vLLM's default
    config, with AITER on or off as in the call.
    """

    def run(
        self,
        x: torch.Tensor,
        static: bool,
        group_rows: int,
        group_cols: int,
        column_major_scales: bool,
        tma_aligned_scales: bool,
        use_ue8m0: bool,
        use_deep_gemm_supported: bool,
        use_aiter: bool,
        num_token_padding: int | None = None,
        use_triton: bool = False,
        scale: torch.Tensor | None = None,
        scale_ub: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1" if use_aiter else "0"))
            rocm_aiter_ops.refresh_env_variables()
            quant, forward = _vllm_quant_fp8(
                static,
                group_rows,
                group_cols,
                column_major_scales,
                tma_aligned_scales,
                use_ue8m0,
                num_token_padding,
                use_aiter,
            )
            built = {"use_aiter": quant.use_aiter, "use_deep_gemm_supported": quant.use_deep_gemm_supported}
            if built != {"use_aiter": use_aiter, "use_deep_gemm_supported": use_deep_gemm_supported}:
                raise ValueError(
                    f"vLLM built QuantFP8 with {built}, the call has use_aiter={use_aiter} and"
                    f" use_deep_gemm_supported={use_deep_gemm_supported}"
                )
            return forward(quant, x, scale, scale_ub, use_triton)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, out of a byte an element, and the float32 scales."""
        x = inputs["x"]
        groups = 1 if inputs["group_cols"] == -1 else x.shape[1] // inputs["group_cols"]
        moved = x.nbytes + x.numel() + 4 * x.shape[0] * groups
        return {"GB/s": moved / ms / 1e6}


@functools.cache
def _vllm_quant_fp8(
    static: bool,
    group_rows: int,
    group_cols: int,
    column_major_scales: bool,
    tma_aligned_scales: bool,
    use_ue8m0: bool,
    num_token_padding: int | None,
    use_aiter: bool,
) -> tuple[Any, Any]:
    """An object of vLLM's QuantFP8, and vLLM's forward of the class, which runs vLLM's own code on the
    object also where AKLR's plugin has vLLM build its subclass. It is built under a default config.
    use_aiter, the setting the caller has made, is here to key the cache.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    with set_current_vllm_config(VllmConfig()):
        quant = QuantFP8(
            static,
            GroupShape(group_rows, group_cols),
            num_token_padding=num_token_padding,
            column_major_scales=column_major_scales,
            tma_aligned_scales=tma_aligned_scales,
            use_ue8m0=use_ue8m0,
        )
    return quant, QuantFP8.forward
