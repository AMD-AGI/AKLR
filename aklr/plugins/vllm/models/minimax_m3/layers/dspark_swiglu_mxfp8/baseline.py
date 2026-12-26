# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline


class MiniMaxM3DSparkSwigluMxfp8Baseline(Baseline):
    """vLLM's SiluAndMulWithClamp, then the quantization its MXFP8 linears make of a bf16 input.

    Compiled: MiniMaxM3DSparkModel has vLLM's support_torch_compile, so a server fuses the activation.
    """

    def run(
        self, gate_up: torch.Tensor, limit: float, alpha: float, beta: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        codes, scale = _compiled()(gate_up, limit, alpha, beta)
        return codes, scale.view(torch.uint8)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of gate_up read."""
        return {"GB/s": inputs["gate_up"].nbytes / ms / 1e6}


def _swiglu_mxfp8(
    gate_up: torch.Tensor, limit: float, alpha: float, beta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    # on use: AKLR also loads without vLLM
    from vllm.model_executor.layers.activation import SiluAndMulWithClamp
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

    # what its forward_hip runs with an alpha other than 1, on an object that holds its three settings
    layer = SimpleNamespace(swiglu_limit=limit, alpha=alpha, beta=beta)
    return mxfp8_e4m3_quantize(SiluAndMulWithClamp.forward_native(layer, gate_up))  # type: ignore[no-any-return]  # vLLM's


@functools.cache
def _compiled() -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """_swiglu_mxfp8 compiled by vLLM's own maybe_compile under a default config."""
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.custom_op import CustomOp

    with set_current_vllm_config(VllmConfig()):
        return CustomOp.maybe_compile(SimpleNamespace(), _swiglu_mxfp8)  # type: ignore[no-any-return]  # vLLM's
