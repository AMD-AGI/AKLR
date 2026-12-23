# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from typing import Any

import torch

from aklr.plugins.vllm.vllm_baseline import VllmBaseline


class SiluAndMulBaseline(VllmBaseline):
    """The forward of vLLM's SiluAndMul, of an object built as a server with vLLM's default compilation
    settings builds it: forward_native compiled by torch.compile, which vLLM's forward calls.
    """

    # [self-compiled]: vllm.model_executor.layers.activation.SiluAndMul
    compiled = False

    def run(self, x: torch.Tensor) -> torch.Tensor:
        activation, forward = _vllm_silu_and_mul()
        return forward(activation, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, and out, half its size."""
        return {"GB/s": 1.5 * inputs["x"].nbytes / ms / 1e6}


@functools.cache
def _vllm_silu_and_mul() -> tuple[Any, Any]:
    """An object of vLLM's SiluAndMul, and vLLM's forward of the class, which runs vLLM's own code on the
    object also where AKLR's plugin has vLLM build its subclass. Made once a process: building it compiles.
    It is built under a default config.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.activation import SiluAndMul

    with set_current_vllm_config(VllmConfig()):
        return SiluAndMul(), SiluAndMul.forward
