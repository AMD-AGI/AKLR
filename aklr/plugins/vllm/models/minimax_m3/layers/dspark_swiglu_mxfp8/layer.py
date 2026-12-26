# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MLP of a layer of MiniMax-M3's DSpark draft."""

from typing import Any

import torch
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.minimax_m3.amd.model import _can_fuse_input_norm_mxfp8
from vllm.models.minimax_m3.common.dspark import MiniMaxM3DSparkMLP

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.minimax_m3.layers.dspark_swiglu_mxfp8.operator import MiniMaxM3DSparkSwigluMxfp8


class AklrMiniMaxM3DSparkMLP(MiniMaxM3DSparkMLP):  # type: ignore[misc]  # vLLM's class
    """vLLM's MLP of the draft, whose activation and the quantization of it for the down projection are AKLR's
    where that takes MXFP8.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._activation = dispatcher(
            MiniMaxM3DSparkSwigluMxfp8,
            fallback=lambda gate_up, *settings: self._vllm_activation(gate_up),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """vLLM's MiniMaxM3DSparkMLP.forward."""
        if x.dim() != 2 or not _can_fuse_input_norm_mxfp8(self.down_proj):
            return super().forward(x)  # type: ignore[no-any-return]  # vLLM's
        gate_up, _ = self.gate_up_proj(x)
        act = self.act_fn
        x_q, x_scale = self._activation(gate_up, act.swiglu_limit, act.alpha, act.beta)
        output, _ = self.down_proj(QuantizedActivation(x_q, x_scale, gate_up.dtype, x_q.shape, kMxfp8Dynamic))
        return output  # type: ignore[no-any-return]  # vLLM's

    def _vllm_activation(self, gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """vLLM's activation, then what its down projection quantizes it with."""
        codes, scale = mxfp8_e4m3_quantize(self.act_fn(gate_up))
        return codes, scale.view(torch.uint8)
