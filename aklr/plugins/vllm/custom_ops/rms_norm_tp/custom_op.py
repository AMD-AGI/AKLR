# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.minimax_rms_norm.rms_norm_tp import MiniMaxText01RMSNormTP

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.rms_norm_tp import operator


@vllm_custom_op(
    target="vllm.model_executor.layers.minimax_rms_norm.rms_norm_tp.MiniMaxText01RMSNormTP",
    version="==0.35.0",
)
class AklrMiniMaxText01RMSNormTP(MiniMaxText01RMSNormTP):  # type: ignore[misc]  # vLLM absent at lint time
    """Keep forward's residual check and serve the instance's tensor-parallel reduction."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.MiniMaxText01RMSNormTP,
            fallback=lambda x, weight, variance_epsilon, tp_world: MiniMaxText01RMSNormTP._forward(self, x),
        )

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x, self.weight, self.variance_epsilon, self.tp_world)
