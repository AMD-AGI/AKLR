# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.mamba.mamba_mixer2 import Mixer2RMSNormGated

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.mamba_mixer2 import operator


@vllm_custom_op(target="vllm.model_executor.layers.mamba.mamba_mixer2.Mixer2RMSNormGated", version="==0.35.0")
class AklrMixer2RMSNormGated(Mixer2RMSNormGated):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's Mixer2RMSNormGated with its forward served by AKLR: the kernel picked for a call, else vLLM's
    own, on every rank of its TP group alike.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # by the operator's names: a torch custom op may pass the optional inputs by name
        def original(
            x: torch.Tensor,
            gate: torch.Tensor,
            tp_size: int,
            n_groups: int,
            group_size: int,
            variance_epsilon: float,
            use_rms_norm: bool,
            weight: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return Mixer2RMSNormGated.forward(self, x, gate)

        self._dispatch = dispatcher(operator.Mixer2RMSNormGated, fallback=original)

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return self._dispatch(
            x,
            gate,
            self.tp_size,
            self.n_groups,
            self.group_size,
            self.variance_epsilon,
            self.use_rms_norm,
            self.weight,
        )
