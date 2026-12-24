# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M2 as AKLR builds it on AMD GPUs: sglang builds the model, then the MoE of its layers becomes
AKLR's. The rest is sglang's.
"""

from typing import Any

from sglang.srt.models import minimax_m2

from aklr.plugins.sglang.models import sgl_model
from aklr.plugins.sglang.models.minimax_m2.moe import layer as moe


# sglang registers a class for the architecture of its name
@sgl_model(architecture="MiniMaxM2ForCausalLM", version="==1.0.0")
class MiniMaxM2ForCausalLM(minimax_m2.MiniMaxM2ForCausalLM):  # type: ignore[misc]  # sglang's class
    """MiniMax-M2."""

    def __init__(self, config: Any, quant_config: Any = None, prefix: str = "") -> None:
        super().__init__(config, quant_config, prefix)
        for layer in self.model.layers[self.model.start_layer : self.model.end_layer]:
            moe.take_over(layer.block_sparse_moe)


EntryClass = MiniMaxM2ForCausalLM  # which sglang's ModelRegistry reads
