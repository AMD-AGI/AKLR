# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3-Coder as AKLR builds it on AMD GPUs: sglang builds the model, then the MoE of its layers becomes
AKLR's. The rest is sglang's.
"""

from typing import Any

from sglang.srt.models import qwen3_moe

from aklr.plugins.sglang.models import sgl_model
from aklr.plugins.sglang.models.qwen3_coder.moe import layer as moe


# sglang registers a class for the architecture of its name. The other Qwen3 MoE models have this one too.
@sgl_model(architecture="Qwen3MoeForCausalLM", version="==1.0.0")
class Qwen3MoeForCausalLM(qwen3_moe.Qwen3MoeForCausalLM):  # type: ignore[misc]  # sglang's class
    """Qwen3-Coder."""

    def __init__(self, config: Any, quant_config: Any = None, prefix: str = "") -> None:
        super().__init__(config, quant_config, prefix)
        for layer in self.model.layers[self.model.start_layer : self.model.end_layer]:
            moe.take_over(layer.mlp)


EntryClass = Qwen3MoeForCausalLM  # which sglang's ModelRegistry reads
