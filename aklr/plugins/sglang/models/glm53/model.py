# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3 as AKLR builds it on AMD GPUs: sglang builds the model and its draft model, then the attention and
the MoE of their layers become AKLR's. The rest is sglang's.
"""

from collections import Counter
from typing import Any

import torch
from sglang.srt.models import glm4_moe
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.runtime_context import get_parallel

from aklr.core.logger import logger
from aklr.plugins.sglang.models import sgl_model
from aklr.plugins.sglang.models.glm53.dsa import layer as dsa
from aklr.plugins.sglang.models.glm53.moe import layer as moe
from aklr.plugins.sglang.models.glm53.moe_ep import layer as moe_ep


# sglang registers a class for the architecture of its name. GLM-5.2 has this one too.
@sgl_model(architecture="GlmMoeDsaForCausalLM", version="==1.0.0")
class GlmMoeDsaForCausalLM(glm4_moe.GlmMoeDsaForCausalLM):  # type: ignore[misc]  # sglang's class
    """GLM-5.3."""

    def __init__(self, config: Any, quant_config: Any = None, prefix: str = "") -> None:
        super().__init__(config, quant_config, prefix)
        _take_over(self, self.model.layers[self.model.start_layer : self.model.end_layer])


@sgl_model(architecture="GlmMoeDsaForCausalLMNextN", version="==1.0.0")
class GlmMoeDsaForCausalLMNextN(glm4_moe.GlmMoeDsaForCausalLMNextN):  # type: ignore[misc]  # sglang's class
    """The draft model of GLM-5.3, which has one layer."""

    def __init__(self, config: Any, quant_config: Any = None, prefix: str = "") -> None:
        super().__init__(config, quant_config, prefix)
        _take_over(self, [self.model.decoder])


def _take_over(model: torch.nn.Module, layers: Any) -> None:
    """Makes the attention and the MoE of these layers AKLR's, and logs which AKLR classes are in them."""
    by_experts = get_parallel().moe_ep_size > 1
    for layer in layers:
        dsa.take_over(layer.self_attn)
        if isinstance(layer.mlp, DeepseekV2MoE):
            (moe_ep if by_experts else moe).take_over(layer.mlp)
    parts = Counter(type(part).__name__ for layer in layers for part in layer.modules())
    ours = ", ".join(f"{count} {name}" for name, count in sorted(parts.items()) if name.startswith("Aklr"))
    logger.info("%s of AKLR has %s", type(model).__name__, ours or "no part of AKLR's")


EntryClass = [GlmMoeDsaForCausalLM, GlmMoeDsaForCausalLMNextN]  # which sglang's ModelRegistry reads
