# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The latent RMSNorm and up-projection op's api. Its calls come from the latent-MoE tail's route
(``latent_moe/api.py``, ``ROCmLatentMoERunner._shard_up_proj_tail``): a call the tail op declines keeps vLLM's two
all-reduces and runs the stretch between them here, then vLLM's own tail where this op declines too."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.kimi_k3.latent_up_proj.contract import KIMI_K3_LATENT_UP_PROJ

__all__ = ["kimi_k3_latent_up_proj"]


@api(KIMI_K3_LATENT_UP_PROJ)
def kimi_k3_latent_up_proj(
    latent, norm_weight, up_weight, shared, eps=1e-5, normed=None, storage="row_major"
): ...
