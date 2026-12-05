# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's latent-MoE front on vLLM's stock path: the gate, the router's top-k and the latent down projection of
a layer's rows in one launch (``KimiMoE.forward``)."""

from aklr.plugins.vllm.models.kimi_k3.latent_moe_front.api import kimi_k3_latent_moe_front

__all__ = ["kimi_k3_latent_moe_front"]
