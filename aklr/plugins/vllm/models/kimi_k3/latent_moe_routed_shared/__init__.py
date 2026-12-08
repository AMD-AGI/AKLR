# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's latent MoE layer past amd_kernels' 192 rows, on vLLM's stock path, as one op: the routed experts
(the gate, the top-k, the latent down projection, the SiTUv2 experts on MXFP4 rows) and the layer's shared experts
of the same rows, from the layer's rows to what its tail takes."""

from aklr.plugins.vllm.models.kimi_k3.latent_moe_routed_shared.api import kimi_k3_latent_moe_routed_shared

__all__ = ["kimi_k3_latent_moe_routed_shared"]
