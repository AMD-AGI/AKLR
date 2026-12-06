# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's latent MoE layer up to amd_kernels' 192 rows: the small front (its router with the experts' sort
and its latent down projection with the experts' MXFP4 quantizer) and the layer's shared experts on the same rows,
as one op."""

from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_shared.api import kimi_k3_latent_moe_front_shared

__all__ = ["kimi_k3_latent_moe_front_shared"]
