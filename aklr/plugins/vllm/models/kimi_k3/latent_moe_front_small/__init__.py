# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's latent MoE layer up to amd_kernels' 192 rows: its router (with the experts' sort) and its latent down
projection (with the experts' MXFP4 quantizer) as one op, in amd_kernels' layouts."""

from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_small.api import kimi_k3_latent_moe_front_small

__all__ = ["kimi_k3_latent_moe_front_small"]
