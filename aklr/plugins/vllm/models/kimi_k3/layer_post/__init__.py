# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3 MoE layer from o_proj on in one launch a rank (vLLM's K2 MonoKernel): o_proj and its TP reduction, the
MLP side's attention residual and the latent MoE with its TP reductions, over peer memory."""

from aklr.plugins.vllm.models.kimi_k3.layer_post.api import kimi_k3_layer_post

__all__ = ["kimi_k3_layer_post"]
