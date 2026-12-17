# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The post-attention norm and SwiGLU MLP of Ergo's DSpark draft layers on one TP rank."""

from aklr.plugins.vllm.models.ergo.draft_mlp.api import ergo_draft_mlp

__all__ = ["ergo_draft_mlp"]
