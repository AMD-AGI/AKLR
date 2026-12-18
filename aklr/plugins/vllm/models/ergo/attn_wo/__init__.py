# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The wo of Ergo's attention layers in a verify step (vLLM's ``ErgoAttentionKernels.wo_proj``): the attention
output's projection back to the hidden size on a TP rank, before the all-reduce."""

from aklr.plugins.vllm.models.ergo.attn_wo.api import ergo_attn_wo

__all__ = ["ergo_attn_wo"]
