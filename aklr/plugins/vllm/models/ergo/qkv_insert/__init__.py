# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The front of Ergo's attention layers in a verify step (vLLM's ``ErgoAttention.core``): the qkv projection, the
heads' norm and RoPE and the K / V write, with the query left dense."""

from aklr.plugins.vllm.models.ergo.qkv_insert.api import ergo_qkv_norm_rope_insert

__all__ = ["ergo_qkv_norm_rope_insert"]
