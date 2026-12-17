# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The input norm, qkv, q / k norm, RoPE and KV write of Ergo's DSpark draft layers on one TP rank."""

from aklr.plugins.vllm.models.ergo.draft_front.api import ergo_draft_front

__all__ = ["ergo_draft_front"]
