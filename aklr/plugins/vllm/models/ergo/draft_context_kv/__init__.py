# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The context rows' K / V of every layer of Ergo's DSpark draft, written into the layers' caches, on one TP rank."""

from aklr.plugins.vllm.models.ergo.draft_context_kv.api import ergo_draft_context_kv

__all__ = ["ergo_draft_context_kv"]
