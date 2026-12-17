# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's global-layer verify attention over a paged e4m3 cache."""

from aklr.plugins.vllm.models.ergo.verify_fp8kv.api import ergo_verify_fp8kv

__all__ = ["ergo_verify_fp8kv"]
