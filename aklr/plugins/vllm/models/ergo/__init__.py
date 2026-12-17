# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo on ROCm (vLLM's ``models/ergo/amd``) with DSpark speculation."""

from aklr.plugins.vllm.models.ergo import verify_greedy

__all__ = ["verify_greedy"]
