# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts over an EP8 group whose ranks also hold replicas of other ranks' experts: each route on the
one rank balance.assign gives its expert."""

from aklr.plugins.vllm.models.ergo.routed_experts_balanced.api import ergo_routed_experts_balanced

__all__ = ["ergo_routed_experts_balanced"]
