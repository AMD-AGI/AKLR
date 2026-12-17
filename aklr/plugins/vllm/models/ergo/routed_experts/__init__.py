# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts on one expert-parallel rank: the gate-only ReLU² MXFP4 experts on MXFP8 rows, each
route's output RMS-normalized with its expert's scale, the weighted top-k sum."""

from aklr.plugins.vllm.models.ergo.routed_experts.api import ergo_routed_experts

__all__ = ["ergo_routed_experts"]
