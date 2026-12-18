# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA decode combine under DCP with the value projection and the output gate in one launch."""

from aklr.plugins.vllm.models.kimi_k3.dsa_combine.api import kimi_k3_dsa_dcp_combine_vup_gate

__all__ = ["kimi_k3_dsa_dcp_combine_vup_gate"]
