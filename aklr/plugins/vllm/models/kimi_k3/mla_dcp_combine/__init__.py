# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's MLA decode context parallel merge in vLLM 0.35.0 (``dcp_a2a_lse_reduce``) as one launch a rank."""

from aklr.plugins.vllm.models.kimi_k3.mla_dcp_combine.api import kimi_k3_vllm_dcp_combine

__all__ = ["kimi_k3_vllm_dcp_combine"]
