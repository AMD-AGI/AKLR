# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA top-k merge under decode context parallelism: each row's global top-k of every rank's gathered
candidates in one launch, routed at vLLM 0.35.0's ``select_dcp_candidates``."""

from aklr.plugins.vllm.models.kimi_k3.dsa_topk_select.api import kimi_k3_vllm_dsa_topk_select

__all__ = ["kimi_k3_vllm_dsa_topk_select"]
