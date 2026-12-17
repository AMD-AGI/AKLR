# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA top-k merge over the DCP group in vLLM 0.35.0 (``_merge_dcp_topk_global``) by a threshold the
ranks find together."""

from aklr.plugins.vllm.models.kimi_k3.dsa_topk_merge.api import kimi_k3_vllm_dsa_topk_merge

__all__ = ["kimi_k3_vllm_dsa_topk_merge"]
