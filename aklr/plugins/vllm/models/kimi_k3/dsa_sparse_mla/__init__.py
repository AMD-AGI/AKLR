# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA sparse MLA under decode context parallelism in a step with prefills, as one launch that reads
only this rank's KV rows of each row's top-k, routed at vLLM 0.35.0's ``ROCMAiterMLASparseImpl.forward_mqa``."""

from aklr.plugins.vllm.models.kimi_k3.dsa_sparse_mla.api import kimi_k3_vllm_dsa_sparse_mla

__all__ = ["kimi_k3_vllm_dsa_sparse_mla"]
