# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA decode under DCP from the layer's normalized q_a rows to what its top-k merge and sparse attention
read: the query of every head of the group in latent form on every rank (``akr_dsa.qgather``) and the rank's index
of the step (the index query's projection and ``_fp4_indexer``), in one kernel that exchanges over peer memory."""

from aklr.plugins.vllm.models.kimi_k3.dsa_mid.api import kimi_k3_dsa_mid

__all__ = ["kimi_k3_dsa_mid"]
