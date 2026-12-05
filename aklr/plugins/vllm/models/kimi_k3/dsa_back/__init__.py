# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA decode under DCP from the indexer's local top-k to the layer's attention output: the rows' global
top-k merge, each rank's sparse MLA over its KV rows of it and the DCP combine with the W_UV up-projection and the
output gate (``akr_dsa.gather_merge``, ``sparse_mla_decode`` and ``combine``), in one kernel that exchanges over peer
memory."""

from aklr.plugins.vllm.models.kimi_k3.dsa_back.api import kimi_k3_dsa_back

__all__ = ["kimi_k3_dsa_back"]
