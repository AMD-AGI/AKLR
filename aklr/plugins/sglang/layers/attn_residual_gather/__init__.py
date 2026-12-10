# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's column-parallel latent tail finished, gathered over the TP group and read as the next attention's
residual input, in one launch a rank (sglang's attn_residual_hip.gather_tail_read)."""

from aklr.plugins.sglang.layers.attn_residual_gather.api import kimi_k3_tail_gather_attn_res

__all__ = ["kimi_k3_tail_gather_attn_res"]
