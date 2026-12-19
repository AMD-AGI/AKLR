# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's RMSNorm on fp32 rows without a residual (``RMSNorm.forward_native``, which ``forward_cuda`` runs for fp32:
Ergo's first-layer norm of its fp32 embedding rows), in one launch."""

from aklr.plugins.vllm.layers.rms_norm_f32.api import rms_norm_f32

__all__ = ["rms_norm_f32"]
