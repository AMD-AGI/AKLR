# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MlaPadFp8Baseline"]


class MlaPadFp8Baseline(OpBaseline):
    def baseline(self, *, x, out=None):
        """sglang 1.0.0's steps in _mla_fp8_prefill_attn_ps, launch for launch: AiterAttnBackend.pad_heads (the heads
        repeated, cut at the count, made contiguous), then the cast to float8_e4m3fn."""
        padded = x.repeat(1, -(-16 // x.shape[1]), 1)[:, :16, :].contiguous()
        return {"out": padded.to(torch.float8_e4m3fn)}
