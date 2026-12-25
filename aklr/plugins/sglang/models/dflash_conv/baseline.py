# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import OpBaseline

__all__ = ["DFlashConvPrepareBaseline", "DFlashConvFinishBaseline"]


class DFlashConvPrepareBaseline(OpBaseline):
    def baseline(self, *, coeff, x, base0, block_size=5, out=None, d1=None, **_):
        """The service path: torch.compile _grouped_conv for side 0; side-1 coefficients are the projection's
        bf16 slice, handed on as the view SGLang passes (no copy). Missing sglang imports raise; there is no
        torch-native fallback."""
        from sglang.srt.models.dflash import _grouped_conv

        m, h = x.shape
        groups, group_size, taps = 448, 16, 2
        c = coeff.view(m, 2, taps, groups)
        o = _grouped_conv(x, c[:, 0], base0, block_size, groups, group_size, taps)
        d = c[:, 1].to(x.dtype)
        return {"out": o, "d1": d}


class DFlashConvFinishBaseline(OpBaseline):
    def baseline(
        self, *, x, d1, base1, residual, weight, eps=1e-5, block_size=5, out=None, residual_out=None, **_
    ):
        """The service path: torch.compile _grouped_conv side 1 then aiter add_rmsnorm (sglang
        layernorm.fused_add_rms_norm). Missing sglang imports raise; there is no torch-native fallback."""
        from sglang.srt.layers.layernorm import fused_add_rms_norm
        from sglang.srt.models.dflash import _grouped_conv

        m, h = x.shape
        groups, group_size, taps = 448, 16, 2
        conv = _grouped_conv(x, d1, base1, block_size, groups, group_size, taps)
        ro = x.new_empty(x.shape)
        y = x.new_empty(x.shape)
        fused_add_rms_norm(y, conv, residual, ro, weight, float(eps))
        return {"out": y, "residual_out": ro}
