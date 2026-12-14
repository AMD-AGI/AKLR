# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang runs for KimiK3DeltaAttention.forward_qkvbfg_fused today."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3KdaInProjBaseline", "KimiK3KdaInProjFaBaseline"]


class KimiK3KdaInProjBaseline(OpBaseline):
    def baseline(self, *, x, w_qkvg, w_bfa, w_fb, qkvg=None, bfa=None, forget_gate=None):
        """sglang 0.5.23's last branch of forward_qkvbfg_fused (kimi_k3.py), its merged in-projection off: the
        [q, k, v, g] projection through its linear method, then kimi_k3_tiny_gemm for [f_a | b] on the same rows
        and for f_b on f_a. Its signature there:

            forward_qkvbfg_fused(self, hidden_states, defer_f_b=False)
        """
        from types import SimpleNamespace

        from sglang.kernels.ops.gemm import kimi_k3_tiny_gemm
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        fused = UnquantizedLinearMethod().apply(SimpleNamespace(weight=w_qkvg), x, None)
        merged = kimi_k3_tiny_gemm(x, w_bfa)
        gate = kimi_k3_tiny_gemm(merged[..., : w_fb.shape[1]], w_fb)
        return {"qkvg": fused, "bfa": merged, "forget_gate": gate}


class KimiK3KdaInProjFaBaseline(OpBaseline):
    def baseline(self, *, x, w_qkvg, w_bfa, qkvg=None, bfa=None):
        """forward_qkvbfg_fused's last branch with f_b deferred (sglang 0.5.23, its merged in-projection off): the
        [q, k, v, g] projection through its linear method and kimi_k3_tiny_gemm for [f_a | b] on the same rows."""
        from types import SimpleNamespace

        from sglang.kernels.ops.gemm import kimi_k3_tiny_gemm
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        fused = UnquantizedLinearMethod().apply(SimpleNamespace(weight=w_qkvg), x, None)
        return {"qkvg": fused, "bfa": kimi_k3_tiny_gemm(x, w_bfa)}
