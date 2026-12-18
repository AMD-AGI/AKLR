# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import OpBaseline

__all__ = ["HcBoundaryBaseline", "HcSinkhornBaseline", "WoAMxfp8Baseline"]


class HcBoundaryBaseline(OpBaseline):
    def baseline(self, *, residual, pre_prev, hc_fn, x=None, post=None, comb=None, **_):
        """What sglang 0.5.23 runs on HIP: _hc_boundary_partials as sglang calls it, which picks its regime by the
        row count: the Triton kernel, one 64-column slice per program (the wide 32-row tile where it applies), and
        from 1024 rows the gfx950 prefill kernel where it takes the call."""
        import torch
        from sglang.kernels.ops.layernorm.mhc_boundary_hip import _hc_boundary_partials

        residual_out = torch.empty_like(residual) if x is not None else None
        y = torch.empty_like(residual[:, 0])
        part_mix, part_sq = _hc_boundary_partials(
            x,
            residual,
            post,
            comb,
            pre_prev,
            hc_fn,
            residual_out,
            y,
            hc_mult=residual.shape[1],
        )
        out = {"y": y, "part_mix": part_mix, "part_sq": part_sq}
        if x is not None:
            out["residual_out"] = residual_out
        return out


class HcSinkhornBaseline(OpBaseline):
    def baseline(
        self, *, part_mix, part_sq, hc_scale, hc_base, rms_eps=1e-6, hc_eps=1e-6, k, sinkhorn_iters=20, **_
    ):
        """What sglang 0.5.23 runs on HIP alone: hc_mix_reduce_sinkhorn_vec, a row a program."""
        import torch
        from sglang.kernels.ops.layernorm.mhc_boundary_hip import hc_mix_reduce_sinkhorn_vec

        n_slices, m, mix = part_mix.shape
        hc = 4
        out = {
            "pre": torch.empty((m, hc), dtype=torch.float32, device=part_mix.device),
            "post": torch.empty((m, hc), dtype=torch.float32, device=part_mix.device),
            "comb": torch.empty((m, hc, hc), dtype=torch.float32, device=part_mix.device),
        }
        hc_mix_reduce_sinkhorn_vec(
            part_mix,
            part_sq,
            hc_scale,
            hc_base,
            out["pre"],
            out["post"],
            out["comb"],
            k=k,
            rms_eps=rms_eps,
            mix=mix,
            hc_mult=hc,
            num_slices=n_slices,
            sinkhorn_iters=sinkhorn_iters,
            hc_eps=hc_eps,
        )
        return out


class WoAMxfp8Baseline(OpBaseline):
    def baseline(self, *, o, wo_a, quantized=None, scales=None, storage="row_major"):
        """What sglang 0.5.23's wo_a_fp8_grid_matmul runs on gfx950 for an MXFP8 wo_b: its fork of
        aiter's batched GEMM with the quantization in the epilogue, split eight ways along K up to 64
        rows."""
        from sglang.kernels.ops.gemm.gfx95_batched_gemm_bf16_fp8_grid import batched_gemm_bf16_fp8_grid

        q, s = batched_gemm_bf16_fp8_grid(o, wo_a, fp8_grid=False, emit_fp8=True)
        return {"quantized": q, "scales": s}
