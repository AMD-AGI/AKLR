# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import OpBaseline

__all__ = ["HcSinkhornBaseline"]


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
