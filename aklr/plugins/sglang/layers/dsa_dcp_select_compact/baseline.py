# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs for the DCP top-k tail on gfx950: dcp_global_slots_kernel<8> followed by
dcp_localize_compact (the two launches this op replaces)."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["DsaDcpSelectCompactBaseline"]


class DsaDcpSelectCompactBaseline(OpBaseline):
    def baseline(
        self,
        *,
        scores,
        positions,
        global_lens,
        page_table,
        page_size=64,
        rank=0,
        local_slots=None,
        counts=None,
    ) -> dict:
        from sglang.kernels.ops.attention.dsa.dcp_topk_hip import dcp_global_slots_hip
        from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import _localize_compact_kernel

        world, rows, topk = scores.shape
        span = page_size * world
        slots = torch.empty((rows, topk), dtype=torch.int32, device=positions.device)
        dcp_global_slots_hip(
            scores.reshape(world * rows, topk),
            positions,
            global_lens.to(torch.int32),
            page_table,
            slots,
            span,
            world,
            rank,
        )
        local = local_slots if local_slots is not None else torch.empty_like(slots)
        lengths = counts if counts is not None else torch.empty(rows, dtype=torch.int32, device=slots.device)
        if rows:
            _localize_compact_kernel[(rows,)](
                slots,
                slots.stride(0),
                local,
                local.stride(0),
                lengths,
                world,
                rank,
                TOPK=topk,
            )
        return {"local_slots": local, "counts": lengths}
