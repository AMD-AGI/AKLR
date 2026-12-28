# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class MlaPagedDecodeBaseline(Baseline):
    """The decode mode of aiter's mla_gluon."""

    def run(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c: torch.Tensor,
        o: torch.Tensor,
        page_table: torch.Tensor,
        seq_info: torch.Tensor,
        sm_scale: float,
        k_pe: torch.Tensor | None = None,
        kv_pe_offset: int = 512,
        use_2d_view: bool = True,
        kv_scale: float = 1.0,
        min_kv_seq_len: int = 1,
        return_lse: bool = False,
    ) -> torch.Tensor:
        # on use: AKLR also loads without aiter
        from aiter.ops.triton.gluon.mla_gluon import mla_gluon

        if q_nope.shape[1] == 1:  # as the engines pass one query a request
            q_nope, q_pe, o = q_nope.squeeze(1), q_pe.squeeze(1), o.squeeze(1)
        _, lse = mla_gluon(
            q_nope,
            q_pe,
            kv_c,
            o,
            page_table if use_2d_view else page_table.squeeze(0),
            seq_info,
            sm_scale,
            k_pe,
            kv_pe_offset,
            use_2d_view,
            kv_scale,
            min_kv_seq_len,
            return_lse,
        )
        return torch.empty(0, dtype=torch.float32, device=o.device) if lse is None else lse
