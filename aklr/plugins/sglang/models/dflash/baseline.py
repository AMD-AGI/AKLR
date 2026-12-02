# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.24.dev809 runs on gfx950 for a DFLASH MLA draft's block under decode context parallelism
(forward_absorb_rocm_prepare's rotary_emb, forward_absorb_rocm_core's two torch.cat, and the FP8 KV pool's
casts of the key it is handed): aiter's cached RoPE of both channels in one launch, a concatenation each for q
and for the key window, and a cast each for the key's two parts."""

import torch

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.sglang.models.dflash.reference import NOPE_DIM, ROPE_DIM

__all__ = ["MlaQkRopeCatBaseline"]


class MlaQkRopeCatBaseline(OpBaseline):
    def baseline(
        self,
        *,
        q_nope,
        q_rope,
        k_nope,
        k_rope,
        positions,
        cos_cache,
        sin_cache,
        storage="row_major",
        q=None,
        k=None,
        k_nope_fp8=None,
        k_rope_fp8=None,
    ):
        """aiter's rope_cached_positions_2c kernel as aiter.rotary_embedding's forward_hip calls it (GPT-J
        pairs, the tables' front half reused), into buffers of its own where sglang rotates in place, then
        torch.cat as forward_absorb_rocm_core calls it."""
        import aiter

        rows = positions.shape[0]
        q_turned = q_rope.new_empty((1, rows, q_rope.shape[0] // rows, ROPE_DIM))
        k_turned = k_rope.new_empty((1, rows, 1, ROPE_DIM))
        aiter.rope_cached_positions_2c_fwd_impl(
            q_turned,
            k_turned,
            q_rope.view(1, rows, -1, ROPE_DIM),
            k_rope.view(1, rows, 1, ROPE_DIM),
            cos_cache.view(-1, 1, 1, ROPE_DIM // 2),
            sin_cache.view(-1, 1, 1, ROPE_DIM // 2),
            positions.view(1, rows),
            1,
            True,
            False,
        )
        q = torch.cat((q_nope.view(rows, -1, NOPE_DIM), q_turned[0]), dim=-1, out=q)
        k = torch.cat((k_nope, k_turned[0]), dim=-1, out=k)
        # MLATokenToKVPool._write_mla_kv_buffer's casts of a bf16 key for an FP8 pool, before its scatter
        return {
            "q": q,
            "k": k,
            "k_nope_fp8": k_nope.to(torch.float8_e4m3fn),
            "k_rope_fp8": k_turned[0].to(torch.float8_e4m3fn),
        }
