# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class Fp8PagedMqaLogitsBaseline(Baseline):
    """Run aiter's paged logits kernel, discarding its compilation key."""

    def run(
        self,
        q_fp8: torch.Tensor,
        kv_cache: torch.Tensor,
        weights: torch.Tensor,
        out_logits: torch.Tensor,
        context_lens: torch.Tensor,
        kv_indices: torch.Tensor,
        max_model_len: int,
        Preshuffle: bool = False,
        KVBlockSize: int = 1,
        ChunkK: int = 256,
        TotalCuCount: int | None = None,
        WavePerEU: int = 2,
        VarCtxSchedule: torch.Tensor | None = None,
        SplitKV: int | None = None,
        PersistentSchedule: torch.Tensor | None = None,
    ) -> None:
        from aiter.ops.triton.attention.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits

        deepgemm_fp8_paged_mqa_logits(
            q_fp8,
            kv_cache,
            weights,
            out_logits,
            context_lens,
            kv_indices,
            max_model_len,
            Preshuffle,
            KVBlockSize,
            ChunkK,
            TotalCuCount,
            WavePerEU,
            VarCtxSchedule,
            SplitKV,
            PersistentSchedule,
        )
