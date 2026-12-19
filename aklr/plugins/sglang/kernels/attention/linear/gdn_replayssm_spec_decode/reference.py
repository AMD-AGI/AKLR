# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, EqualCriterion

EXACT = EqualCriterion()  # cursors: integers


class CommitGdnReplayssmCircularReference(Reference):
    """Each request walks its records from its checkpoint in fp64, every layer and head at once: the fold
    and the track snapshot store the state after their numbers of records, rounded to bf16. Then the
    cursors of the rings that folded are reset.
    """

    criteria = {
        "checkpoint_state": {torch.bfloat16: BF16_TOLERANCE},
        "write_pos": {torch.int32: EXACT},
        "cache_base": {torch.int32: EXACT},
        "is_flush": {torch.int8: EXACT},
    }

    def run(
        self,
        checkpoint_state: torch.Tensor,
        d_cache: torch.Tensor,
        k_cache: torch.Tensor,
        g_cache: torch.Tensor,
        d_residual_cache: torch.Tensor,
        k_residual_cache: torch.Tensor,
        state_batch_indices: torch.Tensor,
        replay_indices: torch.Tensor,
        write_pos: torch.Tensor,
        cache_base: torch.Tensor,
        is_flush: torch.Tensor,
        accept_lens: torch.Tensor,
        mamba_track_indices: torch.Tensor,
        mamba_steps_to_track: torch.Tensor,
        **unread: Any,
    ) -> None:
        length = g_cache.shape[-1]
        group = d_cache.shape[2] // k_cache.shape[2]
        requests = zip(
            state_batch_indices.tolist(),
            replay_indices.tolist(),
            accept_lens.tolist(),
            mamba_track_indices.tolist(),
            mamba_steps_to_track.tolist(),
            strict=True,
        )
        for slot, row, accepted, track_slot, track_step in requests:
            if slot < 0:
                continue
            written, base, folds = int(write_pos[row]), int(cache_base[row]), int(is_flush[row]) != 0
            records = min(written, length)
            stores: dict[int, list[int]] = {}  # after how many records, the slots the state is stored in
            if folds:
                stores.setdefault(records, []).append(slot)
            if track_step >= 0 and track_slot >= 0:
                tracked = min(max(written - accepted + track_step + 1, 0), records)
                stores.setdefault(tracked, []).append(track_slot)
            if not stores:
                continue
            # read before any store of this request; no other request's store is in its slot
            state = checkpoint_state[:, slot].double()
            for count in range(max(stores) + 1):
                for target in stores.get(count, ()):
                    checkpoint_state[:, target] = state.to(checkpoint_state.dtype)
                if count == max(stores):
                    break
                at = (base + count) % length
                # a cache and its residual are summed in fp32, as sglang sums them
                update = d_cache[:, row, :, at].float() + d_residual_cache[:, row, :, at].float()
                key = k_cache[:, row, :, at].float() + k_residual_cache[:, row, :, at].float()
                key = key.double().repeat_interleave(group, 1)
                decay = torch.exp(g_cache[:, row, :, at].double())
                state = state * decay[..., None, None] + update.double()[..., :, None] * key[..., None, :]
            if folds:
                cache_base[row] = (base + written) % length
                write_pos[row] = 0
                is_flush[row] = 0
