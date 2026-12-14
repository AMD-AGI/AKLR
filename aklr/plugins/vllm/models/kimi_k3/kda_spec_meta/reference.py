# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The staged KDA metadata of a speculative-decode batch from its statement: every value an integer or a bool, so the
reference is exact."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["KimiK3KdaSpecMetaReference"]

NULL_BLOCK_ID = 0  # vLLM's null block: the state slots of a padding row


class KimiK3KdaSpecMetaReference(OpReference):
    def reference(
        self,
        *,
        block_table,
        seq_lens,
        query_start_loc,
        num_accepted_tokens,
        staged_state_indices,
        staged_token_indx,
        block_size,
        **_,
    ):
        """The five staged buffers; the two outputs read give the batch's rows, slots and tokens."""
        n_spec = block_table.shape[0]
        n_reqs, n_slots = staged_state_indices.shape
        n_tokens = staged_token_indx.shape[0]
        device = block_table.device
        # the window's first column: the block of the request's last token, 0 for an empty request
        first = torch.div(seq_lens.to(torch.int64) - 1, int(block_size), rounding_mode="floor").clamp(min=0)
        columns = first[:, None] + torch.arange(n_slots, device=device)
        state = torch.full((n_reqs, n_slots), NULL_BLOCK_ID, dtype=torch.int32, device=device)
        state[:n_spec] = block_table.gather(1, columns)
        masks = torch.arange(n_reqs, device=device) < n_spec
        offsets = query_start_loc[torch.arange(n_reqs + 1, device=device).clamp(max=n_spec)]
        accepted = torch.ones(n_reqs, dtype=torch.int32, device=device)
        accepted[:n_spec] = num_accepted_tokens
        return {
            "staged_state_indices": state,
            "staged_sequence_masks": masks,
            "staged_token_indx": torch.arange(n_tokens, dtype=torch.int32, device=device),
            "staged_query_start_loc": offsets.to(torch.int32),
            "staged_num_accepted_tokens": accepted,
        }
