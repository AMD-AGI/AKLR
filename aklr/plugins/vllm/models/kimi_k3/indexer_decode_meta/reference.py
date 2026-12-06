# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The indexer's staged decode metadata from its statement: every value an int32, so the reference is exact."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["KimiK3IndexerDecodeMetaReference", "dcp_local_lens"]


def dcp_local_lens(lens: torch.Tensor, dcp_size: int, dcp_rank: int, cp_interleave: int) -> torch.Tensor:
    """Of the first ``lens`` tokens of a sequence, those rank ``dcp_rank`` of ``dcp_size`` holds, the ranks taking
    ``cp_interleave`` tokens in turn (vLLM's get_dcp_local_seq_lens): whole rounds, then this rank's share of the
    round under way."""
    rounds = torch.div(lens, cp_interleave * dcp_size, rounding_mode="floor") * cp_interleave
    under_way = lens - rounds * dcp_size
    return rounds + (under_way - dcp_rank * cp_interleave).clamp(0, cp_interleave)


class KimiK3IndexerDecodeMetaReference(OpReference):
    def reference(
        self,
        *,
        block_table,
        seq_lens,
        expanded_block_table,
        staged_seq_lens,
        staged_per_req_decode_lens,
        window,
        dcp_size,
        dcp_rank,
        cp_interleave,
        **_,
    ):
        """The four staged buffers and the expanded block table as the call leaves it; the tensors passed give the
        live requests, the batch's rows and tokens, and how far the lengths are staged."""
        n_live = block_table.shape[0]
        n_reqs = staged_per_req_decode_lens.shape[0]
        n_tokens = expanded_block_table.shape[0]
        device = block_table.device
        live_tokens = n_live * window
        token = torch.arange(live_tokens, device=device)
        request, step = token // window, token % window
        global_lens = torch.zeros(n_tokens, dtype=torch.int64, device=device)
        global_lens[:live_tokens] = seq_lens.to(torch.int64)[request] - window + step + 1
        local_lens = torch.zeros(staged_seq_lens.shape[0], dtype=torch.int64, device=device)
        local_lens[:live_tokens] = dcp_local_lens(
            global_lens[:live_tokens], int(dcp_size), int(dcp_rank), int(cp_interleave)
        )
        expanded = expanded_block_table.clone()
        expanded[:live_tokens] = block_table[request]
        expanded[live_tokens:, 0] = 0
        return {
            "staged_seq_lens": local_lens.to(torch.int32),
            "staged_global_seq_lens": global_lens.to(torch.int32),
            "staged_decode_lens": torch.ones(n_tokens, dtype=torch.int32, device=device),
            "staged_per_req_decode_lens": (torch.arange(n_reqs, device=device) < n_live).to(torch.int32)
            * window,
            "expanded_block_table": expanded,
        }
