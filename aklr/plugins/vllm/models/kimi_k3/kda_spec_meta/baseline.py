# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM's Kimi-K3.1 image runs without AKLR: ``GDNAttentionMetadataBuilder.build`` on a pure speculative-decode
batch staged for a full CUDA graph (``v1/attention/backends/gdn_attn.py``), statement by statement: the aligned
block-table gather (its Triton kernel, copied in ``_triton`` so the baseline runs without vLLM), the query lengths,
the token index, and the five copies into the builder's buffers with the fills of their padding rows. Eight
launches a batch without padding rows; a fill more per buffer with them.

vLLM makes a ninth, which the timed call leaves out: every step it copies the speculative rows' mask from the host
to the device (``async_tensor_h2d``), and the bench's kernel tracer times no graph that holds a copy from host
memory. Here the mask is staged on the device once, outside the timed call (``spec_mask``), and the call copies it
from there. A served Kimi-K3.1 step pays that host-to-device copy, about 10 us each on 8 MI355X (measured by adding
such copies to the step), so the speedup timed against this baseline understates what the op saves a step."""

import torch

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.vllm.models.kimi_k3.kda_spec_meta.reference import NULL_BLOCK_ID

__all__ = ["KimiK3KdaSpecMetaBaseline", "spec_mask"]

# the speculative rows' mask on the device, by row count and device: made once, not in a timed call
_MASKS: dict = {}


def spec_mask(n_spec: int, device: torch.device) -> torch.Tensor:
    """The mask [n_spec] of a batch's speculative rows on ``device``, every one True: copied from the host as
    vLLM's ``async_tensor_h2d`` copies it (a pinned buffer, without blocking) at the first call for that many rows
    on the device, and kept once the copy has landed, so a call on any stream reads it whole. Inside a graph capture
    that finds none staged it is made on the device and not kept: a capture takes no host memory, and what it
    allocates is the graph's."""
    mask = _MASKS.get((n_spec, device))
    if mask is not None:
        return mask
    if device.type != "cuda":
        mask = torch.ones(n_spec, dtype=torch.bool, device=device)
    elif torch.cuda.is_current_stream_capturing():
        return torch.ones(n_spec, dtype=torch.bool, device=device)
    else:
        host = torch.empty(n_spec, dtype=torch.bool, device="cpu", pin_memory=True).fill_(True)
        mask = host.to(device=device, non_blocking=True)
        # kept only once landed: another stream's call would otherwise copy bytes the copy has not written yet
        torch.cuda.current_stream(device).synchronize()
    _MASKS[n_spec, device] = mask
    return mask


class KimiK3KdaSpecMetaBaseline(OpBaseline):
    def baseline(
        self,
        *,
        block_table,
        seq_lens,
        query_start_loc,
        num_accepted_tokens,
        staged_state_indices,
        staged_sequence_masks,
        staged_token_indx,
        staged_query_start_loc,
        staged_num_accepted_tokens,
        block_size=1,
    ):
        """vLLM's statements on the op's operands: the speculative rows of the batch's block table, lengths, offsets
        and accepted counts, into the staged buffers (the builder's); the mask from ``spec_mask``."""
        from aklr.plugins.vllm.models.kimi_k3.kda_spec_meta._triton import mamba_get_block_table_tensor

        n_spec = block_table.shape[0]
        n_slots = staged_state_indices.shape[1]
        device = block_table.device

        block_table_tensor = mamba_get_block_table_tensor(block_table, seq_lens, int(block_size), n_slots)
        # vLLM's async_tensor_h2d of the host mask, a launch a step there: staged outside the call here
        spec_sequence_masks = spec_mask(n_spec, device)
        # vLLM computes the query lengths on the device and reads them on this path nowhere: its launch all the same
        _query_lens = query_start_loc[1:] - query_start_loc[:-1]
        spec_token_indx = torch.arange(staged_token_indx.shape[0], dtype=torch.int32, device=device)
        spec_state_indices_tensor = block_table_tensor[:n_spec, :n_slots]

        staged_state_indices[:n_spec].copy_(spec_state_indices_tensor, non_blocking=True)
        staged_state_indices[n_spec:].fill_(NULL_BLOCK_ID)
        staged_sequence_masks[:n_spec].copy_(spec_sequence_masks[:n_spec], non_blocking=True)
        staged_sequence_masks[n_spec:].fill_(False)
        staged_token_indx.copy_(spec_token_indx, non_blocking=True)
        staged_query_start_loc[: n_spec + 1].copy_(query_start_loc, non_blocking=True)
        staged_query_start_loc[n_spec + 1 :].fill_(query_start_loc[-1])
        staged_num_accepted_tokens[:n_spec].copy_(num_accepted_tokens, non_blocking=True)
        staged_num_accepted_tokens[n_spec:].fill_(1)
        return {
            "staged_state_indices": staged_state_indices,
            "staged_sequence_masks": staged_sequence_masks,
            "staged_token_indx": staged_token_indx,
            "staged_query_start_loc": staged_query_start_loc,
            "staged_num_accepted_tokens": staged_num_accepted_tokens,
        }
