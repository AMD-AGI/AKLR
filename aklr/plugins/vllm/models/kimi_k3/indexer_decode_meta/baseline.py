# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM's Kimi-K3.1 image runs without AKLR: the decode branch of ``DeepseekV32IndexerMetadataBuilder.build``
(``v1/attention/backends/mla/indexer.py``) on a step of live requests of one window each and padding, statement by
statement, as the image's ROCm path takes it (tokens flattened, no varlen kernel, no compression, decode context
parallelism):

- ``torch.diff`` of the rows' offsets into the decode lengths, and their copy for the per-request lengths;
- ``_prepare_global_decode_seq_lens``: two subtractions, a ``repeat_interleave``, two additions and a copy;
- ``_prepare_decode_tensors``: for a step of live requests alone and no padding tokens, vLLM's Triton kernel
  (copied in ``_triton`` so the baseline runs without vLLM) and the fill of the lengths after the step's tokens;
  with padding rows or tokens, its other branch: the same arithmetic again, a second ``repeat_interleave`` for the
  block-table rows, and three fills;
- ``_dcp_localize_decode_seq_lens``: nine elementwise launches (``get_dcp_local_seq_lens``) and a copy.

23 launches for a step without padding, three of them device copies, and no host copy. The rows' offsets, the
builder's ``arange`` and the rank's device scalar are the builder's and the step's own in vLLM, made before the
build: here they are made once by size and device, outside a timed call. vLLM's tensors hold a row a request, the
padding rows too; the op's hold the live rows, which is all the launches read."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3IndexerDecodeMetaBaseline", "get_dcp_local_seq_lens"]

# the device operands vLLM has before the build, by their sizes and device: made once, not in a timed call
_OFFSETS: dict = {}
_ARANGES: dict = {}
_RANKS: dict = {}


def _offsets(n_live: int, n_reqs: int, window: int, device: torch.device) -> torch.Tensor:
    """The rows' token offsets [n_reqs + 1]: a window a live request, the padding rows at the end."""
    key = (n_live, n_reqs, window, device)
    if key not in _OFFSETS:
        _OFFSETS[key] = (torch.arange(n_reqs + 1, dtype=torch.int32, device=device) * window).clamp_(
            max=n_live * window
        )
    return _OFFSETS[key]


def _arange(n: int, device: torch.device) -> torch.Tensor:
    """The builder's arange_buffer, as far as the step's tokens."""
    if (n, device) not in _ARANGES:
        _ARANGES[n, device] = torch.arange(n, dtype=torch.int32, device=device)
    return _ARANGES[n, device]


def _rank(dcp_rank: int, device: torch.device) -> torch.Tensor:
    """The builder's dcp_rank_tensor: the rank as a device scalar."""
    if (dcp_rank, device) not in _RANKS:
        _RANKS[dcp_rank, device] = torch.ones((), dtype=torch.int32, device=device) * dcp_rank
    return _RANKS[dcp_rank, device]


def get_dcp_local_seq_lens(
    seq_lens: torch.Tensor, dcp_size: int, dcp_rank: torch.Tensor, cp_kv_cache_interleave_size: int
) -> torch.Tensor:
    """vLLM's function of that name (``v1/attention/backends/utils.py``) for a rank given as a device scalar, its
    statements as they are: nine launches."""
    seq_lens_tiled = seq_lens.to(torch.int32)
    base = seq_lens_tiled // cp_kv_cache_interleave_size // dcp_size * cp_kv_cache_interleave_size
    remainder = seq_lens_tiled - base * dcp_size
    remainder = torch.clip(remainder - dcp_rank * cp_kv_cache_interleave_size, 0, cp_kv_cache_interleave_size)
    return base + remainder


class KimiK3IndexerDecodeMetaBaseline(OpBaseline):
    def baseline(
        self,
        *,
        block_table,
        seq_lens,
        expanded_block_table,
        staged_seq_lens,
        staged_per_req_decode_lens,
        window=5,
        dcp_size=8,
        dcp_rank=0,
        cp_interleave=1,
        staged_global_seq_lens=None,
        staged_decode_lens=None,
    ):
        """vLLM's statements on the op's operands, the staged buffers the builder's: decode_seq_lens_buffer (as far
        as it is staged), global_decode_seq_lens_buffer, decode_lens_buffer, per_req_decode_lens_buffer and
        expanded_block_table_buffer."""
        from aklr.plugins.vllm.models.kimi_k3.indexer_decode_meta._triton import prepare_uniform_decode

        device = block_table.device
        n_live = block_table.shape[0]
        num_decodes = staged_per_req_decode_lens.shape[0]
        num_decode_tokens = expanded_block_table.shape[0]
        if staged_global_seq_lens is None:
            staged_global_seq_lens = torch.empty(num_decode_tokens, dtype=torch.int32, device=device)
        if staged_decode_lens is None:
            staged_decode_lens = torch.empty(num_decode_tokens, dtype=torch.int32, device=device)
        window, dcp_size, cp_interleave = int(window), int(dcp_size), int(cp_interleave)
        query_start_loc = _offsets(n_live, num_decodes, window, device)
        arange_buffer = _arange(num_decode_tokens, device)
        # what vLLM reads on the host: the rows' lengths, their largest and whether all are it
        actual_expanded = n_live * window
        max_decode_len = window
        is_uniform = n_live == num_decodes and num_decodes * max_decode_len == num_decode_tokens

        torch.diff(query_start_loc[: num_decodes + 1], out=staged_decode_lens[:num_decodes])
        staged_per_req_decode_lens[:num_decodes].copy_(staged_decode_lens[:num_decodes])
        decode_lens = staged_decode_lens[:n_live]
        row_starts = query_start_loc[:n_live]

        # _prepare_global_decode_seq_lens
        expanded_offsets = torch.repeat_interleave(
            seq_lens - decode_lens - row_starts, decode_lens, output_size=actual_expanded
        )
        staged_global_seq_lens[:actual_expanded] = expanded_offsets + arange_buffer[:actual_expanded] + 1
        staged_global_seq_lens[actual_expanded:num_decode_tokens] = 0

        # _prepare_decode_tensors, without a native kernel
        if is_uniform:
            prepare_uniform_decode(
                seq_lens,
                staged_seq_lens,
                block_table,
                expanded_block_table,
                staged_decode_lens,
                num_decode_tokens,
                max_decode_len,
            )
            staged_seq_lens[num_decode_tokens:] = 0
        else:
            expanded_offsets = torch.repeat_interleave(
                seq_lens - decode_lens - row_starts, decode_lens, output_size=actual_expanded
            )
            staged_seq_lens[:actual_expanded] = expanded_offsets + arange_buffer[:actual_expanded] + 1
            staged_seq_lens[actual_expanded:] = 0
            expanded_block_table[:actual_expanded] = torch.repeat_interleave(
                block_table, decode_lens, dim=0, output_size=actual_expanded
            )
            if actual_expanded < num_decode_tokens:
                expanded_block_table[actual_expanded:num_decode_tokens, 0] = 0
            staged_decode_lens[:num_decode_tokens] = 1

        # _dcp_localize_decode_seq_lens: the expanded lengths in place
        local = staged_seq_lens[:num_decode_tokens]
        local.copy_(get_dcp_local_seq_lens(local, dcp_size, _rank(int(dcp_rank), device), cp_interleave))
        return {
            "staged_seq_lens": staged_seq_lens,
            "staged_global_seq_lens": staged_global_seq_lens,
            "staged_decode_lens": staged_decode_lens,
            "staged_per_req_decode_lens": staged_per_req_decode_lens,
        }
