# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM 0.35.0's draft-prep Triton kernels with a dimension of KV cache groups: one launch for what vLLM launches
once a group. Imported by the routes at their first launch (it imports vLLM).

``prepare_inputs``: ``_prepare_dflash_inputs_kernel`` itself, called once per group from one grid whose third axis is
the group, each program with its group's slot mappings and block table. vLLM's launches write the same values to the
outputs every group shares (input ids, positions, sample rows, ...); here the groups' programs write them at once,
the same values to the same places.

``swa_meta``: ``_decode_swa_meta_kernel`` of each group in a program of its own, and ``_token_request_mapping_kernel``
in the first. vLLM's metadata kernel reads each token's request from the map the mapping kernel wrote before it; here
each program computes it with vLLM's ``_token_request`` where vLLM's kernel loads it (the value the map holds), and
nothing else of vLLM's kernel changes.

A group's pointers and strides reach its programs through a device table, made once for each set of addresses
(vLLM's buffers are persistent: a step's tensors are views at the same addresses)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from vllm.models.deepseek_v41.amd.ops.swa_decode_meta import TAIL_BLOCK
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.attention.ops.metadata import _token_request
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import _NUM_PAD_PROGRAMS, _prepare_dflash_inputs_kernel

__all__ = ["PREPARE_BLOCK", "prepare_inputs", "swa_meta"]

# by (device, the groups' addresses and integers): their table, an int64 tensor of addresses and an int32 tensor
# of integers, each [groups, fields]
_TABLES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
# the block of vLLM's _prepare_dflash_inputs_kernel (prepare_dflash_inputs' BLOCK_SIZE)
PREPARE_BLOCK = 128


def _table(device: torch.device, addresses: Sequence[Sequence[int]], integers: Sequence[Sequence[int]]):
    key = (device, tuple(map(tuple, addresses)), tuple(map(tuple, integers)))
    if key not in _TABLES:
        _TABLES[key] = (
            torch.tensor(addresses, dtype=torch.int64, device=device),
            torch.tensor(integers, dtype=torch.int32, device=device),
        )
    return _TABLES[key]


@triton.jit(do_not_specialize=["num_reqs"])
def _prepare_dflash_inputs_groups_kernel(
    out_input_ids_ptr,
    out_query_positions_ptr,
    out_is_padding_ptr,
    out_query_start_loc_ptr,
    out_seq_lens_ptr,
    out_context_positions_ptr,
    out_sample_indices_ptr,
    out_sample_pos_ptr,
    out_sample_idx_mapping_ptr,
    out_temperature_ptr,
    out_seeds_ptr,
    target_positions_ptr,
    target_query_start_loc_ptr,
    idx_mapping_ptr,
    last_sampled_ptr,
    next_prefill_tokens_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    temperature_ptr,
    seeds_ptr,
    # [groups, 3]: query slot mapping (int64), context slot mapping (int64), block table (int32)
    group_addresses,
    # [groups, 3]: block table stride, block size, block stride
    group_integers,
    parallel_drafting_token_id,
    num_query_per_req,
    num_speculative_steps,
    max_num_reqs,
    max_num_tokens,
    max_model_len,
    cp_rank,
    num_reqs,
    SAMPLE_FROM_ANCHOR: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_PAD_PROGRAMS: tl.constexpr,
):
    group = tl.program_id(2)
    addresses = group_addresses + group * 3
    integers = group_integers + group * 3
    _prepare_dflash_inputs_kernel(
        out_input_ids_ptr,
        out_query_positions_ptr,
        out_is_padding_ptr,
        out_query_start_loc_ptr,
        out_seq_lens_ptr,
        tl.load(addresses).to(tl.pointer_type(tl.int64)),
        out_context_positions_ptr,
        tl.load(addresses + 1).to(tl.pointer_type(tl.int64)),
        out_sample_indices_ptr,
        out_sample_pos_ptr,
        out_sample_idx_mapping_ptr,
        out_temperature_ptr,
        out_seeds_ptr,
        target_positions_ptr,
        target_query_start_loc_ptr,
        idx_mapping_ptr,
        last_sampled_ptr,
        next_prefill_tokens_ptr,
        num_sampled_ptr,
        num_rejected_ptr,
        temperature_ptr,
        seeds_ptr,
        tl.load(addresses + 2).to(tl.pointer_type(tl.int32)),
        tl.load(integers),
        parallel_drafting_token_id,
        tl.load(integers + 1),
        tl.load(integers + 2),
        num_query_per_req,
        num_speculative_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        cp_rank,
        num_reqs,
        SAMPLE_FROM_ANCHOR,
        PAD_SLOT_ID,
        CP_SIZE,
        CP_INTERLEAVE,
        BLOCK_SIZE,
        NUM_PAD_PROGRAMS,
    )


def prepare_inputs(calls: Sequence[tuple], num_reqs: int, num_blocks: int) -> None:
    """What vLLM's ``prepare_dflash_inputs`` writes for each of ``calls`` (its arguments, one call a group, the same
    but for the group's slot mappings, block table, block size and block stride), in one launch."""
    (
        input_buffers,
        _,
        context_positions,
        _,
        sample_indices,
        sample_pos,
        sample_idx_mapping,
        temperature,
        seeds,
        input_batch,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        input_temperature,
        input_seeds,
        _,
        _,
        _,
        cp_rank,
        cp_size,
        cp_interleave,
        parallel_drafting_token_id,
        num_query_per_req,
        num_speculative_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        sample_from_anchor,
        _,
    ) = calls[0]
    addresses, integers = _table(
        context_positions.device,
        [(call[1].data_ptr(), call[3].data_ptr(), call[16].data_ptr()) for call in calls],
        [(call[16].stride(0), call[17], call[18]) for call in calls],
    )
    _prepare_dflash_inputs_groups_kernel[(num_reqs + _NUM_PAD_PROGRAMS, num_blocks, len(calls))](
        input_buffers.input_ids,
        input_buffers.positions,
        input_buffers.is_padding,
        input_buffers.query_start_loc,
        input_buffers.seq_lens,
        context_positions,
        sample_indices,
        sample_pos,
        sample_idx_mapping,
        temperature,
        seeds,
        input_batch.positions,
        input_batch.query_start_loc,
        input_batch.idx_mapping,
        last_sampled,
        next_prefill_tokens,
        num_sampled,
        num_rejected,
        input_temperature,
        input_seeds,
        addresses,
        integers,
        parallel_drafting_token_id,
        num_query_per_req,
        num_speculative_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        cp_rank,
        num_reqs,
        SAMPLE_FROM_ANCHOR=sample_from_anchor,
        PAD_SLOT_ID=PAD_SLOT_ID,
        CP_SIZE=cp_size,
        CP_INTERLEAVE=cp_interleave,
        BLOCK_SIZE=PREPARE_BLOCK,
        NUM_PAD_PROGRAMS=_NUM_PAD_PROGRAMS,
    )


@triton.jit(do_not_specialize=["num_reqs", "num_mapped", "num_map_tokens", "num_tokens"])
def _decode_swa_meta_groups_kernel(
    # [groups, 7]: slot mapping (int64), is_valid (bool), indices, lens, ragged, indptr, block table (int32)
    group_addresses,
    # [groups, 4]: the indices' row stride, the lens' size, the block table's row stride, the block size
    group_integers,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_ptr,
    num_reqs,
    num_mapped,
    num_map_tokens,
    num_tokens,
    window_size,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    TAIL: tl.constexpr,
):
    group = tl.program_id(0)
    rows = tl.arange(0, ROWS)
    if group == 0:
        # _token_request_mapping_kernel's map of the first num_map_tokens tokens
        for i in range(0, num_map_tokens, ROWS):
            token = i + rows
            mapped = _token_request(query_start_loc_ptr, token, num_reqs)
            tl.store(
                token_to_req_ptr + token, tl.where(token < num_mapped, mapped, 0), token < num_map_tokens
            )

    addresses = group_addresses + group * 7
    integers = group_integers + group * 4
    slot_mapping_ptr = tl.load(addresses).to(tl.pointer_type(tl.int64))
    is_valid_ptr = tl.load(addresses + 1).to(tl.pointer_type(tl.int1))
    indices_ptr = tl.load(addresses + 2).to(tl.pointer_type(tl.int32))
    lens_ptr = tl.load(addresses + 3).to(tl.pointer_type(tl.int32))
    ragged_ptr = tl.load(addresses + 4).to(tl.pointer_type(tl.int32))
    indptr_ptr = tl.load(addresses + 5).to(tl.pointer_type(tl.int32))
    block_table_ptr = tl.load(addresses + 6).to(tl.pointer_type(tl.int32))
    indices_stride = tl.load(integers)
    lens_size = tl.load(integers + 1)
    block_table_stride = tl.load(integers + 2)
    block_size = tl.load(integers + 3)

    # From here on vLLM's _decode_swa_meta_kernel with NONCAUSAL, but for the request of a token, which it loads
    # from the map.
    cols = tl.arange(0, BLOCK)
    in_batch = rows < num_tokens
    slot = tl.load(slot_mapping_ptr + rows, mask=in_batch, other=-1)
    req = tl.where(in_batch & (rows < num_mapped), _token_request(query_start_loc_ptr, rows, num_reqs), 0)
    valid = in_batch & (slot >= 0)
    tl.store(is_valid_ptr + rows, valid, mask=in_batch)

    q_start = tl.load(query_start_loc_ptr + req, mask=valid, other=0)
    q_end = tl.load(query_start_loc_ptr + req + 1, mask=valid, other=0)
    seq_len = tl.load(seq_lens_ptr + req, mask=valid, other=0)
    prefix_len = seq_len - (q_end - q_start)
    start = tl.maximum(prefix_len - window_size, 0)
    swa_len = tl.where(valid, seq_len - start, 0)
    tl.store(lens_ptr + rows, swa_len, mask=in_batch)

    p = start[:, None] + cols[None, :]
    inside = (cols[None, :] < swa_len[:, None]) & (cols[None, :] < WIDTH)
    block = tl.load(
        block_table_ptr + req[:, None] * block_table_stride + p // block_size,
        mask=inside,
        other=0,
    )
    slots = tl.where(inside, block * block_size + p % block_size, -1)
    tl.store(
        indices_ptr + rows[:, None] * indices_stride + cols[None, :],
        slots,
        mask=in_batch[:, None] & (cols[None, :] < WIDTH),
    )

    keep = inside & (slots >= 0)
    counts = tl.sum(keep.to(tl.int32), axis=1)
    ends = tl.cumsum(counts, axis=0)
    tl.store(indptr_ptr, 0)
    tl.store(indptr_ptr + 1 + rows, ends, mask=in_batch)
    rank = tl.cumsum(keep.to(tl.int32), axis=1) - 1
    tl.store(ragged_ptr + (ends - counts)[:, None] + rank, slots, mask=keep)

    for i in range(num_tokens, lens_size, TAIL):
        offs = i + tl.arange(0, TAIL)
        tl.store(lens_ptr + offs, 0, mask=offs < lens_size)


def swa_meta(token: tuple, launches: Sequence[tuple]) -> None:
    """What vLLM's ``compute_token_to_req_indices`` writes for ``token`` (its arguments) and its
    ``swa_decode_meta.launch`` for each of ``launches`` (theirs: the DSpark draft block's, one a group, the token
    map ``token``'s), in one launch."""
    query_start_loc, out, num_mapped_tokens, num_map_tokens = token
    first = launches[0]
    num_tokens, window_size = first[11], first[12]
    width = first[2].shape[-1]
    addresses, integers = _table(
        out.device,
        [tuple(launch[i].data_ptr() for i in (0, 1, 2, 3, 4, 5, 9)) for launch in launches],
        [(launch[2].stride(0), launch[3].shape[0], launch[9].stride(0), launch[13]) for launch in launches],
    )
    _decode_swa_meta_groups_kernel[(len(launches),)](
        addresses,
        integers,
        query_start_loc,
        first[7],
        out,
        query_start_loc.shape[0] - 1,
        num_mapped_tokens,
        num_map_tokens,
        num_tokens,
        window_size,
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        ROWS=triton.next_power_of_2(num_tokens),
        TAIL=TAIL_BLOCK,
        num_warps=4,
    )
