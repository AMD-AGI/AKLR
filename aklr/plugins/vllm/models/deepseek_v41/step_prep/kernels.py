# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM 0.35.0's step-prep Triton kernels, several launches of vLLM's as one: with a dimension of KV cache groups, or
as parts of one kernel. Imported by the routes at their first launch (it imports vLLM).

``prepare_inputs``: ``_prepare_dflash_inputs_kernel`` itself, called once per group from one grid whose third axis is
the group, each program with its group's slot mappings and block table. vLLM's launches write the same values to the
outputs every group shares (input ids, positions, sample rows, ...); here the groups' programs write them at once,
the same values to the same places.

``swa_meta``: ``_decode_swa_meta_kernel`` of each group in a program of its own, causal (the target's) or the DSpark
draft block's, and ``_token_request_mapping_kernel`` in the first. vLLM's metadata kernel reads each token's request
from the map the mapping kernel wrote before it; here each program computes it with vLLM's ``_token_request`` where
vLLM's kernel loads it (the value the map holds). vLLM's kernel holds a batch of up to 32 rows at once; a program here
takes a larger batch some rows at a time, each next rows' ragged entries after the ones before. ``unfused_swa_meta``
is what vLLM writes where its kernel does not take a batch: the rest of its build.

``target_inputs``: ``_prepare_pos_seq_lens_kernel``, ``_expand_idx_mapping_kernel`` and
``_combine_sampled_and_draft_tokens_kernel`` as parts of one kernel of a program a request, the last after a barrier
(it reads the sequence length the first writes). ``compressed_slots``: ``CompressedSlotMappingKernel``'s kernel as
the first programs of one kernel whose others write the -1s of vLLM's fill of the buffer past the batch's tokens.
``uploads``: copies of int32 words from host memory the device reads, a program a tensor. ``embedding``: a token's
row of the whole embedding table, as vLLM's all-reduce of the ranks' rows leaves it.

A group's pointers and strides reach its programs through a device table, made once for each set of addresses
(vLLM's buffers are persistent: a step's tensors are views at the same addresses)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from vllm.models.deepseek_v41.amd.ops.swa_decode_meta import TAIL_BLOCK
from vllm.models.deepseek_v41.amd.rocm import _copy_ragged_to_graph_buffers
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.mla.compressor_utils import CompressedSlotMappingKernel
from vllm.v1.attention.backends.mla.sparse_swa import (
    _COMPUTE_DSPARK_NONCAUSAL_SWA_INDICES_KERNEL,
    _COMPUTE_SWA_INDICES_AND_LENS_KERNEL,
)
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.attention.ops.metadata import _token_request
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import build_ragged_indices_from_dense
from vllm.v1.worker.gpu.input_batch import (
    _combine_sampled_and_draft_tokens_kernel,
    _expand_idx_mapping_kernel,
    _prepare_pos_seq_lens_kernel,
)
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import _NUM_PAD_PROGRAMS, _prepare_dflash_inputs_kernel

__all__ = [
    "PREPARE_BLOCK",
    "compressed_slots",
    "context_kv",
    "embedding",
    "prepare_inputs",
    "swa_meta",
    "target_inputs",
    "unfused_swa_meta",
    "uploads",
]

# by (device, the groups' addresses and integers): their table, an int64 tensor of addresses and an int32 tensor
# of integers, each [groups, fields]
_TABLES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
# the block of vLLM's _prepare_dflash_inputs_kernel (prepare_dflash_inputs' BLOCK_SIZE)
PREPARE_BLOCK = 128
# vLLM's compressed slot mapping kernel, and the -1s a program of its buffer's fill writes
_compressed_slot_mapping_kernel = CompressedSlotMappingKernel.kernel
_FILL_BLOCK = 1024
# the window metadata's rows a program takes at once: all of a batch of up to 32 (vLLM's MAX_ROWS, and its tile), and
# as many as make _TILE values of the row's block at more (vLLM's tile of 32 rows of the draft block's 256 columns)
_ROWS, _TILE = 32, 8192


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
    # [groups, 8]: slot mapping (int64), is_valid (bool), indices, lens, ragged, indptr, block table, replay start
    # (int32)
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
    NONCAUSAL: tl.constexpr,
):
    group = tl.program_id(0)
    lanes = tl.arange(0, ROWS)
    if group == 0:
        # _token_request_mapping_kernel's map of the first num_map_tokens tokens
        for i in range(0, num_map_tokens, ROWS):
            token = i + lanes
            mapped = _token_request(query_start_loc_ptr, token, num_reqs)
            tl.store(
                token_to_req_ptr + token, tl.where(token < num_mapped, mapped, 0), token < num_map_tokens
            )

    addresses = group_addresses + group * 8
    integers = group_integers + group * 4
    slot_mapping_ptr = tl.load(addresses).to(tl.pointer_type(tl.int64))
    is_valid_ptr = tl.load(addresses + 1).to(tl.pointer_type(tl.int1))
    indices_ptr = tl.load(addresses + 2).to(tl.pointer_type(tl.int32))
    lens_ptr = tl.load(addresses + 3).to(tl.pointer_type(tl.int32))
    ragged_ptr = tl.load(addresses + 4).to(tl.pointer_type(tl.int32))
    indptr_ptr = tl.load(addresses + 5).to(tl.pointer_type(tl.int32))
    block_table_ptr = tl.load(addresses + 6).to(tl.pointer_type(tl.int32))
    replay_start_ptr = tl.load(addresses + 7).to(tl.pointer_type(tl.int32))
    indices_stride = tl.load(integers)
    lens_size = tl.load(integers + 1)
    block_table_stride = tl.load(integers + 2)
    block_size = tl.load(integers + 3)

    # From here on vLLM's _decode_swa_meta_kernel, but for the request of a token, which it loads from the map, and
    # for the rows, ROWS at a time where vLLM's takes them at once: the ragged form's rows after the first ROWS
    # start where the rows before them end (kept).
    cols = tl.arange(0, BLOCK)
    tl.store(indptr_ptr, 0)
    kept = 0
    for first in range(0, num_tokens, ROWS):
        rows = first + lanes
        in_batch = rows < num_tokens
        slot = tl.load(slot_mapping_ptr + rows, mask=in_batch, other=-1)
        req = tl.where(in_batch & (rows < num_mapped), _token_request(query_start_loc_ptr, rows, num_reqs), 0)
        valid = in_batch & (slot >= 0)
        tl.store(is_valid_ptr + rows, valid, mask=in_batch)

        q_start = tl.load(query_start_loc_ptr + req, mask=valid, other=0)
        q_end = tl.load(query_start_loc_ptr + req + 1, mask=valid, other=0)
        seq_len = tl.load(seq_lens_ptr + req, mask=valid, other=0)
        prefix_len = seq_len - (q_end - q_start)
        if NONCAUSAL:
            start = tl.maximum(prefix_len - window_size, 0)
            swa_len = tl.where(valid, seq_len - start, 0)
        else:
            pos = prefix_len + rows - q_start
            start = tl.maximum(pos - (window_size - 1), 0)
            start = tl.maximum(start, tl.load(replay_start_ptr + req, mask=valid, other=0))
            swa_len = tl.where(valid, pos + 1 - start, 0)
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
        ends = kept + tl.cumsum(counts, axis=0)
        tl.store(indptr_ptr + 1 + rows, ends, mask=in_batch)
        rank = tl.cumsum(keep.to(tl.int32), axis=1) - 1
        tl.store(ragged_ptr + (ends - counts)[:, None] + rank, slots, mask=keep)
        kept += tl.sum(counts, axis=0)

    for i in range(num_tokens, lens_size, TAIL):
        offs = i + tl.arange(0, TAIL)
        tl.store(lens_ptr + offs, 0, mask=offs < lens_size)


def swa_meta(token: tuple, launches: Sequence[tuple]) -> None:
    """What vLLM's ``compute_token_to_req_indices`` writes for ``token`` (its arguments) and its
    ``swa_decode_meta.launch`` for each of ``launches`` (theirs, one a group, all causal or all the DSpark draft
    block's, each reading ``token``'s map), in one launch: one program a group, ROWS rows at a time (vLLM's at up
    to its 32 rows, and as many as hold as many values at more)."""
    query_start_loc, out, num_mapped_tokens, num_map_tokens = token
    first = launches[0]
    num_tokens, window_size = first[11], first[12]
    width = first[2].shape[-1]
    block = triton.next_power_of_2(width)
    addresses, integers = _table(
        out.device,
        [tuple(launch[i].data_ptr() for i in (0, 1, 2, 3, 4, 5, 9, 10)) for launch in launches],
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
        BLOCK=block,
        ROWS=min(triton.next_power_of_2(num_tokens), max(_ROWS, _TILE // block)),
        TAIL=TAIL_BLOCK,
        NONCAUSAL=first[14],
        num_warps=4,
    )


def unfused_swa_meta(launch: tuple) -> None:
    """What ``DeepseekV41ROCMAiterSparseSWAMetadataBuilder.build`` writes for the decode batch of ``launch``
    (``swa_decode_meta.launch``'s arguments) where ``swa_decode_meta`` does not take it (a batch over its MAX_ROWS):
    the rest of the build, ``DeepseekSparseSWAMetadataBuilder.build``'s decode rows and their ragged form copied into
    the graph buffers, with vLLM's calls and arguments (the builder's are the launch's), after the token map."""
    (
        slot_mapping,
        is_valid,
        indices,
        lens,
        ragged,
        indptr,
        query_start_loc,
        seq_lens,
        token_to_req,
        block_table,
        replay_start,
        num_tokens,
        window_size,
        block_size,
        noncausal,
    ) = launch
    width = indices.shape[-1]
    torch.ge(slot_mapping, 0, out=is_valid)
    lens[num_tokens:] = 0
    if noncausal:
        _COMPUTE_DSPARK_NONCAUSAL_SWA_INDICES_KERNEL(
            indices,
            lens,
            window_size,
            width,
            query_start_loc,
            seq_lens,
            token_to_req,
            is_valid,
            block_table,
            block_size,
            num_tokens=num_tokens,
            token_offset=0,
        )
    else:
        _COMPUTE_SWA_INDICES_AND_LENS_KERNEL(
            indices,
            lens,
            window_size,
            width,
            lens,
            lens,
            query_start_loc,
            seq_lens,
            token_to_req,
            is_valid,
            block_table,
            block_size,
            replay_start,
            num_tokens=num_tokens,
            token_offset=0,
        )
    rows, row_ends = build_ragged_indices_from_dense(
        indices[:num_tokens].reshape(num_tokens, width), lens[:num_tokens]
    )
    _copy_ragged_to_graph_buffers(rows, row_ends, ragged, indptr, num_tokens, width)


@triton.jit
def _copy_words(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    for i in range(0, n, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=offs < n), mask=offs < n)


@triton.jit(do_not_specialize=["offset0", "n0", "offset1", "n1", "offset2", "n2"])
def _uploads_kernel(
    src_ptr, dst0_ptr, offset0, n0, dst1_ptr, offset1, n1, dst2_ptr, offset2, n2, BLOCK: tl.constexpr
):
    entry = tl.program_id(0)
    if entry == 0:
        _copy_words(src_ptr + offset0, dst0_ptr, n0, BLOCK)
    elif entry == 1:
        _copy_words(src_ptr + offset1, dst1_ptr, n1, BLOCK)
    else:
        _copy_words(src_ptr + offset2, dst2_ptr, n2, BLOCK)


def uploads(host: torch.Tensor, entries: Sequence[tuple[int, torch.Tensor, int]]) -> None:
    """Copy each of up to three ``entries`` (an offset into ``host``, the int32 words of a device tensor, how many)
    from ``host`` (int32 words the device reads in place) in one launch, a program an entry."""
    padded = [*entries, *[(0, host, 0)] * (3 - len(entries))]
    _uploads_kernel[(len(entries),)](
        host,
        *[value for offset, dst, n in padded for value in (dst, offset, n)],
        BLOCK=256,
    )


@triton.jit(do_not_specialize=["num_reqs"])
def _target_inputs_kernel(
    pos_ptr,
    seq_lens_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    num_computed_tokens_ptr,
    max_num_reqs,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    cu_num_logits_ptr,
    input_ids_ptr,
    last_sampled_tokens_ptr,
    prefill_len_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    logits_indices_ptr,
    num_reqs,
    EXPAND: tl.constexpr,
    EXPAND_BLOCK: tl.constexpr,
    COMBINE_BLOCK: tl.constexpr,
    NUM_NEW_SAMPLED_TOKENS: tl.constexpr,
):
    # vLLM's three kernels, a program a request (the second's last program zeroes the sequence lengths after the
    # batch), the third after the request's sequence length is written
    _prepare_pos_seq_lens_kernel(
        pos_ptr,
        seq_lens_ptr,
        idx_mapping_ptr,
        query_start_loc_ptr,
        num_computed_tokens_ptr,
        max_num_reqs,
        1024,
    )
    if tl.program_id(0) < num_reqs:
        if EXPAND:
            _expand_idx_mapping_kernel(
                idx_mapping_ptr,
                expanded_idx_mapping_ptr,
                expanded_local_pos_ptr,
                cu_num_logits_ptr,
                EXPAND_BLOCK,
            )
        tl.debug_barrier()
        _combine_sampled_and_draft_tokens_kernel(
            input_ids_ptr,
            idx_mapping_ptr,
            last_sampled_tokens_ptr,
            query_start_loc_ptr,
            seq_lens_ptr,
            prefill_len_ptr,
            draft_tokens_ptr,
            draft_tokens_stride,
            cu_num_logits_ptr,
            logits_indices_ptr,
            COMBINE_BLOCK,
            NUM_NEW_SAMPLED_TOKENS,
        )


def target_inputs(
    expand: tuple | None, positions: tuple, combine: tuple, logits_indices: torch.Tensor
) -> None:
    """What vLLM's ``expand_idx_mapping`` (``expand``: its arguments and the two tensors it is to fill, or None where
    it is not called), ``prepare_pos_seq_lens`` (``positions``: its arguments) and
    ``combine_sampled_and_draft_tokens`` (``combine``: its arguments, writing ``logits_indices``) write, in one
    launch of a program a request and one more."""
    idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens = positions
    input_ids, _, last_sampled_tokens, _, _, prefill_len, draft_tokens, cu_num_logits, _, num_new_sampled = (
        combine
    )
    num_reqs = idx_mapping.shape[0]
    expanded = (logits_indices, logits_indices) if expand is None else expand[4:]
    _target_inputs_kernel[(num_reqs + 1,)](
        pos,
        seq_lens,
        idx_mapping,
        query_start_loc,
        num_computed_tokens,
        seq_lens.shape[0],
        *expanded,
        cu_num_logits,
        input_ids,
        last_sampled_tokens,
        prefill_len,
        draft_tokens,
        draft_tokens.stride(0),
        logits_indices,
        num_reqs,
        EXPAND=expand is not None,
        EXPAND_BLOCK=1 if expand is None else triton.next_power_of_2(expand[3]),
        COMBINE_BLOCK=triton.next_power_of_2(draft_tokens.shape[-1] + num_new_sampled),
        NUM_NEW_SAMPLED_TOKENS=num_new_sampled,
    )


@triton.jit(do_not_specialize=["block_table_stride", "num_rows", "size"])
def _compressed_slots_kernel(
    compressed_slot_mapping_ptr,
    slot_mapping_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    block_table_ptr,
    block_table_stride,
    block_size,
    dcp_world_size,
    cp_interleave,
    num_rows,
    size,
    COMPRESS_RATIO: tl.constexpr,
    PAD_ID: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
    FILL_BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    if program < num_rows:
        # vLLM's kernel: its request's tokens
        _compressed_slot_mapping_kernel(
            compressed_slot_mapping_ptr,
            slot_mapping_ptr,
            query_start_loc_ptr,
            seq_lens_ptr,
            block_table_ptr,
            block_table_stride,
            block_size,
            dcp_world_size,
            cp_interleave,
            COMPRESS_RATIO,
            PAD_ID,
            TRITON_BLOCK_SIZE,
        )
    else:
        # the fill's -1s past the requests' tokens
        end = tl.load(query_start_loc_ptr + num_rows)
        offs = (program - num_rows) * FILL_BLOCK + tl.arange(0, FILL_BLOCK)
        tl.store(compressed_slot_mapping_ptr + offs, -1, mask=(offs >= end) & (offs < size))


def compressed_slots(call: tuple) -> None:
    """What vLLM's ``get_compressed_slot_mapping`` writes into its buffer for ``call`` (its arguments): the buffer's
    fill with -1 and ``CompressedSlotMappingKernel``'s launch, in one launch."""
    (
        num_tokens,
        slot_mapping,
        query_start_loc,
        seq_lens,
        block_table,
        block_size,
        compress_ratio,
        out,
        dcp_world_size,
        cp_interleave,
    ) = call
    num_rows = block_table.shape[0]
    _compressed_slots_kernel[(num_rows + triton.cdiv(out.numel(), _FILL_BLOCK),)](
        out[:num_tokens],
        slot_mapping,
        query_start_loc,
        seq_lens,
        block_table,
        block_table.stride(0),
        block_size,
        dcp_world_size,
        cp_interleave,
        num_rows,
        out.numel(),
        COMPRESS_RATIO=compress_ratio,
        PAD_ID=-1,
        TRITON_BLOCK_SIZE=CompressedSlotMappingKernel.TRITON_BLOCK_SIZE,
        FILL_BLOCK=_FILL_BLOCK,
    )


@triton.jit
def _embedding_kernel(ids_ptr, table_ptr, out_ptr, vocab, dim, BLOCK: tl.constexpr):
    """A block of a token's row of the table (``vocab`` rows of ``dim`` 16-bit words), a program a block: the row of
    its id, zeros for an id outside the table, a -0.0 as 0.0 (vLLM's all-reduce adds the other ranks' zeros to it)."""
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(ids_ptr + token).to(tl.int64)
    keep = offs < dim
    words = tl.load(table_ptr + row * dim + offs, mask=keep & (row >= 0) & (row < vocab), other=0)
    words = tl.where(words == -32768, tl.zeros_like(words), words)
    tl.store(out_ptr + token.to(tl.int64) * dim + offs, words, mask=keep)


def embedding(table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Each id's row of ``table`` (a 16-bit dtype), as vLLM's embedding of a vocabulary split over the TP group
    leaves it: a new tensor."""
    vocab, dim = table.shape
    out = torch.empty((ids.numel(), dim), dtype=table.dtype, device=table.device)
    if ids.numel():
        block = min(triton.next_power_of_2(dim), 2048)
        _embedding_kernel[(ids.numel(), triton.cdiv(dim, block))](
            ids, table.view(torch.int16), out.view(torch.int16), vocab, dim, BLOCK=block, num_warps=4
        )
    return out


@triton.jit
def _pairwise_sum(s):
    """The sum of a wave's 64 lane values as AITER's wave reduction adds them: adjacent lanes, then adjacent pairs,
    and so on (its quad_perm, row_half_mirror, row_mirror and row_bcast steps, read at the last lane)."""
    s = tl.sum(tl.reshape(s, (32, 2)), axis=1)
    s = tl.sum(tl.reshape(s, (16, 2)), axis=1)
    s = tl.sum(tl.reshape(s, (8, 2)), axis=1)
    s = tl.sum(tl.reshape(s, (4, 2)), axis=1)
    s = tl.sum(tl.reshape(s, (2, 2)), axis=1)
    return tl.sum(s, axis=0)


@triton.jit
def _rotated(even, odd, cos, sin, last):
    """vLLM's GPT-J rotation of a pair as its fused insert's compiled code rounds it: each output one product fused
    into the other's sum, the second's other way round at the last of the insert thread's eight pairs (``last``)."""
    second = tl.where(last, tl.fma(even, sin, odd * cos), tl.fma(odd, cos, even * sin))
    return tl.fma(even, cos, -(odd * sin)), second


@triton.jit
def _context_kv_kernel(
    kv_ptr,
    kv_stride,
    weight_ptr,
    eps_ptr,
    pos_ptr,
    cos_sin_ptr,
    # [layers, 2]: the layer's paged cache (uint8), its slot mapping (int64)
    layer_addresses,
    # [layers, 2]: block size, block stride
    layer_integers,
    FP8_MAX: tl.constexpr,
    MXFP8: tl.constexpr,
):
    """A token's context K/V of a draft layer, a program each: AITER's rmsnorm of the layer's 512 columns of ``kv``
    (``kv_norm``), then vLLM's fused insert's K/V half (GPT-J RoPE on the last 64 dims, bf16, UE8M0-scaled fp8) into
    the layer's fp8_ds_mla cache at the token's slot (none at a slot below 0): V4.1's MXFP8 records (``MXFP8``) or
    V4's. A lane holds 8 dims, as a thread of AITER's 64-thread rmsnorm does."""
    token = tl.program_id(0)
    layer = tl.program_id(1)
    lane = tl.arange(0, 64)
    row = kv_ptr + token.to(tl.int64) * kv_stride + layer * 512 + lane * 8
    weight = weight_ptr + layer * 512 + lane * 8
    # each thread's sum of its squares, in order; then the wave's
    x0 = tl.load(row).to(tl.float32)
    x1 = tl.load(row + 1).to(tl.float32)
    x2 = tl.load(row + 2).to(tl.float32)
    x3 = tl.load(row + 3).to(tl.float32)
    x4 = tl.load(row + 4).to(tl.float32)
    x5 = tl.load(row + 5).to(tl.float32)
    x6 = tl.load(row + 6).to(tl.float32)
    x7 = tl.load(row + 7).to(tl.float32)
    s = x0 * x0
    s = tl.fma(x1, x1, s)
    s = tl.fma(x2, x2, s)
    s = tl.fma(x3, x3, s)
    s = tl.fma(x4, x4, s)
    s = tl.fma(x5, x5, s)
    s = tl.fma(x6, x6, s)
    s = tl.fma(x7, x7, s)
    # rsqrtf(sum / n + epsilon), the epsilon a double
    mean = _pairwise_sum(s) * (1.0 / 512.0)
    rcp = tl.math.rsqrt((mean.to(tl.float64) + tl.load(eps_ptr + layer)).to(tl.float32))
    y0 = ((x0 * rcp) * tl.load(weight).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    y1 = ((x1 * rcp) * tl.load(weight + 1).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    y2 = ((x2 * rcp) * tl.load(weight + 2).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    y3 = ((x3 * rcp) * tl.load(weight + 3).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    y4 = ((x4 * rcp) * tl.load(weight + 4).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    y5 = ((x5 * rcp) * tl.load(weight + 5).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    y6 = ((x6 * rcp) * tl.load(weight + 6).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    y7 = ((x7 * rcp) * tl.load(weight + 7).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    # GPT-J RoPE on dims 448..511 (lanes 56..63): pair q is dims 448 + 2q, 449 + 2q, with cos[q] and sin[q]
    roped = lane >= 56
    pos = tl.load(pos_ptr + token)
    pair = tl.where(roped, (lane - 56) * 4, 0)
    trig = cos_sin_ptr + pos * 64 + pair
    c0, s0 = tl.load(trig, mask=roped, other=1.0), tl.load(trig + 32, mask=roped, other=0.0)
    c1, s1 = tl.load(trig + 1, mask=roped, other=1.0), tl.load(trig + 33, mask=roped, other=0.0)
    c2, s2 = tl.load(trig + 2, mask=roped, other=1.0), tl.load(trig + 34, mask=roped, other=0.0)
    c3, s3 = tl.load(trig + 3, mask=roped, other=1.0), tl.load(trig + 35, mask=roped, other=0.0)
    # the insert's thread holds 8 pairs (two of these lanes): its last is this odd lane's last
    last = (lane % 2) == 1
    r0, r1 = _rotated(y0, y1, c0, s0, False)
    r2, r3 = _rotated(y2, y3, c1, s1, False)
    r4, r5 = _rotated(y4, y5, c2, s2, False)
    r6, r7 = _rotated(y6, y7, c3, s3, last)
    v0 = tl.where(roped, r0.to(tl.bfloat16).to(tl.float32), y0)
    v1 = tl.where(roped, r1.to(tl.bfloat16).to(tl.float32), y1)
    v2 = tl.where(roped, r2.to(tl.bfloat16).to(tl.float32), y2)
    v3 = tl.where(roped, r3.to(tl.bfloat16).to(tl.float32), y3)
    v4 = tl.where(roped, r4.to(tl.bfloat16).to(tl.float32), y4)
    v5 = tl.where(roped, r5.to(tl.bfloat16).to(tl.float32), y5)
    v6 = tl.where(roped, r6.to(tl.bfloat16).to(tl.float32), y6)
    v7 = tl.where(roped, r7.to(tl.bfloat16).to(tl.float32), y7)
    # one UE8M0 scale per 32 dims (4 lanes) of V4.1's MXFP8 record; per 64 dims (8 lanes) of V4's, whose last 64
    # dims (the rotated ones) it keeps in bf16
    m = tl.maximum(tl.maximum(tl.maximum(tl.abs(v0), tl.abs(v1)), tl.maximum(tl.abs(v2), tl.abs(v3))),
                   tl.maximum(tl.maximum(tl.abs(v4), tl.abs(v5)), tl.maximum(tl.abs(v6), tl.abs(v7))))  # fmt: skip
    if MXFP8:
        block_max = tl.maximum(tl.max(tl.reshape(m, (16, 4)), axis=1), 1e-4)
        exponent = tl.math.ceil(tl.math.log2(tl.math.div_rn(block_max, FP8_MAX)))
        inv = tl.reshape(tl.broadcast_to(tl.math.exp2(-exponent)[:, None], (16, 4)), (64,))
    else:
        block_max = tl.maximum(tl.max(tl.reshape(m, (8, 8)), axis=1), 1e-4)
        exponent = tl.math.ceil(tl.math.log2(tl.math.div_rn(block_max, FP8_MAX)))
        inv = tl.reshape(tl.broadcast_to(tl.math.exp2(-exponent)[:, None], (8, 8)), (64,))
    slot = tl.load(tl.load(layer_addresses + layer * 2 + 1).to(tl.pointer_type(tl.int64)) + token)
    if slot >= 0:
        block_size = tl.load(layer_integers + layer * 2)
        block_stride = tl.load(layer_integers + layer * 2 + 1)
        block = (
            tl.load(layer_addresses + layer * 2).to(tl.pointer_type(tl.uint8))
            + (slot // block_size) * block_stride
        )
        encoded = tl.clamp(exponent + 127.0, 0.0, 255.0).to(tl.uint8)
        if MXFP8:
            # [512 fp8 | 16 scales] a token
            record = block + (slot % block_size) * 528
            fp8 = lane >= 0
            tl.store(record + 512 + tl.arange(0, 16), encoded)
        else:
            # [448 fp8 | 64 bf16] a token, then the block's [7 scales | 0] a token
            record = block + (slot % block_size) * 576
            fp8 = lane < 56
            kept = (record + 448).to(tl.pointer_type(tl.bfloat16)) + (lane - 56) * 8
            tl.store(kept, v0.to(tl.bfloat16), mask=roped)
            tl.store(kept + 1, v1.to(tl.bfloat16), mask=roped)
            tl.store(kept + 2, v2.to(tl.bfloat16), mask=roped)
            tl.store(kept + 3, v3.to(tl.bfloat16), mask=roped)
            tl.store(kept + 4, v4.to(tl.bfloat16), mask=roped)
            tl.store(kept + 5, v5.to(tl.bfloat16), mask=roped)
            tl.store(kept + 6, v6.to(tl.bfloat16), mask=roped)
            tl.store(kept + 7, v7.to(tl.bfloat16), mask=roped)
            scales = block + block_size * 576 + (slot % block_size) * 8 + tl.arange(0, 8)
            tl.store(scales, tl.where(tl.arange(0, 8) < 7, encoded, 0).to(tl.uint8))
        data = record + lane * 8
        tl.store(
            data, tl.clamp(v0 * inv, -FP8_MAX, FP8_MAX).to(tl.float8e4nv).to(tl.uint8, bitcast=True), mask=fp8
        )
        tl.store(
            data + 1,
            tl.clamp(v1 * inv, -FP8_MAX, FP8_MAX).to(tl.float8e4nv).to(tl.uint8, bitcast=True),
            mask=fp8,
        )
        tl.store(
            data + 2,
            tl.clamp(v2 * inv, -FP8_MAX, FP8_MAX).to(tl.float8e4nv).to(tl.uint8, bitcast=True),
            mask=fp8,
        )
        tl.store(
            data + 3,
            tl.clamp(v3 * inv, -FP8_MAX, FP8_MAX).to(tl.float8e4nv).to(tl.uint8, bitcast=True),
            mask=fp8,
        )
        tl.store(
            data + 4,
            tl.clamp(v4 * inv, -FP8_MAX, FP8_MAX).to(tl.float8e4nv).to(tl.uint8, bitcast=True),
            mask=fp8,
        )
        tl.store(
            data + 5,
            tl.clamp(v5 * inv, -FP8_MAX, FP8_MAX).to(tl.float8e4nv).to(tl.uint8, bitcast=True),
            mask=fp8,
        )
        tl.store(
            data + 6,
            tl.clamp(v6 * inv, -FP8_MAX, FP8_MAX).to(tl.float8e4nv).to(tl.uint8, bitcast=True),
            mask=fp8,
        )
        tl.store(
            data + 7,
            tl.clamp(v7 * inv, -FP8_MAX, FP8_MAX).to(tl.float8e4nv).to(tl.uint8, bitcast=True),
            mask=fp8,
        )


def context_kv(
    kv: torch.Tensor,
    weights: torch.Tensor,
    eps: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    caches: Sequence[torch.Tensor],
    slot_mappings: Sequence[torch.Tensor],
    block_size: int,
    mxfp8: bool,
) -> None:
    """Each layer's normed, rotated and quantized context K/V into its cache, one launch for every layer: ``kv`` holds
    layer l's rows at columns ``512 l`` on, ``weights`` [layers, 512] their kv_norm weights and ``eps`` [layers]
    (float64) their epsilons; ``caches`` the layers' fp8_ds_mla caches as [blocks, bytes a block], of V4.1's MXFP8
    records (``mxfp8``) or V4's."""
    table, integers = _table(
        kv.device,
        [(cache.data_ptr(), slots.data_ptr()) for cache, slots in zip(caches, slot_mappings, strict=True)],
        [(block_size, cache.stride(0)) for cache in caches],
    )
    if kv.shape[0]:
        _context_kv_kernel[(kv.shape[0], len(caches))](
            kv,
            kv.stride(0),
            weights,
            eps,
            positions,
            cos_sin_cache,
            table,
            integers,
            FP8_MAX=float(torch.finfo(torch.float8_e4m3fn).max),
            MXFP8=mxfp8,
            num_warps=1,
            enable_fp_fusion=False,
        )
