# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The one launch of ``verify_tail``: a request row's accept, block accept length, engram history commit and
future relay scatter, each output as SGLang's kernels write it."""

import triton
import triton.language as tl


@triton.jit
def verify_tail_kernel(
    candidates_ptr,
    target_ptr,
    seq_lens_ptr,
    verify_lens_ptr,
    gate_ptr,
    sim_ptr,
    correct_out_ptr,
    bonus_out_ptr,
    cap_trim_out_ptr,
    commit_out_ptr,
    new_seq_out_ptr,
    out_tokens_ptr,
    gated_out_ptr,
    block_out_ptr,
    history_ptr,
    slots_ptr,
    relay_seq_ptr,
    relay_tok_ptr,
    cand_stride,
    out_tokens_stride,
    history_stride,
    T: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HISTORY_WIDTH: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SIM: tl.constexpr,
    HAS_GATED: tl.constexpr,
    HAS_BLOCK: tl.constexpr,
    HAS_HISTORY: tl.constexpr,
    HAS_RELAY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    # static_accept_tail (no simulated bonus)
    offs = tl.arange(0, BLOCK_T)
    in_t = offs < T
    in_draft = offs < T - 1
    drafts = tl.load(candidates_ptr + row * cand_stride + 1 + offs, mask=in_draft, other=-1)
    if HAS_SIM:
        correct = tl.load(sim_ptr).to(tl.int32)
    else:
        targets = tl.load(target_ptr + row * T + offs, mask=in_draft, other=-2)
        eq = (drafts == targets) & in_draft
        correct = tl.min(tl.where(eq, BLOCK_T, offs), 0).to(tl.int32)
    bonus = tl.load(target_ptr + row * T + correct).to(tl.int64)
    commit = correct + 1
    new_seq = tl.load(seq_lens_ptr + row) + commit
    tl.store(correct_out_ptr + row, correct)
    tl.store(bonus_out_ptr + row, bonus)
    tl.store(cap_trim_out_ptr + row, 0)
    tl.store(commit_out_ptr + row, commit)
    tl.store(new_seq_out_ptr + row, new_seq)
    token = tl.where(offs == correct, bonus, tl.where(offs < correct, drafts.to(tl.int64), 0))
    tl.store(out_tokens_ptr + row * out_tokens_stride + offs, token, mask=in_t)
    verify_len = tl.load(verify_lens_ptr + row)
    gate = tl.load(gate_ptr)
    if HAS_GATED:
        tl.store(gated_out_ptr + row, tl.minimum(commit, verify_len.to(tl.int32)) * gate)
    # read_block_accept_lens().copy_(commit_lens)
    if HAS_BLOCK:
        tl.store(block_out_ptr + row, commit)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    # engram_commit_history, gated: anchor + correct drafts appended, the oldest dropped
    if HAS_HISTORY:
        live = (verify_len != 0) & (gate != 0)
        col = tl.arange(0, BLOCK_H)
        source_col = commit + col
        valid = (col < HISTORY_WIDTH) & live
        old = tl.load(
            history_ptr + slot * history_stride + source_col,
            mask=valid & (source_col < HISTORY_WIDTH),
            other=0,
        )
        new = tl.load(
            candidates_ptr + row * cand_stride + source_col - HISTORY_WIDTH,
            mask=valid & (source_col >= HISTORY_WIDTH),
            other=0,
        )
        values = tl.where(source_col < HISTORY_WIDTH, old, new)
        tl.debug_barrier()
        tl.store(history_ptr + slot * history_stride + col, values, mask=valid)
    # _scatter_future_relay
    if HAS_RELAY:
        tl.store(relay_seq_ptr + slot, new_seq)
        tl.store(relay_tok_ptr + slot, bonus)
