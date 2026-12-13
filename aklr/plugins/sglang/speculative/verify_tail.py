# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The tail of SGLang's DSpark static verify graph in one launch.

After the target's argmax the static greedy epilogue (``DsparkVerifyEpilogue.run_static``) runs five small
kernels: the fused accept tail, the block accept lengths' copy, the engram history commit and the future
relay's two scatters. On MI355X every kernel node of a graph costs about 4.3 us whatever it does, and these
read and write a few bytes a request. One program a request row does all five here, each output as SGLang's
kernels write it.

Taken where the step is SGLang's static greedy accept with its fused accept tail and no simulated bonus
(``SGLANG_DSPARK_SIMULATE_FOLD``), the future relay built; ``AKLR_SGL_VERIFY_TAIL=0`` runs SGLang's code.
"""

from __future__ import annotations

import logging
import os
import sys

import torch
import triton
import triton.language as tl

from aklr.plugins.sglang.hook import sglang_route

__all__: list[str] = []

_LOGGER = logging.getLogger(__name__)

_V100 = (">=1.0.0.dev20261206,<=1.0.0",)
_VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"


@triton.jit
def _verify_tail_kernel(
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
            history_ptr + slot * history_stride + source_col, mask=valid & (source_col < HISTORY_WIDTH), other=0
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


def _enabled() -> bool:
    return os.environ.get("AKLR_SGL_VERIFY_TAIL", "1") != "0"


_logged: set[int] = set()


def _fused(epilogue, io, accept, gate) -> tuple[bool, torch.Tensor | None]:
    """The accept, history commit and relay scatter of ``run_static`` in one launch; ``(False, None)`` where
    SGLang's code runs."""
    verify = sys.modules[_VERIFY]
    cls = verify.DsparkVerifyEpilogue
    bs = io.candidates.shape[0]
    if (
        getattr(accept, "__func__", None) is not cls._accept_static_greedy
        or accept.__self__ is not epilogue
        or epilogue.simulate_fold
        or not epilogue._serves_accept_tail(bs)
        or gate is not epilogue.inject_gate_buf
        or not io.candidates.is_cuda
        or io.candidates.stride(1) != 1
        or epilogue.out_tokens_buf.stride(1) != 1
        or io.req_pool_indices.stride(0) != 1
    ):
        return False, None
    relay = epilogue.future_relay if epilogue._post_fold else None
    if epilogue._post_fold and (epilogue.commit_ctx is None or relay is None):
        return False, None
    history = epilogue.engram_history()
    if history is not None and (history.stride(1) != 1 or history.shape[1] == 0):
        return False, None
    gated = epilogue.folds_commit
    block = epilogue.read_block_accept_lens(bs)
    if block is not None and not block.is_contiguous():
        return False, None
    T = io.candidates.shape[1]
    target_predict = verify.sampling_argmax(io.logits).view(-1)
    sim = epilogue.simulated_correct_len
    seq_lens = io.seq_lens
    dummy = seq_lens
    if bs not in _logged:
        _logged.add(bs)
        _LOGGER.info("aklr: DSpark verify graph bs=%d: accept, history and relay in one launch", bs)
    epilogue._log_accept_tail(bs)
    _verify_tail_kernel[(bs,)](
        io.candidates,
        target_predict,
        seq_lens,
        epilogue.verify_lens_buf,
        gate,
        sim if sim is not None else dummy,
        epilogue.correct_len_buf,
        epilogue.bonus_buf,
        epilogue.cap_trim_lens_buf,
        epilogue.commit_lens_buf,
        epilogue.new_seq_lens_buf,
        epilogue.out_tokens_buf,
        epilogue.gated_commit_lens_buf if gated else dummy,
        block if block is not None else dummy,
        history if history is not None else dummy,
        io.req_pool_indices,
        relay.new_seq_lens if relay is not None else dummy,
        relay.output_tokens if relay is not None else dummy,
        io.candidates.stride(0),
        epilogue.out_tokens_buf.stride(0),
        history.stride(0) if history is not None else 0,
        T=T,
        BLOCK_T=triton.next_power_of_2(T),
        HISTORY_WIDTH=history.shape[1] if history is not None else 1,
        BLOCK_H=triton.next_power_of_2(history.shape[1]) if history is not None else 1,
        HAS_SIM=sim is not None,
        HAS_GATED=gated,
        HAS_BLOCK=block is not None,
        HAS_HISTORY=history is not None,
        HAS_RELAY=relay is not None,
        num_warps=1,
    )
    return True, (epilogue.gated_commit_lens_buf[:bs] if gated else None)


@sglang_route(f"{_VERIFY}.DsparkVerifyEpilogue.run_static", versions=_V100, around=True)
def _run_static(orig, self, io, *, accept, gate, kv_projected=False):
    if not _enabled():
        return orig(self, io, accept=accept, gate=gate, kv_projected=kv_projected)
    taken, gated_commit_lens = _fused(self, io, accept, gate)
    if not taken:
        return orig(self, io, accept=accept, gate=gate, kv_projected=kv_projected)
    committed_engram = self.engram_history() is not None
    if not self.folds_commit:
        return committed_engram
    # run_static's draft-KV commit, as SGLang's
    bs = io.candidates.shape[0]
    cache_loc = io.out_cache_loc
    state_slot = None
    if self.commit_ctx.kv_injector.swa_ring_size is not None:
        state_slot = io.req_pool_indices.view(-1, 1).expand(bs, self.stride).reshape(-1).contiguous()
    deferred_draft_kv = self.deferred_draft_kv
    if deferred_draft_kv is not None and (kv_projected or deferred_draft_kv.join_projection()):
        deferred_draft_kv.stage(
            cache_loc=cache_loc,
            positions=io.positions,
            commit_lens=gated_commit_lens,
            state_slot=state_slot,
        )
        return committed_engram
    self.commit_ctx.kv_injector.inject_target_hidden(
        target_hidden=io.hidden,
        cache_loc=cache_loc,
        cache_loc_2d=cache_loc.view(bs, self.stride),
        positions=io.positions,
        commit_lens=gated_commit_lens,
        state_slot=state_slot,
    )
    return committed_engram
