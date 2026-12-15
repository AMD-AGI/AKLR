# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The tail of SGLang's DSpark static verify graph in one launch.

After the target's argmax the static greedy epilogue (``DsparkVerifyEpilogue.run_static``) runs five small
kernels: the fused accept tail, the block accept lengths' copy, the engram history commit and the future
relay's two scatters. On MI355X every kernel node of a graph costs about 4.3 us whatever it does, and these
read and write a few bytes a request. One program a request row does all five here, each output as SGLang's
kernels write it.

Taken where the step is SGLang's static greedy accept with its fused accept tail and no simulated bonus
(``SGLANG_DSPARK_SIMULATE_FOLD``), the future relay built.
"""

from __future__ import annotations

import logging
import sys

import torch

from aklr.plugins.sglang.hook import sglang_route

__all__: list[str] = []

_LOGGER = logging.getLogger(__name__)

_V100 = ("1.0.0",)
_VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"


_logged: set[int] = set()


def _takes(epilogue, io, accept, gate) -> bool:
    """Whether the launch serves ``run_static``: SGLang's static greedy accept with its fused accept tail, no
    simulated bonus, the step's gate; device tensors of the layouts it reads; the future relay built where the
    step scatters to it (SGLang's first warmup builds it); a history of columns."""
    cls = sys.modules[_VERIFY].DsparkVerifyEpilogue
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
        return False
    if epilogue._post_fold and (epilogue.commit_ctx is None or epilogue.future_relay is None):
        return False
    history = epilogue.engram_history()
    if history is not None and (history.stride(1) != 1 or history.shape[1] == 0):
        return False
    block = epilogue.read_block_accept_lens(bs)
    return block is None or block.is_contiguous()


def _fused(epilogue, io, accept, gate) -> tuple[bool, torch.Tensor | None]:
    """The accept, history commit and relay scatter of ``run_static`` in one launch; ``(False, None)`` where
    SGLang's code runs."""
    if not _takes(epilogue, io, accept, gate):
        return False, None
    target_predict = sys.modules[_VERIFY].sampling_argmax(io.logits).view(-1)
    bs = io.candidates.shape[0]
    relay = epilogue.future_relay if epilogue._post_fold else None
    history = epilogue.engram_history()
    gated = epilogue.folds_commit
    block = epilogue.read_block_accept_lens(bs)
    import triton

    from aklr.plugins.sglang.speculative._verify_tail_triton import verify_tail_kernel

    T = io.candidates.shape[1]
    sim = epilogue.simulated_correct_len
    seq_lens = io.seq_lens
    dummy = seq_lens
    if bs not in _logged:
        _logged.add(bs)
        _LOGGER.info("aklr: DSpark verify graph bs=%d: accept, history and relay in one launch", bs)
    epilogue._log_accept_tail(bs)
    verify_tail_kernel[(bs,)](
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
