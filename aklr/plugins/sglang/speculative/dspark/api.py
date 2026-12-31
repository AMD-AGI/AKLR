# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The ops of DSpark's verify step and their routes on SGLang 1.0.0, in sections after the ops: the verify logits
kept on the TP ranks' shards, the static verify graph's tail, the target's end (norm, LM head, argmax and verify
tail in one launch), and the seams between the step's graph replays (including the draft sampler's write into the
verify graph's input buffer)."""

from __future__ import annotations

import ctypes
import functools
import itertools
import logging
import os
import sys
import time
from typing import NamedTuple

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.deepseek_v41.api import draft_commit_call, serves_flash
from aklr.plugins.sglang.speculative.dspark.contract import (
    DSPARK_RELAY_GATHER,
    DSPARK_REPLAY_INPUTS,
    DSPARK_SHARD_ARGMAX,
    DSPARK_SIMULATED_STEP,
    DSPARK_STEP_INPUTS,
    DSPARK_STEP_RESULTS,
    DSPARK_VERIFY_TAIL,
)

__all__ = [
    "dspark_relay_gather",
    "dspark_replay_inputs",
    "dspark_shard_argmax",
    "dspark_simulated_step",
    "dspark_step_inputs",
    "dspark_step_results",
    "dspark_verify_tail",
    "hold_head",
    "host_buffer",
    "is_capturing",
    "log_once",
    "norm_is_plain",
    "settle",
    "shard_argmax",
]

_LOGGER = logging.getLogger(__name__)

_VERSIONS = ("1.0.0",)
_VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"

_logged: set[str] = set()


def log_once(key: str, message: str) -> None:
    if key not in _logged:
        _logged.add(key)
        _LOGGER.info(message)


_log_once = log_once


@api(DSPARK_SHARD_ARGMAX)
def dspark_shard_argmax(shard, pad=0, tp_size=4, index=None): ...


@api(DSPARK_VERIFY_TAIL)
def dspark_verify_tail(
    candidates,
    target_predict,
    seq_lens,
    verify_lens,
    gate,
    req_pool_indices,
    history,
    relay_seq_lens,
    relay_tokens,
    simulated_correct_len=None,
    correct_len=None,
    bonus=None,
    cap_trim_lens=None,
    commit_lens=None,
    new_seq_lens=None,
    out_tokens=None,
    gated_commit_lens=None,
    block_accept_lens=None,
): ...


@api(DSPARK_STEP_RESULTS)
def dspark_step_results(
    next_token_ids,
    accept_lens,
    block_accept_lens,
    next_token_ids_out=None,
    accept_lens_out=None,
    block_accept_lens_out=None,
): ...


@api(DSPARK_REPLAY_INPUTS)
def dspark_replay_inputs(
    input_ids,
    positions,
    out_cache_loc,
    req_pool_indices,
    seq_lens,
    metadata_out_cache_loc,
    graph_input_ids=None,
    graph_positions=None,
    graph_out_cache_loc=None,
    graph_req_pool_indices=None,
    graph_seq_lens=None,
): ...


@api(DSPARK_SIMULATED_STEP)
def dspark_simulated_step(correct_len, simulated_correct_len=3, simulated_bonus_seed=1, seed=None): ...


@api(DSPARK_STEP_INPUTS)
def dspark_step_inputs(
    next_token_ids,
    accept_lens,
    block_accept_lens,
    future_indices,
    new_seq_lens,
    output_tokens,
    req_pool_indices,
    req_to_token,
    draft_ids,
    ticket=1,
    simulated_correct_len=3,
    simulated_bonus_seed=1,
    next_token_ids_out=None,
    accept_lens_out=None,
    block_accept_lens_out=None,
    results_done=None,
    seq_lens=None,
    bonus_tokens=None,
    positions=None,
    cache_loc=None,
    draft_input_ids=None,
    draft_positions=None,
    draft_cache_loc=None,
    draft_metadata_cache_loc=None,
    graph_req_pool_indices=None,
    graph_seq_lens=None,
    verify_positions=None,
    verify_cache_loc=None,
    verify_metadata_cache_loc=None,
    correct_len=None,
    seed=None,
): ...


@api(DSPARK_RELAY_GATHER)
def dspark_relay_gather(future_indices, new_seq_lens, output_tokens, seq_lens=None, bonus_tokens=None): ...


# --- verify logits --------------------------------------------------------------------------------------------

# DSpark's verify logits on a vocabulary split over TP ranks: they cross the ranks when something reads them, not at
# every step.
#
# SGLang's target verify computes each rank's shard of the logits (``[rows, vocab / tp]`` in the head's dtype),
# all-gathers the whole ``[rows, vocab]`` row, casts it to the float32 logits buffer and, in a static verify graph
# whose accept is the fused greedy tail, takes its row argmax: the gather is as long as the link takes for the bytes
# (0.38 ms of a 22.7 ms decode iteration at 32 requests on MI355X TP2), and a step whose rows are all greedy reads
# nothing else of them.
#
# Here a static verify graph keeps the shard on the rank, and its tail's argmax is the best of each rank's best, NaN
# first and the lowest index among equals as the tail's ``sampling_argmax`` (``torch.argmax`` on ROCm), in one launch
# a rank whose ranks swap their bests through peer memory (``dspark_shard_argmax``, where the TP group is
# torch.distributed's default group on one host), so the graph leaves the logits buffer unwritten. After a replay whose step is
# not the graph's own greedy accept (a sampled row, logprobs, a watermark, an accept that is not folded), the shards
# are gathered into the buffer before anything reads it, as SGLang's graph would have left it. A graph whose rows the
# op does not serve gathers the shards into the buffer itself, for SGLang's argmax.
#
# Taken only for DeepSeek-V4.1-Flash (models/deepseek_v41's ``serves_flash``) and where SGLang's own code path is the
# plain one: a DSpark static verify graph with the fused accept tail at
# every batch size (``SGLANG_DSPARK_FUSED_ACCEPT_TAIL``, which models/deepseek_v41's model init route turns on for
# DeepSeek-V4.1-Flash) and no ``SGLANG_DSPARK_SIMULATE_FOLD``; a head that is one bf16 weight (no LoRA, no quantized
# or fp32 head, not gfx1250's aiter head nor a megakernel's verify head), no logit scale, soft cap or bias; TP without
# DP attention; no worker that defers the gather or keeps the shards itself; none of SGLang's observers of the verify
# logits. Anything else runs SGLang's code.

_LOGITS = "sglang.srt.layers.logits_processor.LogitsProcessor"
# SGLang's observers that read a step's verify logits after its accept
_OBSERVERS = (
    "SGLANG_DSPARK_STS_COLLECT_PATH",
    "SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS",
    "SGLANG_DSPARK_BLOCK_ACCEPT_ESTIMATE_PATH",
    "SGLANG_DSPARK_BLOCK_ACCEPT_ONLINE_INTERVAL",
)


def _observed() -> bool:
    return any(os.environ.get(name) not in (None, "", "0") for name in _OBSERVERS)


class _State:
    """The process's target verify (one target a scheduler process)."""

    def __init__(self):
        self.epilogue = None  # the DsparkVerifyEpilogue, once built
        self.off = None  # why no graph keeps its shards, once one did not
        self.processor = None  # the target's LogitsProcessor
        self.base = None  # SGLang's shared logits buffer, every graph's rows its first
        self.shards = None  # [the buffer's rows, shard] in the head's dtype: every graph's rows its first
        self.sizes = set()  # the rows of the captured graphs
        self.pad = 0  # the gathered row's last columns past the vocabulary, the last rank's
        self.ranks = None  # the TP group's size where it is the default group (_one_launch_ranks)
        self.warmed = set()  # the rows the op was first called at, outside a capture
        self.unserved = {}  # rows -> why the op does not serve them, as its first call returned
        self.pending = None  # (processor, buffer) of the capture between its logits and its tail hook
        self.fusing = None  # the buffer whose argmax the running tail hook may take off the shards
        self.kept = None  # whether the running tail hook's argmax left its buffer to the shards, once taken
        self.fused = False  # a captured graph left the buffer unwritten
        self.step = None  # (bs, armed) of the static step about to run
        self.weight = None  # the target's LM head weight, once shards are allocated
        self.hidden = (
            None  # [the buffer's rows, hidden]: every fused graph's normed rows its first (_target_tail)
        )
        self.head = None  # the forward's _Head: a capture's until its logits' shards are computed
        self.whole = {}  # rows -> the one launch that serves them (``_target_tail``), asked at an eager run
        self.owed = set()  # the rows of the graphs that computed no shards: from their hidden rows where read


_STATE = _State()


def is_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


_capturing = is_capturing


def _head_is_plain(processor, hidden_states, lm_head) -> bool:
    """Whether SGLang's ``_compute_lm_head`` is ``matmul(hidden_states, weight.T)`` in bf16."""
    module = sys.modules[type(processor).__module__]
    weight = getattr(lm_head, "weight", None)
    return (
        isinstance(weight, torch.Tensor)
        and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
        and not module.should_apply_lm_head_quant_method(lm_head, getattr(lm_head, "quant_method", None))
        and weight.dtype == torch.bfloat16
        and hidden_states.dtype == weight.dtype
        and not processor.use_fp32_lm_head
        and not processor.use_fp32_lm_head_output
        and processor.rl_on_policy_target is None
        # gfx1250's bf16 head is aiter's GEMM (``_aiter_lm_head_ok``), not the matmul
        and not getattr(module, "_use_aiter_lm_head", False)
    )


def _why_not(processor, hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer):
    """Why this target-verify call's logits are gathered as SGLang gathers them, or None."""
    from sglang.srt.runtime_context import get_parallel

    epilogue = _STATE.epilogue
    if epilogue is None:
        return "no DSpark verify epilogue"
    if not serves_flash():
        return "the target is not DeepSeek-V4.1-Flash"
    if epilogue.simulate_fold or not epilogue._fused_accept_tail or epilogue._accept_tail_bs != (1, 0):
        return "the static graph's accept is not the fused greedy tail at every batch size"
    if _observed():
        return "an observer of the verify logits is on"
    if processor.defer_verify_gather or getattr(processor, "sharded_verify", False):
        # a speculative worker finishes the gather itself (DFlash's), or the processor keeps the shards itself
        return "the verify logits are gathered or kept on the shards by another"
    parallel = get_parallel()
    if (
        not processor.do_tensor_parallel_all_gather
        or processor.use_attn_tp_group
        or processor.do_tensor_parallel_all_gather_dp_attn
        or processor.use_tp_lm_head_all_to_all
        or parallel.attn_dp_enabled
    ):
        return "the logits are not gathered over the TP group alone"
    # a megakernel's own target-verify head
    if getattr(processor, "verify_lm_head", None) is not None:
        return "a megakernel computes the verify head"
    if (
        processor.logit_scale not in (None, 1.0)
        or processor.final_logit_softcapping
        or embedding_bias is not None
    ):
        return "a logit scale, soft cap or bias"
    if not _head_is_plain(processor, hidden_states, lm_head):
        return "the head is not one bf16 weight"
    buf = logits_metadata.next_token_logits_buffer if use_logits_buffer else None
    rows = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    if buf is None or buf.dtype != torch.float32 or tuple(buf.shape) != (rows, processor.vocab_size):
        return "no float32 logits buffer of the rows"
    group = parallel.tp_group
    part = lm_head.weight.shape[0]
    start = getattr(getattr(lm_head, "shard_indices", None), "org_vocab_start_index", None)
    if getattr(lm_head, "tp_size", None) != group.world_size or start != group.rank_in_group * part:
        return "the head's shards are not the ranks' in order"
    if part * group.world_size < processor.vocab_size:
        return "the shards do not cover the vocabulary"
    return None


def _allocate(processor, lm_head, buf) -> None:
    """The shard buffer, outside a capture: the rows of SGLang's shared logits buffer."""
    from sglang.srt.runtime_context import get_parallel

    base = buf._base if buf._base is not None else buf
    group = get_parallel().tp_group
    part = lm_head.weight.shape[0]
    _STATE.processor, _STATE.base = processor, base
    _STATE.weight = lm_head.weight
    _STATE.shards = torch.empty((base.shape[0], part), dtype=lm_head.weight.dtype, device=buf.device)
    _STATE.hidden = torch.empty(
        (base.shape[0], lm_head.weight.shape[1]), dtype=lm_head.weight.dtype, device=buf.device
    )
    _STATE.pad = part * group.world_size - processor.vocab_size
    ranks = _one_launch_ranks(group)
    # the op pads the last rank's columns only: a vocabulary that leaves another rank's too is gathered
    _STATE.ranks = ranks if _STATE.pad <= part else None


def _one_launch_ranks(group):
    """The TP group's size where its ranks are torch.distributed's default group's in its order, on one host (the
    ranks dspark_shard_argmax's peer buffer maps: no pipeline or data parallel ranks beside them, no other node's),
    else None: every rank's alike. Collective over the default group: every rank's first eager verify makes it."""
    import socket

    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() != group.world_size:
        return None
    seen = [None] * group.world_size
    dist.all_gather_object(seen, (socket.gethostname(), dist.get_rank() == group.rank_in_group))
    if len({host for host, _ in seen}) == 1 and all(in_order for _, in_order in seen):
        return group.world_size
    return None


def _gather_shards(logits) -> None:
    """``logits`` (the buffer's first rows) as SGLang's gather and cast leave them, from the shards."""
    processor = _STATE.processor
    rows = logits.shape[0]
    gathered = processor._logits_gatherer(_STATE.shards[:rows])
    if gathered.shape[1] > logits.shape[1]:
        gathered = gathered[:, : logits.shape[1]]
    if gathered.is_contiguous() and gathered.dtype in (torch.float16, torch.bfloat16):
        sys.modules[type(processor).__module__].cast_to_float32_logits(gathered, logits)
    else:
        logits.copy_(gathered)


def _compute_shards(rows: int) -> None:
    """The shards of the graph's rows a held head left out (nothing to do without one): its rows as SGLang computes
    them, then the head's matmul."""
    state = _STATE
    head, state.head = state.head, None
    if head is not None:
        head.issue()
        torch.matmul(state.hidden[:rows], state.weight.T, out=state.shards[:rows])


def _warm(rows: int) -> None:
    """The op's first call at ``rows``, before the graph of those rows is captured: an op first called inside a
    capture falls back there. The call is the group's, as every rank makes the eager runs at the same rows in the
    same order: its first makes the op's peer buffer, a collective outside a capture. Where the op does not serve
    the rows, the graph's tail does not launch it."""
    state = _STATE
    if rows in state.warmed:
        return
    state.warmed.add(rows)
    out = shard_argmax(state.shards[:rows], pad=state.pad, ranks=state.ranks)
    if isinstance(out, FallbackReason):
        state.unserved[rows] = out


def _register(epilogue) -> None:
    """The process's verify epilogue: its graphs are the ones whose logits may stay on the shards."""
    if epilogue is not None:
        _STATE.__init__()
        _STATE.epilogue = epilogue


@sglang_route(f"{_VERIFY}.DsparkVerifyEpilogue.__init__", versions=_VERSIONS, around=True)
def _epilogue_init(
    orig,
    self,
    *,
    max_bs,
    verify_num_draft_tokens,
    device,
    tp_sync,
    commit_ctx=None,
    simulated_correct_len=None,
    simulate_fold=False,
    fused_accept_tail=False,
    accept_tail_min_bs=1,
    accept_tail_max_bs=0,
    deferred_draft_kv=None,
    post_fold=False,
):
    """The worker's verify epilogue, built before the target's graphs are captured."""
    result = orig(
        self,
        max_bs=max_bs,
        verify_num_draft_tokens=verify_num_draft_tokens,
        device=device,
        tp_sync=tp_sync,
        commit_ctx=commit_ctx,
        simulated_correct_len=simulated_correct_len,
        simulate_fold=simulate_fold,
        fused_accept_tail=fused_accept_tail,
        accept_tail_min_bs=accept_tail_min_bs,
        accept_tail_max_bs=accept_tail_max_bs,
        deferred_draft_kv=deferred_draft_kv,
        post_fold=post_fold,
    )
    _register(self)
    return result


@sglang_route(f"{_LOGITS}._get_logits", versions=_VERSIONS, around=True)
def _get_logits(
    orig, self, hidden_states, lm_head, logits_metadata, embedding_bias=None, use_logits_buffer=True
):
    """A target-verify graph's logits: the rank's shard into the shard buffer, the logits buffer returned
    unwritten for the graph's tail hook to settle."""

    state = _STATE

    def sglang():
        if _capturing() and state.head is not None:
            # the row it reads is not written yet
            head, state.head = state.head, None
            head.issue()
        return orig(self, hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer)

    if state.epilogue is None or state.off is not None or not logits_metadata.forward_mode.is_target_verify():
        return sglang()
    why = _why_not(self, hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer)
    buf = logits_metadata.next_token_logits_buffer
    rows = hidden_states.shape[0]
    if not _capturing():
        # the eager runs before the captures: the shard buffer is allocated, and the ops warmed at the graph's rows
        if why is None and state.shards is None:
            _allocate(self, lm_head, buf)
        if why is None and self is state.processor and rows <= state.shards.shape[0]:
            _warm(rows)
        return sglang()
    if why is None and (
        state.shards is None
        or self is not state.processor
        or rows > state.shards.shape[0]
        or buf.data_ptr() != state.base.data_ptr()
    ):
        why = "no shard buffer of the rows"
    if why is not None:
        if state.fused:
            # a graph before this one left the buffer to the shards: the two cannot be told apart later
            raise RuntimeError(f"aklr: a DSpark verify graph cannot keep its logits on the shards: {why}")
        state.off = why
        _LOGGER.info("aklr: DSpark verify logits are gathered at every step: %s", why)
        return sglang()
    # A new capture for these rows replaces the previous graph. Only a fused tail owes its shards.
    state.owed.discard(rows)
    if state.pending is not None:
        # the capture before this one never reached the tail hook: nothing settled its buffer
        raise RuntimeError("aklr: a DSpark verify graph ended without its epilogue's capture hook")
    head = state.head
    if head is None or not _is(hidden_states, head.call["hidden"]):
        if head is not None:
            state.head = None
            head.issue()
        torch.matmul(hidden_states, lm_head.weight.T, out=state.shards[:rows])
    state.pending = buf
    return buf


def _is(a, b) -> bool:
    return a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.dtype == b.dtype


@sglang_route(f"{_VERIFY}.DsparkVerifyEpilogue.capture_hook", versions=_VERSIONS, around=True)
def _capture_hook(orig, self, runner, out, forward_batch, num_tokens):
    """The graph's tail: its accept takes the argmax off the shards when nothing else in it reads the
    logits; else the logits are gathered here, in the graph, before SGLang's hook reads them."""
    state = _STATE
    pending, state.pending = state.pending, None
    if pending is None:
        try:
            return orig(self, runner, out, forward_batch, num_tokens)
        finally:
            # an eager run's, which its accept has seen
            state.head = None
    buf = pending
    logits = getattr(out, "next_token_logits", None)
    fuse = (
        self is state.epilogue
        and logits is not None
        and logits.data_ptr() == buf.data_ptr()
        and logits.shape == buf.shape
        and getattr(out, "hidden_states", None) is not None
        and not runner.ragged_verify_mode
        and not runner.model_runner.is_draft_worker
        and forward_batch.forward_mode.is_target_verify()
        and not self.simulate_fold
        and self._serves_accept_tail(forward_batch.batch_size)
    )
    if not fuse:
        _compute_shards(buf.shape[0])
        _gather_shards(buf)
        if not state.fused and state.off is None:
            state.off = "the verify graphs' tail is not the static fused accept"
        return orig(self, runner, out, forward_batch, num_tokens)
    state.fusing, state.kept = buf, None
    try:
        result = orig(self, runner, out, forward_batch, num_tokens)
    finally:
        kept, state.fusing, state.kept = state.kept, None, None
    if kept is None:
        raise RuntimeError("aklr: a DSpark static verify graph's tail did not take its row argmax")
    if not kept:
        # the op does not serve the graph's rows: its tail gathered the shards into the buffer
        return result
    if not state.fused:
        _LOGGER.info("aklr: DSpark verify logits stay on the TP ranks' shards until a step reads them")
    state.fused = True
    state.sizes.add(buf.shape[0])
    return result


@sglang_route(f"{_VERIFY}.sampling_argmax", versions=_VERSIONS, around=True)
def _sampling_argmax(orig, logits):
    """The tail's argmax of the buffer its graph left to the shards: the best of the ranks' bests."""
    return _tail_argmax(orig, logits) if _left_to_shards(logits) else orig(logits)


def _left_to_shards(logits) -> bool:
    """Whether ``logits`` is the buffer the capturing graph left to the shards."""
    buf = _STATE.fusing
    return (
        buf is not None and logits.data_ptr() == buf.data_ptr() and logits.shape == buf.shape and _capturing()
    )


def _tail_argmax(orig, logits):
    """The best of the ranks' bests, the buffer left unwritten; where the op does not serve the rows, the shards
    gathered into the buffer and SGLang's argmax of it."""
    state = _STATE
    state.fusing = None
    rows = logits.shape[0]
    _compute_shards(rows)
    out = state.unserved.get(rows)
    if out is None:
        out = shard_argmax(state.shards[:rows], pad=state.pad, ranks=state.ranks)
    state.kept = not isinstance(out, FallbackReason)
    if state.kept:
        return out
    _LOGGER.info(
        "aklr: a DSpark verify graph of %d rows gathers its logits for SGLang's argmax: %s", rows, out.value
    )
    _gather_shards(logits)
    return orig(logits)


@sglang_route(f"{_VERIFY}.DsparkVerifyEpilogue.begin_static_step", versions=_VERSIONS, around=True)
def _begin_static_step(orig, self, bs: int, armed: bool):
    _STATE.step = (int(bs), bool(armed))
    return orig(self, bs, armed)


@sglang_route(f"{_VERIFY}.TargetVerifyExecutor._forward_prepared_verify", versions=_VERSIONS, around=True)
def _forward_prepared_verify(orig, self, *, batch, verify_input, seq_lens_cpu_backup, seq_lens_sum_backup):
    """A verify step's forward: after a graph that left its logits to the shards, they are gathered unless
    the step is the graph's own greedy accept."""
    step, _STATE.step = _STATE.step, None
    result = orig(
        self,
        batch=batch,
        verify_input=verify_input,
        seq_lens_cpu_backup=seq_lens_cpu_backup,
        seq_lens_sum_backup=seq_lens_sum_backup,
    )
    settle(self, batch, result, step)
    return result


def settle(executor, batch, result, step) -> bool:
    """Gather the step's logits unless nothing reads them; returns whether it did."""
    if not _STATE.fused or not result.can_run_cuda_graph:
        return False
    logits = result.logits_output.next_token_logits
    if logits is None or logits.dim() != 2 or logits.data_ptr() != _STATE.base.data_ptr():
        return False
    # the worker's folded accept: the graph's own, off its buffers (dspark_worker_v2._forward_decode)
    folded = step is not None and step[1] and executor.verify_epilogue is _STATE.epilogue
    # after a folded accept too, the logprobs and the watermark's forced chain (_force_watermark) read them
    watermark = getattr(getattr(batch, "sampling_info", None), "has_watermark_candidates", False)
    if folded and not batch.return_logprob and not watermark:
        return False
    # every row of the graph that ran (the smallest that holds the step's), as its gather would have written
    rows = min((size for size in _STATE.sizes if size >= logits.shape[0]), default=logits.shape[0])
    if rows in _STATE.owed:
        torch.matmul(_STATE.hidden[:rows], _STATE.weight.T, out=_STATE.shards[:rows])
    _gather_shards(_STATE.base[:rows])
    return True


def shard_argmax(shard, *, pad: int, ranks: int | None):
    """The row argmax of the gathered logits but their last ``pad`` columns (the last rank's), rank k's ``shard``
    their columns k * n_cols on, in one launch a rank (``dspark_shard_argmax``) with ``ranks``, the TP group's size
    where it is torch.distributed's default group; a FallbackReason without ``ranks`` or where the op does not serve
    the rows. Every rank takes the same path: the op's verdict is the same on every rank of the group (one schema,
    one Point)."""
    if ranks is None:
        return FallbackReason.OUT_OF_CONTRACT
    return dspark_shard_argmax(shard, pad, ranks)


# --- verify tail ----------------------------------------------------------------------------------------------

# The tail of SGLang's DSpark static verify graph as one op (``dspark_verify_tail``).
#
# After the target's argmax the static greedy epilogue (``DsparkVerifyEpilogue.run_static``) runs five small kernels:
# the fused accept tail, the block accept lengths' copy, the engram history commit and the future relay's two
# scatters. On MI355X every kernel node of a graph costs about 4.3 us whatever it does, and these read and write a few
# bytes a request; the op does all five in one launch, each output into SGLang's buffer, then SGLang's draft-KV commit
# runs as ``run_static`` runs it.
#
# Taken for DeepSeek-V4.1-Flash (``serves_flash``) where the step is SGLang's static greedy accept with its fused
# accept tail and no simulated bonus (``SGLANG_DSPARK_SIMULATE_FOLD``), the draft-KV commit folded into the graph, the
# block accept lengths kept (``SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH``), an engram history and the future relay
# built (``SGLANG_OPT_DSV41_DSPARK_POST_FOLD``; SGLang's first warm-up builds it), and where the op serves the step's
# batch size. Anything else runs SGLang's ``run_static``.


def _takes_tail(epilogue, io, accept, gate) -> bool:
    """Whether the step is SGLang's static greedy accept with its fused accept tail, no simulated bonus and the
    step's gate, with every piece the op writes: the folded draft-KV commit's gated lengths, the block accept
    lengths, the engram history and the future relay."""
    cls = sys.modules[_VERIFY].DsparkVerifyEpilogue
    bs = io.candidates.shape[0]
    return (
        serves_flash()
        and getattr(accept, "__func__", None) is cls._accept_static_greedy
        and accept.__self__ is epilogue
        and not epilogue.simulate_fold
        and epilogue._serves_accept_tail(bs)
        and gate is epilogue.inject_gate_buf
        and epilogue.folds_commit
        and epilogue.read_block_accept_lens(bs) is not None
        and epilogue.engram_history() is not None
        and epilogue._post_fold
        and epilogue.future_relay is not None
    )


def _tail_call(epilogue, io) -> dict:
    """The op's call on the step, SGLang's buffers its outputs; the candidates stand in for the target's argmax,
    of their shape and dtype, until it is taken."""
    bs = io.candidates.shape[0]
    relay = epilogue.future_relay
    return {
        "candidates": io.candidates,
        "target_predict": io.candidates,
        "seq_lens": io.seq_lens[:bs],
        "verify_lens": epilogue.verify_lens_buf[:bs],
        "gate": epilogue.inject_gate_buf,
        "req_pool_indices": io.req_pool_indices[:bs],
        "history": epilogue.engram_history(),
        "relay_seq_lens": relay.new_seq_lens,
        "relay_tokens": relay.output_tokens,
        "simulated_correct_len": epilogue.simulated_correct_len,
        "correct_len": epilogue.correct_len_buf[:bs],
        "bonus": epilogue.bonus_buf[:bs],
        "cap_trim_lens": epilogue.cap_trim_lens_buf[:bs],
        "commit_lens": epilogue.commit_lens_buf[:bs],
        "new_seq_lens": epilogue.new_seq_lens_buf[:bs],
        "out_tokens": epilogue.out_tokens_buf[:bs],
        "gated_commit_lens": epilogue.gated_commit_lens_buf[:bs],
        "block_accept_lens": epilogue.read_block_accept_lens(bs),
    }


_TAIL_OUTPUTS = (
    "correct_len", "bonus", "cap_trim_lens", "commit_lens", "new_seq_lens", "out_tokens", "gated_commit_lens",
    "block_accept_lens",
)  # fmt: skip


def _commit_draft_kv(epilogue, io, kv_projected) -> None:
    """``run_static``'s draft-KV commit of the gated commit lengths, as SGLang's."""
    bs = io.candidates.shape[0]
    gated_commit_lens = epilogue.gated_commit_lens_buf[:bs]
    cache_loc = io.out_cache_loc
    state_slot = None
    if epilogue.commit_ctx.kv_injector.swa_ring_size is not None:
        state_slot = io.req_pool_indices.view(-1, 1).expand(bs, epilogue.stride).reshape(-1).contiguous()
    deferred_draft_kv = epilogue.deferred_draft_kv
    if deferred_draft_kv is not None and (kv_projected or deferred_draft_kv.join_projection()):
        deferred_draft_kv.stage(
            cache_loc=cache_loc,
            positions=io.positions,
            commit_lens=gated_commit_lens,
            state_slot=state_slot,
        )
        return
    epilogue.commit_ctx.kv_injector.inject_target_hidden(
        target_hidden=io.hidden,
        cache_loc=cache_loc,
        cache_loc_2d=cache_loc.view(bs, epilogue.stride),
        positions=io.positions,
        commit_lens=gated_commit_lens,
        state_slot=state_slot,
    )


def _end_call(epilogue, io, kv_projected) -> dict | None:
    """What deepseek_v41_flash_target_end takes beside the tail's call for ``_commit_draft_kv``'s commit; None where
    that commit is another than deepseek_v41_draft_commit's launch."""
    if kv_projected or epilogue.deferred_draft_kv is not None:
        return None
    call = draft_commit_call(
        epilogue.commit_ctx.kv_injector,
        hidden=io.hidden,
        cache_loc=io.out_cache_loc,
        positions=io.positions,
        rows_per_request=epilogue.stride,
    )
    if call is None:
        return None
    # the tail's own names for two others
    renamed = {"captured": call.pop("hidden"), "kv_eps": call.pop("eps")}
    return {**call, **renamed}


@sglang_route(f"{_VERIFY}.DsparkVerifyEpilogue.run_static", versions=_VERSIONS, around=True)
def _run_static(orig, self, io, *, accept, gate, kv_projected=False):
    """The accept, its block lengths, the history commit and the relay scatter of ``run_static`` as the op, then
    its draft-KV commit; returns that the engram history was committed, as ``run_static`` does."""
    call = _tail_call(self, io) if _takes_tail(self, io, accept, gate) else None
    launched = None if call is None else _target_tail(io, call, _end_call(self, io, kv_projected))
    if launched is not None:
        self._log_accept_tail(io.candidates.shape[0])
        if launched != "end":
            _commit_draft_kv(self, io, kv_projected)
        return True
    # asked before the target's argmax is taken: SGLang's run_static would take it again, and the verify logits
    # step hands a graph's argmax out once
    if call is None or dspark_verify_tail.fallback_reason(**call) is not None:
        return orig(self, io, accept=accept, gate=gate, kv_projected=kv_projected)
    bs = io.candidates.shape[0]
    call["target_predict"] = sys.modules[_VERIFY].sampling_argmax(io.logits).view(bs, -1)
    _log_once(f"tail {bs}", f"aklr: DSpark verify graph bs={bs}: accept, history and relay in one launch")
    self._log_accept_tail(bs)
    if isinstance(dspark_verify_tail(**call), FallbackReason):
        raise RuntimeError(
            "aklr: dspark_verify_tail fell back after it was asked: the step's argmax is spent"
        )
    _commit_draft_kv(self, io, kv_projected)
    return True


# --- the target's end -----------------------------------------------------------------------------------------

# A verify graph's last launches as one (``deepseek_v41_flash_target_tail``): the monokernel's post_combine, the final
# norm, the head's matmul, the argmax over the ranks and the verify tail. No launch of it writes a logit: the op bounds
# them with a 6-bit copy of the head and computes the few exactly that can be a row's best. Where the commit of the
# draft's KV after it would be deepseek_v41_draft_commit's launch, one launch makes both
# (``deepseek_v41_flash_target_end``).
#
# The monokernel's forward hands over its last layer's owed post (``hold_head``) in place of launching it. A capture
# whose rows the op served at an eager run gets the residual and the normed rows' tensors back unwritten: SGLang's
# logits processor is handed those rows, the verify logits step keeps the buffer to the shards without a matmul, and
# ``run_static`` launches the op with the accept's buffers. Wherever the graph turns out another before that, the held
# launches run first, as SGLang's and the monokernel's code makes them. A step that reads the logits after such a graph
# (``settle``) computes the shards from the graph's normed rows, with the matmul the graph left out.
#
# The op's first call is a collective and makes its copy of the head: at the eager runs before the capture, on their
# own inputs, into outputs nothing reads, with a gate that commits no row to the draft's caches.


class _Head:
    """The target's launches from its last layer's owed post to its normed rows: ``call``, the op's arguments that the
    forward knows; ``issue``, what launches them one by one into ``call``'s outputs."""

    def __init__(self, call: dict, issue):
        self.call = call
        self._issue = issue

    def issue(self) -> None:
        self._issue(self.call)


def norm_is_plain(norm) -> bool:
    """Whether SGLang's ``norm`` is aiter's ``rmsnorm2d_fwd`` of its bf16 weight, the row the op computes."""
    module = sys.modules[type(norm).__module__]
    cls = getattr(module, "RMSNorm", None)
    return (
        type(norm) is cls
        and getattr(norm._forward_method, "__func__", None) is getattr(cls, "forward_aiter", None)
        and norm.has_weight
        and norm.weight.dtype == torch.bfloat16
        and norm.variance_size_override is None
        and norm.override_orig_dtype is None
        and not norm.cast_x_before_out_mul
        and not norm.fp32_residual
        and not norm.x_pad_to_multiple
        and norm._quant_linear is None
        and not module.is_batch_invariant_mode_enabled()
    )


_norm_is_plain = norm_is_plain


def hold_head(call: dict, norm, issue):
    """The target's streams and normed rows from its last layer's owed post, ``call``'s (x, residual, post, comb,
    pre), left to the graph's tail: ``(residual_out, hidden)``, both unwritten, or None where the caller has to
    compute them. ``issue(call)`` computes them into ``call["residual_out"]`` and ``call["hidden"]``."""
    state = _STATE
    if state.head is not None and _capturing():
        raise RuntimeError("aklr: a DSpark verify graph ended before its normed rows were computed")
    state.head = None
    if state.epilogue is None or state.off is not None or not _norm_is_plain(norm):
        return None
    rows = call["residual"].shape[0]
    call = {**call, "norm_weight": norm.weight, "norm_eps": float(norm.variance_epsilon)}
    if not _capturing():
        # an eager run: its accept asks for the op at these rows
        state.head = _Head(call, None)
        return None
    if not state.whole.get(rows):
        return None
    call["residual_out"] = torch.empty_like(call["residual"])
    call["hidden"] = state.hidden[:rows]
    state.head = _Head(call, issue)
    return call["residual_out"], call["hidden"]


def _target_tail(io, tail: dict, commit: dict | None) -> str | None:
    """Which op ran the step's end, ``tail`` the verify tail's call and ``commit`` what the draft's KV adds to it:
    "end" for deepseek_v41_flash_target_end, "tail" for deepseek_v41_flash_target_tail, None for neither. Launched in
    a capture whose head is held; at an eager run the first of them that serves is called once at its rows on
    throwaway outputs, SGLang's code computing the step."""
    from aklr.plugins.sglang.monokernels.deepseek_v41_flash import api as flash

    state = _STATE
    head = state.head
    if head is None:
        return None
    rows = io.logits.shape[0]
    call = {**head.call, **tail, "lm_head_weight": state.weight, "tp_size": state.ranks, "pad": state.pad}
    calls = {"tail": (flash.deepseek_v41_flash_target_tail, call)}
    if commit is not None:
        calls = {"end": (flash.deepseek_v41_flash_target_end, {**call, **commit}), **calls}
    if _capturing():
        name = state.whole.get(rows)
        if not _left_to_shards(io.logits) or name not in calls:
            return None
        op, call = calls[name]
        call["target_predict"] = torch.empty_like(io.candidates)
        if op.fallback_reason(**call) is not None:
            return None
        if isinstance(op(**call), FallbackReason):
            raise RuntimeError(f"aklr: deepseek_v41_flash_target_{name} fell back after it was asked")
        state.head = state.fusing = None
        state.kept = True
        state.owed.add(rows)
        _log_once(
            f"end {rows}",
            f"aklr: DSpark verify graph of {rows} rows: from its last layer to its accept"
            f"{' and the draft KV' if name == 'end' else ''} in one launch",
        )
        return name
    if state.ranks is None or state.shards is None or rows in state.whole or rows > state.shards.shape[0]:
        return None
    made = {k: torch.empty_like(v) for k, v in tail.items() if k in _TAIL_OUTPUTS}
    written = {k: tail[k].clone() for k in ("history", "relay_seq_lens", "relay_tokens")}
    made |= {"target_predict": torch.empty_like(io.candidates), "gate": torch.zeros_like(tail["gate"])}
    made |= {"residual_out": torch.empty_like(call["residual"]), "hidden": torch.empty_like(call["x"])}
    state.whole[rows] = None
    for name, (op, call) in calls.items():
        call = {**call, **made, **written}
        if op.fallback_reason(**call) is None and not isinstance(op(**call), FallbackReason):
            state.whole[rows] = name
            break
    return None


# --- step boundary --------------------------------------------------------------------------------------------

# The seams between SGLang 1.0.0's decode graph replays in DeepSeek-V4.1-Flash's DSpark step on ROCm, made shorter:
# the events nothing waits on not recorded, the small copies and fills folded into single launches of this package's
# ops.
#
# At one request a DSpark decode step is two graph replays (the draft, the target verify) and the eager work between
# them. On MI355X every packet the forward stream runs between them costs the step a few microseconds whatever it
# does (an event record about 4.8 us, a small copy about 4.3 us):
#
# - ``_publish_read_done`` records an event for the scheduler's write-after-read barrier after every replay. The
#   barrier is off unless the device is CUDA, the memory pool is unified or ``SGLANG_ENABLE_WAR_BARRIER`` is set
#   (``is_war_barrier_enabled``), and with it off the scheduler never reads the event: the step records none.
# - ``Scheduler.run_batch`` makes the forward stream wait for the scheduler's stream: a packet of about 5 us, though the
#   scheduler's small copies are done some 17 us after they are issued. The host, a step ahead by then, waits for them
#   first, then asks for the same wait: the order rests on HIP's guarantee of it, whatever the event's state. On an
#   event that is complete it costs the stream nothing measurable, as if HIP issued no packet for it.
# - ``FutureMap.publish`` records ``publish_ready`` right before ``copy_to_cpu`` records ``copy_done`` on the same
#   stream, with only those copies between. The record waits for whoever asks: ``copy_done`` stands in for it where
#   it comes first, else it is recorded then (later in the stream: a wait covers more, never less).
# - ``copy_to_cpu`` copies the step's token ids and accept lengths to pinned host memory one tensor at a time, and
#   every host tensor freed later records an event per stream that copied into it (torch's caching host allocator).
#   ``dspark_step_results`` writes them into a slot of a ring of pinned buffers this module owns, by their device
#   address, in one launch. A slot is written again only once nothing outside the ring refers to its tensors.
# - ``load_batch`` copies the batch into a DSpark draft or target verify graph's buffers, then the graph's metadata
#   copies the step's ``out_cache_loc`` twice more (``F.pad`` clones it even when nothing pads, then ``copy_``
#   converts it into the captured metadata): the input copies are held until the metadata's, and
#   ``dspark_replay_inputs`` does all of them in one launch.
# - ``begin_simulated_step`` (``SGLANG_SIMULATE_ACC_LEN``) fills two scalars: ``dspark_simulated_step``, one launch.
# - The next step's lengths and bonus tokens are two gathers off the future relay (``resolve_seq_lens_cpu``, then
#   ``_resolve_spec_extras``): the first is held until the second, and ``dspark_relay_gather`` does both.
#
# At one request all of these but the event are one launch a step, ``dspark_step_inputs``: the results are held at the
# end of a step, the gathers, the verify window (``assign_extend_cache_locs_uniform_func``) and the draft's fill at the
# start of the next, and the draft's metadata prep launches them together. The launch also writes the target verify's
# inputs, all but the ids, which the draft graph writes into the target graph's buffer itself, and the simulated
# acceptance, drawn ahead: nothing is left to run between the two replays. The results' ``copy_done`` is then not an
# event but a word the launch writes after them (a ticket), which the host polls. Whatever is held runs, in SGLang's
# order, before anything else may read it: at the next step that is not such a decode, at a replay that does not
# happen, when the host asks for the results.
#
# Each seam serves only DeepSeek-V4.1-Flash's DSpark step: a process that built DeepSeek-V4.1-Flash
# (models/deepseek_v41's ``serves_flash``) and a step whose speculative algorithm is DSpark (the batch's, the future
# map's, or the server's where the call has neither). Where an op falls back, or the step is another, the seam runs
# SGLang's code; a held copy or gather runs as SGLang issued it, on its stream, before anything that may read it.

_RUNNER = "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner"
_RESULT = "sglang.srt.managers.utils.GenerationBatchResult"
_FUTURE_MAP = "sglang.srt.managers.overlap_utils.FutureMap"
_OVERLAP = "sglang.srt.managers.overlap_utils"
_HIP_BACKEND = "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix"
_REGISTRY = "sglang.srt.model_executor.cuda_graph_buffer_registry"
_CACHE_LOCS = "sglang.kernels.ops.speculative.cache_locs"
_SAMPLER = "sglang.srt.speculative.dspark_components.dspark_draft_sampler"
_WORKER = "sglang.srt.speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2"


def _rocm() -> bool:
    return bool(torch.version.hip)


def _on_device(tensor) -> bool:
    return isinstance(tensor, torch.Tensor) and tensor.is_cuda


def _stream():
    return torch.cuda.current_stream()


def _dspark(spec_algorithm) -> bool:
    """Whether a step of ``spec_algorithm`` is DeepSeek-V4.1-Flash's DSpark step: the process built
    DeepSeek-V4.1-Flash (``models/deepseek_v41``'s model init) and the algorithm is DSpark."""
    return serves_flash() and spec_algorithm is not None and spec_algorithm.is_dspark()


def _dspark_server() -> bool:
    """Whether the server's speculative algorithm is DSpark, as SGLang reads it (``get_spec()``)."""
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    return SpeculativeAlgorithm.from_string(get_spec().speculative_algorithm).is_dspark()


# --- step boundary: work held back to run in one launch with the next -----------------------------------------


class _Held:
    """Work SGLang issued on ``stream``, run later: in one launch with the next where an op takes both, else by
    ``run`` (as SGLang issued it, on its stream) before anything that may read it (``_flush``)."""

    def __init__(self, issue):
        self.stream = _stream()
        self._issue = issue

    def run(self) -> None:
        if self.stream == _stream():
            self._issue()
        else:
            with torch.cuda.stream(self.stream):
                self._issue()


class _Fill(_Held):
    """``load_batch``'s copies of the batch into a graph's buffers, ``{slot: (buffer head, batch tensor)}``;
    ``zero_padded``: the registry zeroes the cache slots' padding (``PaddingPolicy.ZERO``)."""

    def __init__(self, copies: dict, zero_padded: bool, issue):
        super().__init__(issue)
        self.copies = copies
        self.zero_padded = zero_padded


class _Gather(_Held):
    """``resolve_seq_lens_cpu``'s gather of the step's lengths off the future relay, ``out = lens[indices]``, and once
    ``_resolve_spec_extras`` asked for them the bonus tokens', ``bonus = tokens[indices]``."""

    def __init__(self, out, lens, indices):
        super().__init__(self._gather)
        self.out, self.lens, self.indices = out, lens, indices
        self.bonus = self.tokens = None

    def _gather(self) -> None:
        if self.bonus is not None:
            gathered = dspark_relay_gather(
                future_indices=self.indices,
                new_seq_lens=self.lens,
                output_tokens=self.tokens,
                seq_lens=self.out,
                bonus_tokens=self.bonus,
            )
            if not isinstance(gathered, FallbackReason):
                return
            torch.index_select(self.tokens, 0, self.indices, out=self.bonus)
        torch.index_select(self.lens, 0, self.indices, out=self.out)


class _Window(_Held):
    """The verify window of one request (``assign_extend_cache_locs_uniform_func``) off a held gather: its cache slots
    ``out``, its ``positions`` and the anchor in the first column of ``draft_ids``."""

    def __init__(self, out, positions, draft_ids, req_pool_indices, req_to_token, issue):
        super().__init__(lambda: out.copy_(issue()))
        self.out, self.positions, self.draft_ids = out, positions, draft_ids
        self.req_pool_indices, self.req_to_token = req_pool_indices, req_to_token


class _Results(_Held):
    """A step's results for the host, ``copy_done`` telling when they are there."""

    def __init__(self, tensors: dict, slot: _Slot, copy_done: _Ticket):
        super().__init__(self._copy)
        self.tensors, self.slot, self.copy_done = tensors, slot, copy_done

    def _copy(self) -> None:
        if isinstance(dspark_step_results(**self.tensors, **self.slot.outputs), FallbackReason):
            for name, tensor in self.tensors.items():
                self.slot.views[name].copy_(tensor, non_blocking=True)
        self.copy_done.record()
        self.issued()

    def issued(self) -> None:
        # as SGLang's async_d2h: the sources live until the copy that reads them is done
        for tensor in self.tensors.values():
            tensor.record_stream(self.stream)


_held: list[_Held] = []  # in the order SGLang issued it


def _flush() -> None:
    while _held:
        _held.pop(0).run()


def _held_of(kind: type):
    return next((held for held in _held if type(held) is kind), None)


# --- step boundary: the replays' shared-read event -----------------------------------------------------------


def _records_no_read_done(runner) -> bool:
    """Whether ``runner``'s replays record no shared-read-done event: a DSpark runner of DeepSeek-V4.1-Flash on ROCm
    with the WAR barrier off. Decided at its first replay (the model is built and the barrier set by then)."""
    off = vars(runner).get("aklr_records_no_read_done")
    if off is None:
        from sglang.srt.managers.utils import is_war_barrier_enabled

        off = _rocm() and _dspark(runner.model_runner.spec_algorithm) and not is_war_barrier_enabled()
        runner.aklr_records_no_read_done = off
        if off:
            _log_once(
                "read_done",
                "aklr: the WAR barrier is off, DSpark graph replays record no shared-read-done event",
            )
            _settle_waits(runner.model_runner.forward_stream)
    return off


@sglang_route(f"{_RUNNER}._publish_read_done", versions=_VERSIONS, around=True)
def _publish_read_done(orig, self, in_graph):
    if _records_no_read_done(self):
        self.model_runner.shared_read_done_event = None
        return None
    return orig(self, in_graph)


# --- step boundary: the forward stream's wait for the scheduler's ---------------------------------------------

# how long the host waits before it leaves the wait to the device: the copies take about 17 us, 24 us at P99
_HOST_WAIT_S = 100e-6


def _recording(stream) -> bool:
    """Whether ``stream``, the current one or not, records a graph."""
    with torch.cuda.stream(stream):
        return torch.cuda.is_current_stream_capturing()


def _wait_stream(stream, other) -> None:
    """``stream.wait_stream(other)``, torch's own record and wait, the host first waiting up to ``_HOST_WAIT_S`` for
    the event to complete: the wait then costs ``stream`` nothing. An event still pending is waited for on the
    device, as torch does it; one recorded into a graph may not be queried, and is not."""
    event = other.record_event()
    if other != stream and not _recording(other):
        end = time.perf_counter() + _HOST_WAIT_S
        while not event.query() and time.perf_counter() < end:
            pass
    stream.wait_event(event)


def _settle_waits(stream) -> None:
    """``stream``, the forward stream of a runner whose replays record no shared-read-done event (the scheduler's
    stream then never waits for this one, so what it holds is short), waits for others by ``_wait_stream``."""
    if stream is not None and "wait_stream" not in vars(stream):
        stream.wait_stream = functools.partial(_wait_stream, stream)
        _log_once("wait", "aklr: the host waits for the scheduler's copies before the forward stream does")


# --- step boundary: publish_ready, recorded when waited on ----------------------------------------------------


class _DeferredEvent:
    """``publish_ready``, the device event SGLang records, waits on, queries and synchronizes: its record waits for
    whoever asks. ``copy_done`` recorded after it on the same stream stands in for it; otherwise the first wait,
    query or synchronize records an event of its own on that stream then."""

    def __init__(self):
        self.pending = None  # the stream a record is held for
        self.event = None  # the event that stands for the last record
        self.own = None

    def record(self, stream=None):
        self.pending = torch.cuda.current_stream() if stream is None else stream
        self.event = None

    def stand_in(self, event) -> None:
        if self.pending is not None and self.pending == torch.cuda.current_stream():
            self.pending, self.event = None, event

    def settled(self):
        if self.pending is not None:
            if self.own is None:
                self.own = torch.cuda.Event()
            self.own.record(self.pending)
            self.pending, self.event = None, self.own
        return self.event

    def wait(self, stream=None):
        event = self.settled()
        if event is not None:
            event.wait(stream)

    def query(self) -> bool:
        event = self.settled()
        return event is None or event.query()

    def synchronize(self):
        event = self.settled()
        if event is not None:
            event.synchronize()


_published: list = []


def _stand_in(copy_done) -> None:
    if _published:
        event = _published[0].publish_ready
        if isinstance(event, _DeferredEvent):
            event.stand_in(copy_done)


@sglang_route(f"{_FUTURE_MAP}.publish", versions=_VERSIONS, around=True)
def _publish(orig, self, future_indices, new_seq_lens, confidence=None):
    if _rocm() and not isinstance(self.publish_ready, _DeferredEvent):
        if self.publish_ready is None and _dspark(self.spec_algo) and not self.needs_confidence_relay:
            self.publish_ready = _DeferredEvent()
            _published[:] = [self]
            _log_once(
                "publish", "aklr: publish_ready is recorded when first waited on, or copy_done stands in"
            )
    return orig(self, future_indices, new_seq_lens, confidence)


# --- step boundary: the step's results for the scheduler ------------------------------------------------------


class _CudaArray:
    """A host buffer by its address, as a device array (``__cuda_array_interface__``); holds the buffer."""

    def __init__(self, host: torch.Tensor):
        self.host = host
        self.__cuda_array_interface__ = {
            "shape": (host.numel(),),
            "typestr": "|u1",
            "data": (host.data_ptr(), False),
            "version": 3,
        }


def host_buffer(nbytes: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``nbytes`` of pinned host memory, and the same memory as a tensor of ``device`` at its own address (ROCm maps
    pinned host memory into the device's address space there); ``None`` where torch does not place it so."""
    host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    try:
        alias = torch.as_tensor(_CudaArray(host))
    except (RuntimeError, TypeError, ValueError):
        return None
    if alias.data_ptr() != host.data_ptr() or alias.device != device:
        return None
    return host, alias


class _Slot(NamedTuple):
    """A slot of ``_HostRing`` given to a step's results: ``outputs`` by the device's address, named as the ops name
    them, ``views`` the host's, and the word the ticket goes to, as the device's tensor and as the host's address."""

    outputs: dict[str, torch.Tensor]
    views: dict[str, torch.Tensor]
    done: torch.Tensor
    word: ctypes.c_int64


class _HostRing:
    """Pinned host slots the step's results are written to by device address, reused round robin. A slot is reused
    only once its tensors are referred to by nothing but the ring (the result was processed and dropped); otherwise
    it gets a new buffer and the old one lives on with whoever holds it."""

    SLOTS = 64
    BYTES = 8192  # the results of 128 requests of 6 verified tokens, the last ALIGN bytes the ticket's
    ALIGN = 64

    def __init__(self, device: torch.device):
        self._device = device
        self._bufs: list[torch.Tensor | None] = [None] * self.SLOTS
        self._aliases: list[torch.Tensor | None] = [None] * self.SLOTS
        self._views: list[list[torch.Tensor]] = [[] for _ in range(self.SLOTS)]
        self._uses = [0] * self.SLOTS
        self._pos = 0

    def _idle(self, k: int) -> bool:
        for view in self._views[k]:
            # the list's, the loop's and getrefcount's argument
            if sys.getrefcount(view) > 3:
                return False
        return torch._C._storage_Use_Count(self._bufs[k].untyped_storage()._cdata) <= self._uses[k]

    def take(self, tensors: dict[str, torch.Tensor]) -> _Slot | None:
        """A slot for host copies of ``tensors``; ``None`` where they do not fit one."""
        offsets, end = [], 0
        for t in tensors.values():
            offsets.append(end)
            end += -(-t.numel() * t.element_size() // self.ALIGN) * self.ALIGN
        if end > self.BYTES - self.ALIGN:
            return None
        k = self._pos % self.SLOTS
        if self._bufs[k] is None or not self._idle(k):
            pinned = host_buffer(self.BYTES, self._device)
            if pinned is None:
                return None
            (self._bufs[k], self._aliases[k]), self._views[k] = pinned, []
            pinned[0][-self.ALIGN :].zero_()  # no ticket is 0
        buf, alias = self._bufs[k], self._aliases[k]

        def at(base, t, offset):
            return base[offset : offset + t.numel() * t.element_size()].view(t.dtype).view(t.shape)

        outputs = {f"{n}_out": at(alias, t, o) for (n, t), o in zip(tensors.items(), offsets)}
        self._pos += 1
        views = {n: at(buf, t, o) for (n, t), o in zip(tensors.items(), offsets)}
        self._views[k] = list(views.values())
        # the buffer, its views and the storage object asked
        self._uses[k] = torch._C._storage_Use_Count(buf.untyped_storage()._cdata)
        done = alias[-self.ALIGN :][:8].view(torch.int64)
        return _Slot(
            outputs, views, done, ctypes.c_int64.from_address(buf.data_ptr() + self.BYTES - self.ALIGN)
        )


class _Ticket:
    """``copy_done`` of held results, the device event SGLang synchronizes with before it reads them: complete once
    the word of their slot holds ``number`` (later tickets are greater), or, where they were copied without one
    (``_Results.run``), once the event recorded behind the copy is. Whoever asks runs first what is still held."""

    PATIENCE_S = 1.0  # then the stream is drained: a ticket that never comes is an error, not a hang

    def __init__(self, number: int, slot: _Slot, host: torch.Tensor):
        # keep ``host`` alive until ``copy_done`` is dropped so ``_HostRing._idle``'s storage refcount check holds
        self.number, self._word, self._host = number, slot.word, host
        self._stream = _stream()
        self._event = None

    def record(self) -> None:
        self._event = torch.cuda.Event()
        self._event.record(self._stream)

    def _settled(self):
        held = _held_of(_Results)
        if held is not None and held.copy_done is self:
            _flush()
        return self._event

    def query(self) -> bool:
        event = self._settled()
        return self._word.value >= self.number if event is None else event.query()

    def synchronize(self) -> None:
        event = self._settled()
        if event is not None:
            return event.synchronize()
        end = time.perf_counter() + self.PATIENCE_S
        while self._word.value < self.number:
            time.sleep(0)
            if time.perf_counter() > end:
                self._stream.synchronize()
                if self._word.value < self.number:
                    raise RuntimeError("aklr: dspark_step_inputs ended without its ticket")
        return None

    def wait(self, stream=None) -> None:
        if self._settled() is None:
            self.record()
        self._event.wait(stream)


_rings: dict[torch.device, _HostRing] = {}
_tickets = itertools.count(1)
_RESULTS = ("next_token_ids", "accept_lens", "block_accept_lens")


def _plain_result(result, return_logprob: bool, return_hidden_states: bool) -> bool:
    """Whether ``copy_to_cpu`` copies only the step's ids and lengths."""
    if return_logprob or getattr(result, "cap_lens", None) is not None:
        return False
    out = result.logits_output
    if out is not None:
        if return_hidden_states and out.hidden_states is not None:
            return False
        if getattr(out, "sampling_mask_output", None) is not None:
            return False
    return all(
        getattr(result, name, None) is None
        for name in (
            "routed_experts_output",
            "indexer_topk_output",
            "kv_weight_version_record",
            "expert_distribution_metrics",
        )
    )


@sglang_route(f"{_RESULT}.copy_to_cpu", versions=_VERSIONS, around=True)
def _copy_to_cpu(orig, self, return_logprob, return_hidden_states=True):
    tensors = {name: getattr(self, name, None) for name in _RESULTS}
    ids = tensors["next_token_ids"]
    if (
        not _rocm()
        or not serves_flash()
        or not _dspark_server()
        or not all(_on_device(t) and t.device == ids.device for t in tensors.values())
        or not _plain_result(self, return_logprob, return_hidden_states)
        or dspark_step_results.fallback_reason(**tensors) is not None
    ):
        return orig(self, return_logprob, return_hidden_states)
    ring = _rings.get(ids.device)
    if ring is None:
        ring = _rings[ids.device] = _HostRing(ids.device)
    slot = ring.take(tensors)
    if slot is None:
        return orig(self, return_logprob, return_hidden_states)
    _flush()
    copy_done = _Ticket(next(_tickets), slot, slot.views["next_token_ids"])
    results = _Results(tensors, slot, copy_done)
    for name in _RESULTS:
        setattr(self, name, slot.views[name])
    self.copy_done = copy_done
    self.copy_auxiliary_output_to_cpu()
    if tensors["accept_lens"].numel() == 1 and _verifies:
        # one request: the next step's inputs are written in the same launch
        _held.append(results)
        return None
    results.run()
    _log_once(
        "results", "aklr: copy_to_cpu writes the step's ids and lengths to pinned host memory in one launch"
    )
    _stand_in(copy_done)
    return None


# --- step boundary: a DSpark graph's replay inputs and metadata -----------------------------------------------

_FILLED = ("input_ids", "positions", "out_cache_loc", "req_pool_indices", "seq_lens")
_filling: list = []  # the runner whose load_batch holds its fill


def _same_view(a, b) -> bool:
    return (
        a.data_ptr() == b.data_ptr()
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.stride() == b.stride()
    )


def _span(t) -> tuple[int, int]:
    return t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()


def _disjoint(call: dict) -> bool:
    """Whether no output of ``dspark_replay_inputs``' call overlaps another tensor of it, but its own input in
    place."""
    for name in (*(f"graph_{n}" for n in _FILLED), "metadata_out_cache_loc"):
        lo, hi = _span(call[name])
        for other, t in call.items():
            if other == name or (other == name.removeprefix("graph_") and _span(t) == (lo, hi)):
                continue
            start, stop = _span(t)
            if start < hi and lo < stop:
                return False
    return True


def _fill_of(runner, dsts, srcs, issue) -> _Fill | None:
    """The copies as a fill to hold, ``issue`` issuing them: exactly the batch's ids, positions, cache slots, request
    slots and lengths into the heads of their graph buffers."""
    if len(dsts) != len(_FILLED):
        return None
    registry = runner.buffer_registry
    slots = {}
    for name in _FILLED:
        try:
            buffer = registry.get_slot(name).buffer
        except KeyError:
            return None
        if buffer is None:
            return None
        slots[buffer.data_ptr()] = name
    copies = {}
    for dst, src in zip(dsts, srcs):
        name = slots.get(dst.data_ptr())
        if name is None or name in copies:
            return None
        copies[name] = (dst, src)
    zero_padded = registry.get_slot("out_cache_loc").padding_policy.name == "ZERO"
    return _Fill(copies, zero_padded, issue)


@sglang_route(f"{_REGISTRY}._grouped_foreach_copy_", versions=_VERSIONS, around=True)
def _grouped_foreach_copy(orig, dsts, srcs):
    """A replay's input copies into the graph's buffers, held for the replay metadata copies that read them
    (``_init_forward_metadata_out_graph``) while ``load_batch`` holds them."""
    fill = None
    if _filling and _held_of(_Fill) is None:
        fill = _fill_of(_filling[0], dsts, srcs, lambda: orig(dsts, srcs))
    if fill is None:
        _flush()
        return orig(dsts, srcs)
    _held.append(fill)
    return None


def _replay_call(backend, forward_batch) -> tuple | None:
    """The captured metadata of a DSpark draft or target verify graph's replay and ``dspark_replay_inputs``' call
    writing it with the held fill: the step's ``out_cache_loc`` (SGLang's replay view carries the fill's source, or
    the graph's buffer it filled), zero-padded to the graph's token count. ``None`` where the metadata is not the raw
    one whose copies these are."""
    held = _held[-1] if _held else None
    if (
        not isinstance(held, _Fill)
        or held.stream != _stream()
        or not forward_batch.forward_mode.is_target_verify()
    ):
        return None
    hip = sys.modules[_HIP_BACKEND]
    bs = forward_batch.batch_size
    block = backend.target_verify_num_draft_tokens
    chosen = backend.cuda_graph_metadata_of_bucket_and_bs[hip._GraphBucket.TARGET_VERIFY].get(bs)
    if backend._uses_dspark_draft_window():
        if type(chosen) is not hip.DSV4RawDSparkDraftMetadata or chosen.block_size != block:
            return None
    elif type(chosen) is not hip.DSV4RawVerifyMetadata or forward_batch.ragged_verify_layout is not None:
        return None
    out_cache_loc = forward_batch.out_cache_loc
    if out_cache_loc is None or out_cache_loc.dim() != 1 or out_cache_loc.numel() > block * bs:
        return None
    # the metadata's request slots and lengths are the graph's buffers the fill writes: SGLang copies them in place
    if not (
        _same_view(chosen.req_pool_indices, forward_batch.req_pool_indices[:bs])
        and _same_view(chosen.seq_lens, forward_batch.seq_lens[:bs])
    ):
        return None
    # SGLang's replay view carries the step's own out_cache_loc (build_replay_fb_view), the fill's source: the
    # metadata takes it zero-padded to the graph's tokens (F.pad). Else the graph's buffer it fills, the graph's
    # token count: the fill's slots, then the padding the registry zeroed
    filled, source = held.copies["out_cache_loc"]
    if not _same_view(out_cache_loc, source) and (
        out_cache_loc.data_ptr() != filled.data_ptr()
        or out_cache_loc.numel() != block * bs
        or (filled.numel() < out_cache_loc.numel() and not held.zero_padded)
    ):
        return None
    seq_lens_cpu = forward_batch.seq_lens_cpu
    if seq_lens_cpu is not None:
        assert seq_lens_cpu[:bs].max().item() <= backend.MAX_SEQ_LEN_FOR_CAPTURE
    call = {name: src for name, (_, src) in held.copies.items()}
    call |= {f"graph_{name}": dst for name, (dst, _) in held.copies.items()}
    call["metadata_out_cache_loc"] = chosen.out_cache_loc
    return (chosen, call) if _disjoint(call) else None


_verifies: list = []  # the target verify's graph runner, from its first load_batch on
_staged: dict[
    str, tuple
] = {}  # the verify's replay inputs this step's launch wrote: {name: (buffer, source)}


def _verify_buffers() -> dict[str, torch.Tensor] | None:
    """The buffers of the target verify graph of one request that ``dspark_step_inputs`` writes, by their names in
    ``dspark_replay_inputs``' call (``_replay_call``)."""
    hip = sys.modules[_HIP_BACKEND]
    runner = _verifies[0]
    chosen = runner.attn_backend.cuda_graph_metadata_of_bucket_and_bs[hip._GraphBucket.TARGET_VERIFY].get(1)
    if type(chosen) is not hip.DSV4RawVerifyMetadata:
        return None
    buffers = {"metadata_out_cache_loc": chosen.out_cache_loc}
    for name in _FILLED[1:]:
        try:
            buffers[f"graph_{name}"] = runner.buffer_registry.get_slot(name).buffer
        except KeyError:
            return None
    return None if any(buffer is None for buffer in buffers.values()) else buffers


def _step_inputs(replay: dict) -> bool:
    """The whole seam before the draft's replay, whose inputs ``replay`` (``dspark_replay_inputs``' call) fills, in
    one launch with the target verify's: the held results, gather and window, where the fill is theirs."""
    if [type(held) for held in _held] != [_Results, _Gather, _Window, _Fill] or not _verifies:
        return False
    results, gather, window, fill = _held
    n = replay["input_ids"].numel()
    width = window.out.numel()
    buffers = _verify_buffers()
    if buffers is None or gather.bonus is None or width != n + 1:
        return False
    draft_ids, positions = window.draft_ids.view(-1), window.positions.view(-1)
    if not (
        all(held.stream == fill.stream for held in _held)
        and _same_view(replay["input_ids"], draft_ids)
        and _same_view(replay["positions"], positions[:n])
        and _same_view(replay["out_cache_loc"], window.out[:n])
        and _same_view(replay["req_pool_indices"], window.req_pool_indices)
        and _same_view(replay["seq_lens"], gather.out)
        and all(replay[f"graph_{name}"].numel() == n for name in ("input_ids", "positions", "out_cache_loc"))
        and all(buffers[f"graph_{name}"].numel() >= width for name in ("positions", "out_cache_loc"))
        and buffers["metadata_out_cache_loc"].numel() == width
        # the two graphs share the request's slot and length
        and all(
            replay[f"graph_{name}"].data_ptr() == buffers[f"graph_{name}"].data_ptr()
            for name in ("req_pool_indices", "seq_lens")
        )
    ):
        return False
    executor = _simulations[0] if _simulations else None
    if executor is None:
        correct_len, seed = _scratch(gather.out.device)
    else:
        correct_len, seed = executor._simulated_correct_len, executor.verify_epilogue.sim_seed_buf
    call = {
        **results.tensors,
        "future_indices": gather.indices,
        "new_seq_lens": gather.lens,
        "output_tokens": gather.tokens,
        "req_pool_indices": window.req_pool_indices,
        "req_to_token": window.req_to_token,
        "draft_ids": draft_ids,
        **results.slot.outputs,
        "results_done": results.slot.done,
        "seq_lens": gather.out,
        "bonus_tokens": gather.bonus,
        "positions": positions,
        "cache_loc": window.out,
        "draft_input_ids": replay["graph_input_ids"],
        "draft_positions": replay["graph_positions"],
        "draft_cache_loc": replay["graph_out_cache_loc"],
        "draft_metadata_cache_loc": replay["metadata_out_cache_loc"],
        "graph_req_pool_indices": replay["graph_req_pool_indices"],
        "graph_seq_lens": replay["graph_seq_lens"],
        "verify_positions": buffers["graph_positions"][:width],
        "verify_cache_loc": buffers["graph_out_cache_loc"][:width],
        "verify_metadata_cache_loc": buffers["metadata_out_cache_loc"],
        "correct_len": correct_len,
        "seed": seed,
    }
    if dspark_step_inputs.fallback_reason(**call) is not None:
        return False
    drawn = (0, 0) if executor is None else _draw(executor)
    launched = dspark_step_inputs(
        **call,
        ticket=results.copy_done.number,
        simulated_correct_len=drawn[0],
        simulated_bonus_seed=drawn[1],
    )
    if executor is not None:
        _drawn[:] = [executor]
    if isinstance(launched, FallbackReason):
        if executor is not None:
            _write_drawn(executor, *drawn)
        return False
    results.issued()
    _staged.update(
        positions=(buffers["graph_positions"], positions),
        out_cache_loc=(buffers["graph_out_cache_loc"], window.out),
        metadata_out_cache_loc=(buffers["metadata_out_cache_loc"], window.out),
        req_pool_indices=(buffers["graph_req_pool_indices"], window.req_pool_indices),
        seq_lens=(buffers["graph_seq_lens"], gather.out),
    )
    _log_once("step", "aklr: a DSpark step's eager work before its draft's replay runs in one launch")
    return True


@functools.cache
def _scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """What ``dspark_step_inputs`` writes the simulated acceptance to where none is simulated; nobody reads it."""
    return torch.zeros(1, dtype=torch.int64, device=device), torch.zeros(1, dtype=torch.int32, device=device)


def _in_place(replay: dict) -> bool:
    """Whether the replay's inputs are all in the graph's buffers: written there by this step's
    ``dspark_step_inputs`` from the very tensors ``replay`` would copy, or read from the buffer itself."""

    def there(dst, src, name) -> bool:
        if dst.data_ptr() == src.data_ptr() and dst.dtype == src.dtype:
            return src.numel() == dst.numel()
        buffer, source = _staged.get(name, (None, None))
        return buffer is not None and buffer.data_ptr() == dst.data_ptr() and _same_view(source, src)

    return (
        bool(_staged)
        and all(there(replay[f"graph_{name}"], replay[name], name) for name in _FILLED)
        and there(replay["metadata_out_cache_loc"], replay["out_cache_loc"], "metadata_out_cache_loc")
    )


def _issue_replay(call: dict) -> bool:
    """The held fill and the metadata's copies, with whatever is held before them; whether they are done."""
    if _in_place(call):
        _log_once("verify", "aklr: the target verify's replay inputs are written before the draft's replay")
        return True
    if len(_held) > 1:
        if _step_inputs(call):
            return True
        fill = _held.pop()
        _flush()
        _held.append(fill)
    if isinstance(dspark_replay_inputs(**call), FallbackReason):
        return False
    _log_once("replay", "aklr: a DSpark graph's replay inputs and metadata copies run in one launch")
    return True


@sglang_route(
    f"{_HIP_BACKEND}.DeepseekV4HipRadixBackend.init_forward_metadata_out_graph",
    versions=_VERSIONS,
    around=True,
)
def _init_forward_metadata_out_graph(orig, self, forward_batch, in_capture=False):
    replay = None if in_capture else _replay_call(self, forward_batch)
    if replay is not None:
        chosen, call = replay
        if _issue_replay(call):
            _held.clear()
            if type(chosen) is sys.modules[_HIP_BACKEND].DSV4RawVerifyMetadata:
                chosen.extend_seq_lens = None
            self.forward_metadata = chosen
            self._refresh_fp4_prefill_workspace(forward_batch)
            return None
    _flush()
    return orig(self, forward_batch, in_capture)


@functools.cache
def _holds_fill(runner) -> bool:
    """Whether nothing ``load_batch`` runs between its input copies and the replay metadata prep reads the graph's
    buffers: the runner's attention backend DeepseekV4HipRadixBackend (whose metadata prep runs the held copies
    first, ``_init_forward_metadata_out_graph``); no metadata glue graph, two-batch overlap, LoRA, HiSparse or
    Mamba checkpoints."""
    if not _rocm():
        return False
    hip = getattr(sys.modules.get(_HIP_BACKEND), "DeepseekV4HipRadixBackend", None)
    backend = getattr(runner, "attn_backend", None)
    return (
        hip is not None
        and isinstance(backend, hip)
        and type(backend).init_forward_metadata_out_graph is hip.init_forward_metadata_out_graph
        and getattr(runner, "_metadata_glue", 1) is None
        and getattr(runner, "enable_two_batch_overlap", True) is False
        and getattr(runner.model_runner, "lora_manager", 1) is None
        and getattr(runner.model_runner, "hisparse_coordinator", 1) is None
        and getattr(runner, "_verify_checkpoint_ids", 1) is None
    )


@sglang_route(f"{_RUNNER}.load_batch", versions=_VERSIONS, around=True)
def _load_batch(orig, self, forward_batch, pp_proxy_tensors=None):
    if (
        not _dspark(forward_batch.spec_algorithm)
        or pp_proxy_tensors is not None
        or forward_batch.input_embeds is not None
        or not _holds_fill(self)
    ):
        return orig(self, forward_batch, pp_proxy_tensors)
    # the draft's fill joins what is held before it (``_step_inputs``)
    if not self.model_runner.is_draft_worker:
        _flush()
        _verifies[:] = [self]
    _filling[:] = [self]
    try:
        return orig(self, forward_batch, pp_proxy_tensors)
    finally:
        _filling.clear()
        _flush()


@sglang_route(f"{_RUNNER}.can_run_graph", versions=_VERSIONS, around=True)
def _can_run_graph(orig, self, forward_batch):
    """A step that is not replayed reads what is held."""
    can_run = orig(self, forward_batch)
    if not can_run:
        _flush()
    return can_run


def _draft_tail(sampler):
    """What the draft monokernel's forward leaves to ``sampler`` in a capture (its ``DraftTail``), or None."""
    entries = getattr(getattr(sampler, "model", None), "__dict__", {}).get("_megakernel")
    return getattr(entries, "tail", None)


@sglang_route(f"{_SAMPLER}.DsparkDraftSampler.__call__", versions=_VERSIONS, around=True)
def _draft_sampler_call(orig, self, hidden_states, input_ids):
    """A captured draft's sampler whose forward left it its last launches (``DraftTail``): the one launch writes the
    ids to verify too."""
    tail, ids = _draft_tail(self), self.verify_ids
    if tail is None or tail.held is None:
        return orig(self, hidden_states, input_ids)
    bs = hidden_states.shape[0] // self.query_token_num
    tail.block_ids = None if ids is None else ids[:bs]
    self.verify_ids = None
    try:
        orig(self, hidden_states, input_ids)
    finally:
        self.verify_ids = ids
    if tail.held is not None:
        raise RuntimeError("aklr: a DSpark draft's sampler took other rows than its forward's")
    if tail.block_ids is not None:
        # the launches one by one: they write the drafted tokens alone
        tail.block_ids = None
        drafted = self.out[: bs * self.gamma].view(bs, self.gamma)
        torch.cat([input_ids.view(bs, self.query_token_num)[:, :1], drafted], dim=1, out=ids[:bs])
    return None


@sglang_route(f"{_WORKER}._maybe_build_draft_sampler", versions=_VERSIONS, around=True)
def _maybe_build_draft_sampler(orig, self):
    """The draft graph's tail, captured after this, writes the ids to verify (``DraftSampler.verify_ids``) into the
    target verify graph's input buffer: its replay has none to copy (``_in_place``)."""
    sampler = orig(self)
    tail = _draft_tail(sampler)
    if tail is not None:
        tail.sampler = sampler
    ids = getattr(sampler, "verify_ids", None)
    target = self.target_worker.model_runner.decode_cuda_graph_runner
    if not _rocm() or not serves_flash() or not _on_device(ids) or target is None:
        return sampler
    try:
        buffer = target.buffer_registry.get_slot("input_ids").buffer
    except KeyError:
        return sampler
    if buffer is not None and buffer.dtype == ids.dtype and buffer.numel() >= ids.numel():
        sampler.verify_ids = buffer.view(-1)[: ids.numel()].view(ids.shape)
        _log_once(
            "ids", "aklr: the draft graph writes the ids to verify into the target graph's input buffer"
        )
    return sampler


# --- step boundary: the simulated acceptance ------------------------------------------------------------------


_simulations: list = []  # the executor that simulates the acceptance
_drawn: list = []  # the same, where this step's draws are made and written


def _draw(executor) -> tuple[int, int]:
    """A step's simulated correct length and bonus seed: SGLang's draws, in its order."""
    verify = sys.modules[_VERIFY]
    rng = executor._simulated_acc_len_rng
    simulated_acc_len = verify.sample_simulated_acc_len(
        executor._simulate_acc_len, verify.SIMULATE_ACC_METHOD, executor.gamma + 1, generator=rng
    )
    executor._simulated_bonus_seed = int(torch.randint(0, 2**31, (1,), generator=rng))
    return simulated_acc_len - 1, executor._simulated_bonus_seed


def _write_drawn(executor, correct_len: int, seed: int) -> None:
    call = {"correct_len": executor._simulated_correct_len, "seed": executor.verify_epilogue.sim_seed_buf}
    written = dspark_simulated_step(**call, simulated_correct_len=correct_len, simulated_bonus_seed=seed)
    if isinstance(written, FallbackReason):
        call["correct_len"].fill_(correct_len)
        call["seed"].fill_(seed)


@sglang_route(f"{_VERIFY}.TargetVerifyExecutor.begin_simulated_step", versions=_VERSIONS, around=True)
def _begin_simulated_step(orig, self):
    # SGLANG_OPT_DSV41_DSPARK_SIM_DRAW_AHEAD draws before the draft replay.
    # Finish the held copies now so the replay cannot draw a second time.
    if _held_of(_Window) is not None:
        _flush()
    if _drawn and _drawn.pop() is self:
        return None
    epilogue = self.verify_epilogue
    if not serves_flash() or self._simulated_correct_len is None or epilogue is None:
        return orig(self)
    call = {"correct_len": self._simulated_correct_len, "seed": epilogue.sim_seed_buf}
    if dspark_simulated_step.fallback_reason(**call) is not None:
        return orig(self)
    _simulations[:] = [self]
    _write_drawn(self, *_draw(self))
    return None


# --- step boundary: the next step's inputs off the future relay -----------------------------------------------


def _plain_resolve(future_map, batch) -> bool:
    """Whether the step's inputs resolve through SGLang's ``resolve_forward_inputs`` to the spec extras' gather of
    the bonus tokens only."""
    overlap = sys.modules[_OVERLAP]
    scheduler = sys.modules.get("sglang.srt.managers.scheduler")
    return (
        not overlap._DEBUG_ASSERT
        and scheduler is not None
        and scheduler.Scheduler.resolve_forward_inputs is overlap.resolve_forward_inputs
        and batch.enable_overlap
        and not batch.spec_algorithm.is_none()
        and batch.prefill_input_ids_cpu is None
        and not future_map.need_topk
        and not future_map.need_hidden_states
    )


@sglang_route(f"{_FUTURE_MAP}.resolve_seq_lens_cpu", versions=_VERSIONS, around=True)
def _resolve_seq_lens_cpu(orig, self, batch, stream_ordered=False):
    """The GPU-only gather of the step's sequence lengths, held for the bonus tokens' (``_resolve_spec_extras``
    runs next): one launch for both."""
    _staged.clear()
    fi = getattr(batch.spec_info, "future_indices", None)
    lens, tokens = self.new_seq_lens_buf, getattr(self, "output_tokens_buf", None)
    if (
        not stream_ordered
        or not _dspark(self.spec_algo)
        or self.needs_cpu_seq_lens
        or any(type(held) is not _Results for held in _held)
        or not _on_device(fi)
        or fi.shape[0] == 0
        or tokens is None
        or not _rocm()
        or not _plain_resolve(self, batch)
        or dspark_relay_gather.fallback_reason(future_indices=fi, new_seq_lens=lens, output_tokens=tokens)
        is not None
    ):
        _flush()
        return orig(self, batch, stream_ordered)
    seq_lens = torch.empty(fi.shape[0], dtype=lens.dtype, device=lens.device)
    if self.publish_ready is not None:
        self._publish_fresh = False
    batch.seq_lens = seq_lens
    batch.seq_lens_cpu = None
    batch.seq_lens_sum = None
    _held.append(_Gather(seq_lens, lens, fi))
    return None


@sglang_route(f"{_FUTURE_MAP}.flush_deferred_relay", versions=_VERSIONS, around=True)
def _flush_deferred_relay(orig, self):
    if self._deferred_relay is not None:
        _flush()
    return orig(self)


def _bonus_tokens(future_map, batch) -> bool:
    """``_resolve_spec_extras`` for a draft input that takes only its bonus tokens, in one launch with the held
    gather of the lengths; at one request held on for ``dspark_step_inputs``."""
    held = _held[-1]
    draft_input = batch.spec_info
    indices = getattr(draft_input, "future_indices", None)
    if (
        type(held) is not _Gather
        or indices is not held.indices
        or held.stream != _stream()
        or getattr(draft_input, "future_dsa_topk_indices_available", True)
        or future_map.takes_deferred_relay(batch)
        or not _plain_resolve(future_map, batch)
    ):
        return False
    future_map.flush_deferred_relay()
    if not _held:  # the relay it flushed ran the gather
        return False
    held.tokens = future_map.output_tokens_buf
    held.bonus = torch.empty(indices.shape[0], dtype=held.tokens.dtype, device=held.tokens.device)
    if indices.shape[0] != 1 or _held[0] is held:
        _flush()
        _log_once("relay", "aklr: the next step's lengths and bonus tokens are gathered in one launch")
    # as SGLang's _resolve_spec_extras: the indices live until the gather that reads them is done
    indices.record_stream(_stream())
    draft_input.bonus_tokens = held.bonus
    draft_input.dsa_topk_indices = None
    return True


@sglang_route(f"{_FUTURE_MAP}._resolve_spec_extras", versions=_VERSIONS, around=True)
def _resolve_spec_extras(orig, self, batch):
    if _held and _bonus_tokens(self, batch):
        return None
    _flush()
    return orig(self, batch)


@sglang_route(f"{_CACHE_LOCS}.assign_extend_cache_locs_uniform_func", versions=_VERSIONS, around=True)
def _assign_extend_cache_locs_uniform(
    orig,
    req_pool_indices,
    req_to_token,
    start_offset,
    batch_size,
    draft_token_num,
    device,
    *,
    full_v2p=None,
    swa_v2p=None,
    full_out=None,
    swa_out=None,
    page_size=1,
    positions_out=None,
    anchor_src=None,
    anchor_out=None,
):
    """The verify window of one request off the held gather, held for the draft's fill (``_step_inputs``)."""
    gather = _held[-1] if _held else None
    outputs = dict(
        full_v2p=full_v2p,
        swa_v2p=swa_v2p,
        full_out=full_out,
        swa_out=swa_out,
        page_size=page_size,
        positions_out=positions_out,
        anchor_src=anchor_src,
        anchor_out=anchor_out,
    )
    given = {name for name, value in outputs.items() if value is not None and name != "page_size"}

    def issue():
        return orig(
            req_pool_indices, req_to_token, start_offset, batch_size, draft_token_num, device, **outputs
        )

    if (
        type(gather) is not _Gather
        or gather.bonus is None
        or gather.stream != _stream()
        or batch_size != 1
        or given != {"positions_out", "anchor_src", "anchor_out"}
        or not _same_view(start_offset, gather.out)
        or not _same_view(anchor_src.view(-1), gather.bonus)
        or not positions_out.is_contiguous()
        or not anchor_out.is_contiguous()
    ):
        _flush()
        return issue()
    out = torch.empty(draft_token_num, dtype=torch.int64, device=start_offset.device)
    _held.append(_Window(out, positions_out, anchor_out, req_pool_indices, req_to_token, issue))
    return out
