# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The ops of DSpark's verify step and their routes on SGLang 1.0.0, in sections after the ops: the verify logits
kept on the TP ranks' shards, the static verify graph's tail, and the seams between the step's graph replays."""

from __future__ import annotations

import functools
import logging
import os
import sys
import time

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.deepseek_v41.api import serves_flash
from aklr.plugins.sglang.speculative.dspark.contract import (
    DSPARK_RELAY_GATHER,
    DSPARK_REPLAY_INPUTS,
    DSPARK_SHARD_ARGMAX,
    DSPARK_SIMULATED_STEP,
    DSPARK_STEP_RESULTS,
    DSPARK_VERIFY_TAIL,
)

__all__ = [
    "dspark_relay_gather",
    "dspark_replay_inputs",
    "dspark_shard_argmax",
    "dspark_simulated_step",
    "dspark_step_results",
    "dspark_verify_tail",
    "host_buffer",
    "settle",
    "shard_argmax",
]

_LOGGER = logging.getLogger(__name__)

_VERSIONS = ("1.0.0",)
_VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"

_logged: set[str] = set()


def _log_once(key: str, message: str) -> None:
    if key not in _logged:
        _logged.add(key)
        _LOGGER.info(message)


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


_STATE = _State()


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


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
    _STATE.shards = torch.empty((base.shape[0], part), dtype=lm_head.weight.dtype, device=buf.device)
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

    def sglang():
        return orig(self, hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer)

    state = _STATE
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
    if state.pending is not None:
        # the capture before this one never reached the tail hook: nothing settled its buffer
        raise RuntimeError("aklr: a DSpark verify graph ended without its epilogue's capture hook")
    torch.matmul(hidden_states, lm_head.weight.T, out=state.shards[:rows])
    state.pending = buf
    return buf


@sglang_route(f"{_VERIFY}.DsparkVerifyEpilogue.capture_hook", versions=_VERSIONS, around=True)
def _capture_hook(orig, self, runner, out, forward_batch, num_tokens):
    """The graph's tail: its accept takes the argmax off the shards when nothing else in it reads the
    logits; else the logits are gathered here, in the graph, before SGLang's hook reads them."""
    state = _STATE
    pending, state.pending = state.pending, None
    if pending is None:
        return orig(self, runner, out, forward_batch, num_tokens)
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


@sglang_route(f"{_VERIFY}.DsparkVerifyEpilogue.run_static", versions=_VERSIONS, around=True)
def _run_static(orig, self, io, *, accept, gate, kv_projected=False):
    """The accept, its block lengths, the history commit and the relay scatter of ``run_static`` as the op, then
    its draft-KV commit; returns that the engram history was committed, as ``run_static`` does."""
    call = _tail_call(self, io) if _takes_tail(self, io, accept, gate) else None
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
    """``resolve_seq_lens_cpu``'s gather of the step's lengths off the future relay: ``out = lens[indices]``."""

    def __init__(self, out, lens, indices):
        super().__init__(lambda: torch.index_select(lens, 0, indices, out=out))
        self.out, self.lens, self.indices = out, lens, indices


_held: list[_Held] = []


def _flush() -> None:
    if _held:
        _held.pop().run()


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


class _HostRing:
    """Pinned host slots the step's results are written to by device address, reused round robin. A slot is reused
    only once its tensors are referred to by nothing but the ring (the result was processed and dropped); otherwise
    it gets a new buffer and the old one lives on with whoever holds it."""

    SLOTS = 64
    BYTES = 8192  # the results of 128 requests of 6 verified tokens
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

    def write(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor] | None:
        """Host copies of ``tensors`` by name, written by ``dspark_step_results`` on the current stream; ``None``
        where they do not fit a slot or the op falls back."""
        offsets, end = [], 0
        for t in tensors.values():
            offsets.append(end)
            end += -(-t.numel() * t.element_size() // self.ALIGN) * self.ALIGN
        if end > self.BYTES:
            return None
        k = self._pos % self.SLOTS
        if self._bufs[k] is None or not self._idle(k):
            pinned = host_buffer(self.BYTES, self._device)
            if pinned is None:
                return None
            (self._bufs[k], self._aliases[k]), self._views[k] = pinned, []
        buf, alias = self._bufs[k], self._aliases[k]

        def at(base, t, offset):
            return base[offset : offset + t.numel() * t.element_size()].view(t.dtype).view(t.shape)

        outputs = {f"{n}_out": at(alias, t, o) for (n, t), o in zip(tensors.items(), offsets)}
        if isinstance(dspark_step_results(**tensors, **outputs), FallbackReason):
            return None
        self._pos += 1
        views = {n: at(buf, t, o) for (n, t), o in zip(tensors.items(), offsets)}
        self._views[k] = list(views.values())
        # the buffer, its views and the storage object asked
        self._uses[k] = torch._C._storage_Use_Count(buf.untyped_storage()._cdata)
        return views


_rings: dict[torch.device, _HostRing] = {}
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
    views = ring.write(tensors)
    if views is None:
        return orig(self, return_logprob, return_hidden_states)
    _log_once(
        "results", "aklr: copy_to_cpu writes the step's ids and lengths to pinned host memory in one launch"
    )
    stream = _stream()
    for name, tensor in tensors.items():
        # as SGLang's async_d2h: the sources live until the copy that reads them is done
        tensor.record_stream(stream)
        setattr(self, name, views[name])
    self.copy_auxiliary_output_to_cpu()
    self.copy_done.record()
    _stand_in(self.copy_done)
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
    fill = _fill_of(_filling[0], dsts, srcs, lambda: orig(dsts, srcs)) if _filling and not _held else None
    if fill is None:
        return orig(dsts, srcs)
    _held.append(fill)
    return None


def _replay_call(backend, forward_batch) -> tuple | None:
    """The captured metadata of a DSpark draft or target verify graph's replay and ``dspark_replay_inputs``' call
    writing it with the held fill: the step's ``out_cache_loc`` (SGLang's replay view carries the fill's source, or
    the graph's buffer it filled), zero-padded to the graph's token count. ``None`` where the metadata is not the raw
    one whose copies these are."""
    held = _held[0] if _held else None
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


@sglang_route(
    f"{_HIP_BACKEND}.DeepseekV4HipRadixBackend.init_forward_metadata_out_graph",
    versions=_VERSIONS,
    around=True,
)
def _init_forward_metadata_out_graph(orig, self, forward_batch, in_capture=False):
    replay = None if in_capture else _replay_call(self, forward_batch)
    if replay is not None:
        chosen, call = replay
        if not isinstance(dspark_replay_inputs(**call), FallbackReason):
            _held.clear()
            _log_once("replay", "aklr: a DSpark graph's replay inputs and metadata copies run in one launch")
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
    _flush()
    _filling[:] = [self]
    try:
        return orig(self, forward_batch, pp_proxy_tensors)
    finally:
        _filling.clear()
        _flush()


# --- step boundary: the simulated acceptance ------------------------------------------------------------------


@sglang_route(f"{_VERIFY}.TargetVerifyExecutor.begin_simulated_step", versions=_VERSIONS, around=True)
def _begin_simulated_step(orig, self):
    epilogue = self.verify_epilogue
    if not serves_flash() or self._simulated_correct_len is None or epilogue is None:
        return orig(self)
    call = {"correct_len": self._simulated_correct_len, "seed": epilogue.sim_seed_buf}
    if dspark_simulated_step.fallback_reason(**call) is not None:
        return orig(self)
    # SGLang's draws, in its order
    verify = sys.modules[_VERIFY]
    rng = self._simulated_acc_len_rng
    simulated_acc_len = verify.sample_simulated_acc_len(
        self._simulate_acc_len, verify.SIMULATE_ACC_METHOD, self.gamma + 1, generator=rng
    )
    self._simulated_bonus_seed = int(torch.randint(0, 2**31, (1,), generator=rng))
    taken = dspark_simulated_step(
        **call, simulated_correct_len=simulated_acc_len - 1, simulated_bonus_seed=self._simulated_bonus_seed
    )
    if isinstance(taken, FallbackReason):
        self._simulated_correct_len.fill_(simulated_acc_len - 1)
        epilogue.sim_seed_buf.fill_(self._simulated_bonus_seed)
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
    fi = getattr(batch.spec_info, "future_indices", None)
    lens, tokens = self.new_seq_lens_buf, getattr(self, "output_tokens_buf", None)
    if (
        not stream_ordered
        or not _dspark(self.spec_algo)
        or self.needs_cpu_seq_lens
        or _held
        or not _on_device(fi)
        or fi.shape[0] == 0
        or tokens is None
        or not _rocm()
        or not _plain_resolve(self, batch)
        or dspark_relay_gather.fallback_reason(future_indices=fi, new_seq_lens=lens, output_tokens=tokens)
        is not None
    ):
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
    gather of the lengths."""
    held = _held[0] if _held else None
    draft_input = batch.spec_info
    indices = getattr(draft_input, "future_indices", None)
    if (
        not isinstance(held, _Gather)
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
    tokens = future_map.output_tokens_buf
    bonus = torch.empty(indices.shape[0], dtype=tokens.dtype, device=tokens.device)
    gathered = dspark_relay_gather(
        future_indices=indices,
        new_seq_lens=held.lens,
        output_tokens=tokens,
        seq_lens=held.out,
        bonus_tokens=bonus,
    )
    if isinstance(gathered, FallbackReason):
        return False
    _held.clear()
    _log_once("relay", "aklr: the next step's lengths and bonus tokens are gathered in one launch")
    # as SGLang's _resolve_spec_extras: the indices live until the gather that reads them is done
    indices.record_stream(_stream())
    draft_input.bonus_tokens = bonus
    draft_input.dsa_topk_indices = None
    return True


@sglang_route(f"{_FUTURE_MAP}._resolve_spec_extras", versions=_VERSIONS, around=True)
def _resolve_spec_extras(orig, self, batch):
    if _held and _bonus_tokens(self, batch):
        return None
    _flush()
    return orig(self, batch)
