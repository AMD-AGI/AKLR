# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The ops of DSpark's verify step and their routes on SGLang 1.0.0, in sections after the ops: the verify logits
kept on the TP ranks' shards and the static verify graph's tail."""

from __future__ import annotations

import logging
import os
import sys

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.speculative.dspark.contract import (
    DSPARK_SHARD_ARGMAX,
    DSPARK_VERIFY_TAIL,
)

__all__ = [
    "dspark_shard_argmax",
    "dspark_verify_tail",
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
def dspark_shard_argmax(shard, start=0, pad=0, tp_size=4, index=None): ...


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
# torch.distributed's default group), so the graph leaves the logits buffer unwritten. After a replay whose step is
# not the graph's own greedy accept (a sampled row, logprobs, a watermark, an accept that is not folded), the shards
# are gathered into the buffer before anything reads it, as SGLang's graph would have left it. A graph whose rows the
# op does not serve gathers the shards into the buffer itself, for SGLang's argmax.
#
# Taken only where SGLang's own code path is the plain one: a DSpark static verify graph with the fused accept tail at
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
        self.pad = 0  # the shard's last columns past the vocabulary
        self.start = 0  # the vocabulary index of its first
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
    part = lm_head.weight.shape[0]
    start = get_parallel().tp_group.rank_in_group * part
    _STATE.processor, _STATE.base = processor, base
    _STATE.shards = torch.empty((base.shape[0], part), dtype=lm_head.weight.dtype, device=buf.device)
    _STATE.start = start
    _STATE.pad = part - max(0, min(part, processor.vocab_size - start))
    _STATE.ranks = _one_launch_ranks(get_parallel().tp_group)


def _one_launch_ranks(group):
    """The TP group's size where its ranks are torch.distributed's default group's, the ranks dspark_shard_argmax's
    peer buffer maps (no pipeline or data parallel ranks beside them), else None: every rank's alike."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() == group.world_size:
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
    out = shard_argmax(state.shards[:rows], start=state.start, pad=state.pad, ranks=state.ranks)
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
        out = shard_argmax(state.shards[:rows], start=state.start, pad=state.pad, ranks=state.ranks)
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


def shard_argmax(shard, *, start: int, pad: int, ranks: int | None):
    """The row argmax of the logits from column ``start`` on, ``shard``'s columns but its last ``pad``, in one launch
    a rank (``dspark_shard_argmax``) with ``ranks``, the TP group's size where it is torch.distributed's default
    group; a FallbackReason without ``ranks`` or where the op does not serve the rows. Every rank takes the same
    path: the op's verdict is the same on every rank of the group (one schema, one Point)."""
    if ranks is None:
        return FallbackReason.OUT_OF_CONTRACT
    return dspark_shard_argmax(shard, start, pad, ranks)


# --- verify tail ----------------------------------------------------------------------------------------------

# The tail of SGLang's DSpark static verify graph as one op (``dspark_verify_tail``).
#
# After the target's argmax the static greedy epilogue (``DsparkVerifyEpilogue.run_static``) runs five small kernels:
# the fused accept tail, the block accept lengths' copy, the engram history commit and the future relay's two
# scatters. On MI355X every kernel node of a graph costs about 4.3 us whatever it does, and these read and write a few
# bytes a request; the op does all five in one launch, each output into SGLang's buffer, then SGLang's draft-KV commit
# runs as ``run_static`` runs it.
#
# Taken where the step is SGLang's static greedy accept with its fused accept tail and no simulated bonus
# (``SGLANG_DSPARK_SIMULATE_FOLD``), the draft-KV commit folded into the graph, the block accept lengths kept
# (``SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH``), an engram history and the future relay built
# (``SGLANG_OPT_DSV41_DSPARK_POST_FOLD``; SGLang's first warm-up builds it), and where the op serves the step's batch
# size. Anything else runs SGLang's ``run_static``.


def _takes_tail(epilogue, io, accept, gate) -> bool:
    """Whether the step is SGLang's static greedy accept with its fused accept tail, no simulated bonus and the
    step's gate, with every piece the op writes: the folded draft-KV commit's gated lengths, the block accept
    lengths, the engram history and the future relay."""
    cls = sys.modules[_VERIFY].DsparkVerifyEpilogue
    bs = io.candidates.shape[0]
    return (
        getattr(accept, "__func__", None) is cls._accept_static_greedy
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
