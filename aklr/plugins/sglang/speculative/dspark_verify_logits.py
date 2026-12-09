# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DSpark's verify logits on a vocabulary split over TP ranks: they cross the ranks when something reads
them, not at every step.

SGLang's target verify computes each rank's shard of the logits (``[rows, vocab / tp]`` in the head's
dtype), all-gathers the whole ``[rows, vocab]`` row, casts it to the float32 logits buffer and, in a static
verify graph whose accept is the fused greedy tail, takes its row argmax: the gather is as long as the link
takes for the bytes (0.38 ms of a 22.7 ms decode iteration at 32 requests on MI355X TP2), and a step whose
rows are all greedy reads nothing else of them.

Here a static verify graph keeps the shard on the rank, and its tail's argmax is the best of each rank's
best -- ``(value, index)`` pairs per block of the shard, gathered, then the best of them, NaN first and the
lowest index among equals as SGLang's ``row_argmax`` -- so the graph leaves the logits buffer unwritten.
After a replay whose step is not the graph's own greedy accept (a sampled row, logprobs, an accept that is
not folded), the shards are gathered into the buffer before anything reads it, as SGLang's graph would have
left it.

Taken only where SGLang's own code path is the plain one: a DSpark static verify graph with the fused
accept tail at every batch size (``SGLANG_DSPARK_FUSED_ACCEPT_TAIL``, which the DeepSeek-V4.1 monokernel's
glue turns on) and no ``SGLANG_DSPARK_SIMULATE_FOLD``; a head that is one bf16 weight (no LoRA, no
quantized or fp32 head, none of SGLang 1.0's own verify heads or vocab-shard verifies), no logit scale,
soft cap or bias; TP without DP attention; none of SGLang's observers of the verify logits. Anything else
runs SGLang's code. ``AKLR_SGLANG_DSPARK_VERIFY_LOGITS=0`` turns this off.

SGLang 0.5.23 and 1.0 differ in two of the functions wrapped: 1.0 builds the verify executor, which holds
the epilogue, in ``DSparkWorkerV2._build_verify_executor`` (the epilogue's own ``__init__`` takes other
arguments), and its static tail takes the argmax from ``sampling_argmax`` in place of ``_row_argmax``."""

from __future__ import annotations

import logging
import os
import sys

from aklr.core.platform import env
from aklr.plugins.sglang.hook import sglang_route

__all__: list[str] = []

_LOGGER = logging.getLogger(__name__)

# AKLR_SGLANG_DSPARK_VERIFY_LOGITS is on by default: DeepSeek-V4.1's glue (``dsv41_glue``) turns the fused
# accept tail on on SGLang's forward too
_V0523 = ("0.5.23",)
_V100 = (">=1.0.0.dev20261206,<=1.0.0",)
_VERSIONS = _V0523 + _V100
_LOGITS = "sglang.srt.layers.logits_processor.LogitsProcessor"
_VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"
_WORKER = "sglang.srt.speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2"
# SGLang's observers that read a step's verify logits after its accept
_OBSERVERS = (
    "SGLANG_DSPARK_STS_COLLECT_PATH",
    "SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS",
    "SGLANG_DSPARK_BLOCK_ACCEPT_ESTIMATE_PATH",
    "SGLANG_DSPARK_BLOCK_ACCEPT_ONLINE_INTERVAL",
)
# a shard's columns a block of the first launch
_BLOCK = 4096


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
        self.valid = 0  # the shard's columns inside the vocabulary
        self.start = 0  # the vocabulary index of its first
        self.pending = None  # (processor, buffer) of the capture between its logits and its tail hook
        self.fusing = None  # the buffer whose argmax the running tail hook may take off the shards
        self.fused = False  # a captured graph left the buffer unwritten
        self.step = None  # (bs, armed) of the static step about to run


_STATE = _State()


def _capturing() -> bool:
    import torch

    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _head_is_plain(processor, hidden_states, lm_head) -> bool:
    """Whether SGLang's ``_compute_lm_head`` is ``matmul(hidden_states, weight.T)`` in bf16."""
    import torch

    module = sys.modules[type(processor).__module__]
    weight = getattr(lm_head, "weight", None)
    # SGLang 1.0 runs a bf16 head on aiter's GEMM where this holds (gfx1250)
    aiter_head = getattr(module, "_aiter_lm_head_ok", None)
    return (
        isinstance(weight, torch.Tensor)
        and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
        and not module.should_apply_lm_head_quant_method(lm_head, getattr(lm_head, "quant_method", None))
        and weight.dtype == torch.bfloat16
        and hidden_states.dtype == weight.dtype
        and not processor.use_fp32_lm_head
        and not processor.use_fp32_lm_head_output
        and processor.rl_on_policy_target is None
        and not module.use_intel_amx_backend(lm_head)
        and not (aiter_head is not None and aiter_head(hidden_states, weight))
    )


def _why_not(processor, hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer):
    """Why this target-verify call's logits are gathered as SGLang gathers them, or None."""
    import torch
    from sglang.srt.runtime_context import get_parallel

    epilogue = _STATE.epilogue
    if epilogue is None:
        return "no DSpark verify epilogue"
    if epilogue.simulate_fold or not epilogue._fused_accept_tail or epilogue._accept_tail_bs != (1, 0):
        return "the static graph's accept is not the fused greedy tail at every batch size"
    if _observed():
        return "an observer of the verify logits is on"
    parallel = get_parallel()
    if (
        not processor.do_tensor_parallel_all_gather
        or processor.use_attn_tp_group
        or processor.do_tensor_parallel_all_gather_dp_attn
        or processor.use_tp_lm_head_all_to_all
        or parallel.attn_dp_enabled
    ):
        return "the logits are not gathered over the TP group alone"
    # SGLang 1.0's own target-verify heads (a megakernel's) and vocab-shard verifies (EAGLE's, DFlash's)
    if getattr(processor, "verify_lm_head", None) is not None:
        return "a megakernel computes the verify head"
    if getattr(processor, "sharded_verify", False) or getattr(processor, "defer_verify_gather", False):
        return "SGLang keeps the verify logits on the shards itself"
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
    import torch
    from sglang.srt.runtime_context import get_parallel

    base = buf._base if buf._base is not None else buf
    part = lm_head.weight.shape[0]
    start = get_parallel().tp_group.rank_in_group * part
    _STATE.processor, _STATE.base = processor, base
    _STATE.shards = torch.empty((base.shape[0], part), dtype=lm_head.weight.dtype, device=buf.device)
    _STATE.start = start
    _STATE.valid = max(0, min(part, processor.vocab_size - start))


def _fill(logits) -> None:
    """``logits`` (the buffer's first rows) as SGLang's gather and cast leave them, from the shards."""
    import torch

    processor = _STATE.processor
    rows = logits.shape[0]
    gathered = processor._logits_gatherer(_STATE.shards[:rows])
    if gathered.shape[1] > logits.shape[1]:
        gathered = gathered[:, : logits.shape[1]]
    if gathered.is_contiguous() and gathered.dtype in (torch.float16, torch.bfloat16):
        sys.modules[type(processor).__module__].cast_to_float32_logits(gathered, logits)
    else:
        logits.copy_(gathered)


def _register(epilogue) -> None:
    """The process's verify epilogue: its graphs are the ones whose logits may stay on the shards."""
    if epilogue is not None and env.AKLR_SGLANG_DSPARK_VERIFY_LOGITS:
        _STATE.__init__()
        _STATE.epilogue = epilogue


@sglang_route(f"{_VERIFY}.DsparkVerifyEpilogue.__init__", versions=_V0523, around=True)
def _epilogue_init(
    orig,
    self,
    *,
    max_bs,
    verify_num_draft_tokens,
    device,
    tp_sync,
    commit_ctx=None,
    fused_argmax=False,
    simulated_correct_len=None,
    simulate_fold=False,
    fused_accept_tail=False,
    accept_tail_min_bs=1,
    accept_tail_max_bs=0,
    deferred_commit=None,
    post_fold=False,
):
    result = orig(
        self,
        max_bs=max_bs,
        verify_num_draft_tokens=verify_num_draft_tokens,
        device=device,
        tp_sync=tp_sync,
        commit_ctx=commit_ctx,
        fused_argmax=fused_argmax,
        simulated_correct_len=simulated_correct_len,
        simulate_fold=simulate_fold,
        fused_accept_tail=fused_accept_tail,
        accept_tail_min_bs=accept_tail_min_bs,
        accept_tail_max_bs=accept_tail_max_bs,
        deferred_commit=deferred_commit,
        post_fold=post_fold,
    )
    _register(self)
    return result


@sglang_route(f"{_WORKER}._build_verify_executor", versions=_V100, around=True)
def _build_verify_executor(orig, self, **kwargs):
    """SGLang 1.0's verify executor, built with the worker's epilogue before the target's graphs are captured."""
    executor = orig(self, **kwargs)
    _register(kwargs.get("verify_epilogue"))
    return executor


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
    if not _capturing():
        # the eager run before the captures: the shard buffer is allocated here
        if why is None and state.shards is None:
            _allocate(self, lm_head, buf)
        return sglang()
    rows = hidden_states.shape[0]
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
    import torch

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
        _fill(buf)
        if not state.fused and state.off is None:
            state.off = "the verify graphs' tail is not the static fused accept"
        return orig(self, runner, out, forward_batch, num_tokens)
    state.fusing = buf
    try:
        result = orig(self, runner, out, forward_batch, num_tokens)
    finally:
        taken, state.fusing = state.fusing is None, None
    if not taken:
        raise RuntimeError("aklr: a DSpark static verify graph's tail did not take its row argmax")
    if not state.fused:
        _LOGGER.info("aklr: DSpark verify logits stay on the TP ranks' shards until a step reads them")
    state.fused = True
    state.sizes.add(buf.shape[0])
    return result


@sglang_route(f"{_VERIFY}._row_argmax", versions=_V0523, around=True)
def _row_argmax(orig, logits, fused=False):
    """The tail's argmax of the buffer its graph left to the shards: the best of the ranks' bests."""
    return _tail_argmax(logits) if _takes(logits) else orig(logits, fused=fused)


@sglang_route(f"{_VERIFY}.sampling_argmax", versions=_V100, around=True)
def _sampling_argmax(orig, logits):
    """SGLang 1.0's tail argmax, as ``_row_argmax`` above."""
    return _tail_argmax(logits) if _takes(logits) else orig(logits)


def _takes(logits) -> bool:
    """Whether ``logits`` is the buffer the capturing graph left to the shards."""
    buf = _STATE.fusing
    return (
        buf is not None and logits.data_ptr() == buf.data_ptr() and logits.shape == buf.shape and _capturing()
    )


def _tail_argmax(logits):
    from sglang.srt.runtime_context import get_parallel

    _STATE.fusing = None
    return shard_argmax(
        _STATE.shards[: logits.shape[0]],
        valid=_STATE.valid,
        start=_STATE.start,
        gather=lambda partials: get_parallel().tp_group.all_gather(partials, dim=0),
    )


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
    if folded and not batch.return_logprob:
        return False
    # every row of the graph that ran (the smallest that holds the step's), as its gather would have written
    rows = min((size for size in _STATE.sizes if size >= logits.shape[0]), default=logits.shape[0])
    _fill(_STATE.base[:rows])
    return True


def shard_argmax(shard, *, valid: int, start: int, gather):
    """The row argmax of the logits whose columns ``start .. start + valid`` are ``shard``'s first: each
    block's best ``(value, index)``, ``gather``ed over the ranks (``[rows, 2 * blocks]`` float32 to
    ``[world * rows, 2 * blocks]``, rank-major), then the best of them."""
    import torch
    import triton

    from aklr.plugins.sglang.speculative import _row_argmax_triton as kernels

    rows, width = shard.shape
    assert shard.stride(1) == 1 and 0 <= valid <= width
    # the block count follows the shard's width, which every rank allocates alike, and not ``valid``,
    # which is short on the last rank of a padded vocabulary: the gather below needs one payload shape
    # for the group. A block past ``valid`` reads the kernel's -inf and loses its reduction.
    blocks = max(1, triton.cdiv(width, _BLOCK))
    partials = torch.empty((rows, 2 * blocks), dtype=torch.float32, device=shard.device)
    kernels.partial[(rows, blocks)](
        shard, partials, valid, shard.stride(0), start, blocks, _BLOCK, num_warps=4
    )
    gathered = gather(partials)
    world = gathered.shape[0] // rows
    out = torch.empty(rows, dtype=torch.int64, device=shard.device)
    kernels.finish[(rows,)](
        gathered, out, rows, blocks, world * blocks, triton.next_power_of_2(world * blocks), num_warps=1
    )
    return out
