# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The host-side seams between SGLang's decode graph replays, made shorter on ROCm.

At one request a decode step is two graph replays (the DSpark draft, the target verify) and the eager work
between them. On MI355X every packet the forward stream runs between them costs the step a few microseconds
whatever it does (an event record about 4.8 us, a small copy about 4.3 us), so the seams took about 0.1 ms of
a 3.4 ms step. This module drops the packets nothing reads and folds the rest into single launches of
``step_ops.hip``:

- ``_publish_read_done`` records an event for the scheduler's write-after-read barrier after every replay. The
  barrier is off unless the device is CUDA, the memory pool is unified or ``SGLANG_ENABLE_WAR_BARRIER`` is set
  (``is_war_barrier_enabled``), and with it off the scheduler never reads the event: the step records nothing.
- ``copy_to_cpu`` copies the step's token ids and accept lengths to pinned host memory one tensor at a time,
  and every host tensor freed later records an event per stream that copied into it (torch's caching host
  allocator). One launch writes them all into a slot of a ring of pinned buffers this module owns: one packet
  for six. A slot is written again only once nothing outside the ring refers to its tensors.
- ``FutureMap.publish`` records ``publish_ready`` right before ``copy_to_cpu`` records ``copy_done`` on the
  same stream, with only those copies between. The record waits for whoever asks: ``copy_done`` stands in for
  it when it comes first, else it is recorded then (later in the stream: a wait covers more, never less).
- The target verify and draft graphs' metadata copies the step's ``out_cache_loc`` twice (``F.pad`` clones
  it even when nothing pads, then ``copy_`` converts it into the graph's buffer): one launch copies it once.
- ``begin_simulated_step`` (``SGLANG_SIMULATE_ACC_LEN``) fills two scalars: one launch.
- The overlap scheduler pins each step's batch for two steps; the step's ``req_pool_indices`` and ``seq_lens``
  were also ``record_stream``-ed onto the forward stream, and freeing them recorded an event there each. Pinned,
  they are not.
"""

from __future__ import annotations

import functools
import logging
import sys
from pathlib import Path

import torch

from aklr.plugins.sglang.hook import sglang_route

__all__: list[str] = []

_LOGGER = logging.getLogger(__name__)
_HERE = Path(__file__).resolve().parent

_V100 = ("1.0.0",)
_RUNNER = "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner"
_RESULT = "sglang.srt.managers.utils.GenerationBatchResult"
_FUTURE_MAP = "sglang.srt.managers.overlap_utils.FutureMap"
_HIP_BACKEND = "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix"
_VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"


@functools.cache
def _ops():
    """``torch.ops`` of ``step_ops.hip``, built at first use (``None`` off ROCm gfx950 or where it does not build)."""
    if not torch.version.hip or not torch.cuda.is_available():
        return None
    arch = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "gcnArchName", "")
    if arch.split(":")[0] != "gfx950":
        return None
    from aklr.plugins.sglang.monokernels.common.hip_ext import load

    try:
        return load("aklr_step_ops", {"step_ops.hip": (_HERE / "step_ops.hip").read_text()}, "gfx950")
    except RuntimeError:
        _LOGGER.exception("aklr: step_ops.hip did not build, the step seams run SGLang's copies")
        return None


# integer types a copy converts between, as torch's copy_ does (other types copy only to their own)
_INTS = (torch.int16, torch.int32, torch.int64)
_MAX_SEGS = 16


def _copy_seg(dst: torch.Tensor, src: torch.Tensor) -> list[int] | None:
    """``dst.copy_(src)`` as a ``multi_copy`` segment, ``None`` where it takes torch's copy."""
    if dst.numel() != src.numel() or not dst.is_contiguous() or not src.is_contiguous():
        return None
    if dst.dtype != src.dtype and not (dst.dtype in _INTS and src.dtype in _INTS):
        return None
    if dst.dtype.is_complex or dst.element_size() not in (1, 2, 4, 8):
        return None
    return [src.data_ptr(), dst.data_ptr(), dst.numel(), 0, src.element_size(), dst.element_size(), 0, 0]


def _gather_seg(dst: torch.Tensor, src: torch.Tensor, index: torch.Tensor) -> list[int] | None:
    """``dst.copy_(src[index])`` (rows of ``src`` by a 1D ``index``) as a ``multi_copy`` segment."""
    if index.dim() != 1 or index.dtype not in _INTS or not index.is_contiguous() or src.dim() < 1:
        return None
    if not src.is_contiguous() or src.dtype != dst.dtype or dst.shape != (index.shape[0], *src.shape[1:]):
        return None
    seg = _copy_seg(dst, dst)
    if seg is None:
        return None
    row = max(1, src[0].numel()) if src.shape[0] else 1
    seg[0], seg[6], seg[7] = src.data_ptr(), index.data_ptr(), index.element_size() | row << 8
    return seg


def _fill_seg(dst: torch.Tensor, value: int) -> list[int] | None:
    """``dst.fill_(value)`` of an integer tensor as a ``multi_copy`` segment."""
    if dst.dtype not in _INTS or not dst.is_contiguous():
        return None
    return [0, dst.data_ptr(), dst.numel(), int(value), 0, dst.element_size(), 0, 0]


# Copies held back to run in one launch with the next ones: their segments, the tensors they read and write
# (kept alive so no address is reused before the launch) and the stream they were issued on. Whoever issues
# work that may touch them launches them first (``_flush``).
_pend: list[list[int]] = []
_pend_keep: list[torch.Tensor] = []
_pend_stream: list = []


def _hold(segs: list[list[int]], keep: list[torch.Tensor]) -> None:
    if not _pend:
        _pend_stream.append(torch.cuda.current_stream())
    _pend.extend(segs)
    _pend_keep.extend(keep)


def _launch(like: torch.Tensor, segs: list[list[int]]) -> None:
    stream = _pend_stream[0] if _pend_stream else None
    flat = [v for s in segs for v in s]
    if stream is None or stream == torch.cuda.current_stream():
        _ops().multi_copy(like, flat)
    else:
        with torch.cuda.stream(stream):
            _ops().multi_copy(like, flat)


def _flush() -> None:
    if not _pend:
        return
    try:
        _launch(_pend_keep[0], _pend)
    finally:
        _pend.clear()
        _pend_keep.clear()
        _pend_stream.clear()


def _disjoint(segs: list[list[int]]) -> bool:
    """Whether copies and fills (no gathers) may run in one launch: no destination overlaps another
    segment's source or destination, nor its own source but in place."""
    dst = sorted((s[1], s[1] + s[2] * s[5], k) for k, s in enumerate(segs))
    for a, b in zip(dst, dst[1:]):
        if b[0] < a[1]:
            return False
    for k, s in enumerate(segs):
        if s[6]:
            return False
        if not s[4]:
            continue
        lo, hi = s[0], s[0] + s[2] * s[4]
        for d0, d1, j in dst:
            if d0 < hi and lo < d1 and not (j == k and d0 == lo and d1 == hi):
                return False
    return True


def _read_through(seg: list[int], held: dict[int, list[int]]) -> list[int] | None:
    """``seg`` reading what a held segment writes reads that segment's source instead (``None``: it reads
    part of a held destination, or through a narrowing that a direct conversion would not do)."""
    p = held.get(seg[0])
    if p is None:
        return seg
    if p[5] != seg[4] or seg[2] > p[2] or not (p[5] >= p[4] or p[5] >= seg[5]):
        return None
    return [p[0], seg[1], seg[2], p[3], p[4], seg[5], p[6], p[7]]


_war_off = None


def _war_barrier_off() -> bool:
    global _war_off
    if _war_off is None:
        from sglang.srt.managers.utils import is_war_barrier_enabled

        _war_off = not is_war_barrier_enabled()
        if _war_off:
            _LOGGER.warning("aklr: the WAR barrier is off, graph replays record no shared-read-done event")
    return _war_off


@sglang_route(f"{_RUNNER}._publish_read_done", versions=_V100, around=True)
def _publish_read_done(orig, self, in_graph):
    if _war_barrier_off():
        self.model_runner.shared_read_done_event = None
        return None
    return orig(self, in_graph)


class _HostRing:
    """Pinned host slots the step's results are written to by device address, reused round robin. A slot is
    reused only once its tensors are referred to by nothing but the ring (the result was processed and
    dropped); otherwise it gets a new buffer and the old one lives on with whoever holds it."""

    SLOTS = 64
    BYTES = 4096
    ALIGN = 64

    def __init__(self, ops):
        self._ops = ops
        self._bufs: list[torch.Tensor | None] = [None] * self.SLOTS
        self._ptrs = [0] * self.SLOTS
        self._views: list[list[torch.Tensor]] = [[] for _ in range(self.SLOTS)]
        self._uses = [0] * self.SLOTS
        self._pos = 0
        self.renewed = 0

    def _idle(self, k: int) -> bool:
        for view in self._views[k]:
            # the list's, the loop's and getrefcount's argument
            if sys.getrefcount(view) > 3:
                return False
        return torch._C._storage_Use_Count(self._bufs[k].untyped_storage()._cdata) <= self._uses[k]

    def write(self, like: torch.Tensor, tensors: list[torch.Tensor]) -> list[torch.Tensor] | None:
        """Host copies of ``tensors`` (device, contiguous), all written by one launch on the current stream."""
        segs, offsets, off = [], [], 0
        for t in tensors:
            offsets.append(off)
            off += -(-t.numel() * t.element_size() // self.ALIGN) * self.ALIGN
        if off > self.BYTES or len(tensors) > _MAX_SEGS:
            return None
        k = self._pos % self.SLOTS
        self._pos += 1
        if self._bufs[k] is None or not self._idle(k):
            if self._bufs[k] is not None:
                self.renewed += 1
            buf = torch.empty(self.BYTES, dtype=torch.uint8, pin_memory=True)
            self._bufs[k], self._ptrs[k] = buf, self._ops.host_device_ptr(buf)
        buf, base = self._bufs[k], self._ptrs[k]
        views = []
        for t, o in zip(tensors, offsets):
            b = t.element_size()
            segs += [t.data_ptr(), base + o, t.numel(), 0, b, b, 0, 0]
            views.append(buf[o : o + t.numel() * b].view(t.dtype).view(t.shape))
        self._ops.multi_copy(like, segs)
        self._views[k] = list(views)
        # the buffer, its views and the storage object asked
        self._uses[k] = torch._C._storage_Use_Count(buf.untyped_storage()._cdata)
        return views


_ring: list[_HostRing] = []
_RESULT_FIELDS = ("next_token_ids", "accept_lens", "block_accept_lens", "cap_lens")


def _plain_result(result, return_logprob: bool, return_hidden_states: bool) -> bool:
    """Whether ``copy_to_cpu`` copies only the step's ids and lengths."""
    if return_logprob:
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


@sglang_route(f"{_RESULT}.copy_to_cpu", versions=_V100, around=True)
def _copy_to_cpu(orig, self, return_logprob, return_hidden_states=True):
    ids = self.next_token_ids
    if (
        not isinstance(ids, torch.Tensor)
        or not ids.is_cuda
        or not _plain_result(self, return_logprob, return_hidden_states)
    ):
        return orig(self, return_logprob, return_hidden_states)
    names = [n for n in _RESULT_FIELDS if getattr(self, n, None) is not None]
    tensors = [getattr(self, n) for n in names]
    if not all(t.is_cuda and t.is_contiguous() and t.device == ids.device for t in tensors):
        return orig(self, return_logprob, return_hidden_states)
    if not _ring:
        ops = _ops()
        if ops is None:
            return orig(self, return_logprob, return_hidden_states)
        _ring.append(_HostRing(ops))
        _LOGGER.warning("aklr: copy_to_cpu writes the step's %s to pinned host memory in one launch", names)
    views = _ring[0].write(ids, tensors)
    if views is None:
        return orig(self, return_logprob, return_hidden_states)
    stream = torch.cuda.current_stream(ids.device)
    for n, t, v in zip(names, tensors, views):
        # as SGLang's async_d2h: the sources live until the copy that reads them is done
        t.record_stream(stream)
        setattr(self, n, v)
    self.copy_auxiliary_output_to_cpu()
    self.copy_done.record()
    _stand_in(self.copy_done)
    return None


class _DeferredEvent(torch.cuda.Event):
    """``publish_ready``: a record waits for whoever asks. ``copy_done`` recorded after it on the same stream
    stands in for it; otherwise the first wait, query or synchronize records it on its stream then."""

    def record(self, stream=None):
        self._pending = torch.cuda.current_stream() if stream is None else stream
        self._alias = None

    def _settle(self):
        pending = getattr(self, "_pending", None)
        if pending is not None:
            self._pending = None
            super().record(pending)
        return getattr(self, "_alias", None)

    def stand_in(self, event) -> None:
        pending = getattr(self, "_pending", None)
        if pending is not None and pending == torch.cuda.current_stream():
            self._pending, self._alias = None, event

    def wait(self, stream=None):
        alias = self._settle()
        return alias.wait(stream) if alias is not None else super().wait(stream)

    def query(self):
        alias = self._settle()
        return alias.query() if alias is not None else super().query()

    def synchronize(self):
        alias = self._settle()
        return alias.synchronize() if alias is not None else super().synchronize()

    def elapsed_time(self, end_event):
        self._settle()
        return super().elapsed_time(end_event)


_published: list = []


def _stand_in(copy_done) -> None:
    if _published:
        event = _published[0].publish_ready
        if isinstance(event, _DeferredEvent):
            event.stand_in(copy_done)


@sglang_route(f"{_FUTURE_MAP}.publish", versions=_V100, around=True)
def _publish(orig, self, future_indices, new_seq_lens, confidence=None):
    if torch.version.hip and not isinstance(self.publish_ready, _DeferredEvent):
        if self.publish_ready is None and self.spec_algo.is_some() and not self.needs_confidence_relay:
            self.publish_ready = _DeferredEvent()
            _published[:] = [self]
            _LOGGER.warning("aklr: publish_ready is recorded when first waited on, or copy_done stands in")
    return orig(self, future_indices, new_seq_lens, confidence)


def _out_graph_fast(self, forward_batch) -> bool:
    """The replay metadata of a DSpark draft or target verify graph in one launch: the step's ids and
    ``out_cache_loc`` (already the graph's token count) straight into the buffers the graph reads."""
    backend = sys.modules[_HIP_BACKEND]
    if not forward_batch.forward_mode.is_target_verify():
        return False
    bs = forward_batch.batch_size
    chosen = self.cuda_graph_metadata_of_bucket_and_bs[backend._GraphBucket.TARGET_VERIFY].get(bs)
    if self._uses_dspark_draft_window():
        if type(chosen) is not backend.DSV4RawDSparkDraftMetadata:
            return False
        if chosen.block_size != self.target_verify_num_draft_tokens:
            return False
    elif type(chosen) is not backend.DSV4RawVerifyMetadata or forward_batch.ragged_verify_layout is not None:
        return False
    out_cache_loc = forward_batch.out_cache_loc
    if out_cache_loc is None or out_cache_loc.dim() != 1:
        return False
    if out_cache_loc.numel() != self.target_verify_num_draft_tokens * bs:
        return False
    seq_lens_cpu = forward_batch.seq_lens_cpu
    if seq_lens_cpu is not None:
        assert seq_lens_cpu[:bs].max().item() <= self.MAX_SEQ_LEN_FOR_CAPTURE
    segs = []
    for dst, src in (
        (chosen.req_pool_indices, forward_batch.req_pool_indices[:bs]),
        (chosen.seq_lens, forward_batch.seq_lens[:bs]),
        (chosen.out_cache_loc, out_cache_loc),
    ):
        if dst.data_ptr() == src.data_ptr() and dst.dtype == src.dtype and dst.shape == src.shape:
            continue
        seg = _copy_seg(dst, src)
        if seg is None:
            return False
        segs.append(seg)
    if (segs or _pend) and _ops() is None:
        return False
    if _pend:
        # the replay inputs ``load_batch`` copied into the graph's buffers, which these read
        held = {s[1]: s for s in _pend}
        merged = [_read_through(s, held) for s in segs]
        if None not in merged and len(_pend) + len(merged) <= _MAX_SEGS and _disjoint(_pend + merged):
            _pend.extend(merged)
            segs = []
        _flush()
    if segs:
        _launch(out_cache_loc, segs)
    if type(chosen) is backend.DSV4RawVerifyMetadata:
        chosen.extend_seq_lens = None
    self.forward_metadata = chosen
    self._refresh_fp4_prefill_workspace(forward_batch)
    return True


@sglang_route(
    f"{_HIP_BACKEND}.DeepseekV4HipRadixBackend.init_forward_metadata_out_graph", versions=_V100, around=True
)
def _init_forward_metadata_out_graph(orig, self, forward_batch, in_capture=False):
    if in_capture or not _out_graph_fast(self, forward_batch):
        _flush()
        return orig(self, forward_batch, in_capture)
    return None


_REGISTRY = "sglang.srt.model_executor.cuda_graph_buffer_registry"
_fill_held = [False]


@sglang_route(f"{_REGISTRY}._grouped_foreach_copy_", versions=_V100, around=True)
def _grouped_foreach_copy(orig, dsts, srcs):
    """A replay's input copies into the graph's buffers, held for the replay metadata copies that read them
    (``_out_graph_fast``) while ``load_batch`` holds them."""
    if not _fill_held[0] or _pend or not dsts or len(dsts) > _MAX_SEGS - 3:
        return orig(dsts, srcs)
    segs = []
    for dst, src in zip(dsts, srcs):
        if not dst.is_cuda or not src.is_cuda or dst.device != src.device:
            return orig(dsts, srcs)
        seg = _copy_seg(dst, src)
        if seg is None:
            return orig(dsts, srcs)
        segs.append(seg)
    if not _disjoint(segs):
        return orig(dsts, srcs)
    _hold(segs, [*dsts, *srcs])
    return None


@functools.cache
def _holds_fill(runner) -> bool:
    """Whether nothing ``load_batch`` runs between its input copies and the replay metadata prep reads the
    graph's buffers: the runner's attention backend DeepseekV4HipRadixBackend (whose metadata prep runs the held
    copies first, ``_init_forward_metadata_out_graph``); no metadata glue graph, two-batch overlap, LoRA,
    HiSparse or Mamba checkpoints."""
    if not torch.version.hip or _ops() is None:
        return False
    hip = getattr(sys.modules.get(_HIP_BACKEND), "DeepseekV4HipRadixBackend", None)
    backend = getattr(runner, "attn_backend", None)
    ok = (
        hip is not None
        and isinstance(backend, hip)
        and type(backend).init_forward_metadata_out_graph is hip.init_forward_metadata_out_graph
        and getattr(runner, "_metadata_glue", 1) is None
        and getattr(runner, "enable_two_batch_overlap", True) is False
        and getattr(runner.model_runner, "lora_manager", 1) is None
        and getattr(runner.model_runner, "hisparse_coordinator", 1) is None
        and getattr(runner, "_verify_checkpoint_ids", 1) is None
    )
    if ok:
        _LOGGER.warning("aklr: a replay's input copies and its metadata copies run in one launch")
    return ok


@sglang_route(f"{_RUNNER}.load_batch", versions=_V100, around=True)
def _load_batch(orig, self, forward_batch, pp_proxy_tensors=None):
    if pp_proxy_tensors is not None or forward_batch.input_embeds is not None or not _holds_fill(self):
        return orig(self, forward_batch, pp_proxy_tensors)
    _flush()
    _fill_held[0] = True
    try:
        return orig(self, forward_batch, pp_proxy_tensors)
    finally:
        _fill_held[0] = False
        _flush()


@sglang_route(f"{_VERIFY}.TargetVerifyExecutor.begin_simulated_step", versions=_V100, around=True)
def _begin_simulated_step(orig, self):
    if self._simulated_correct_len is None or _ops() is None:
        return orig(self)
    verify = sys.modules[_VERIFY]
    rng = self._simulated_acc_len_rng
    simulated_acc_len = verify.sample_simulated_acc_len(
        self._simulate_acc_len, verify.SIMULATE_ACC_METHOD, self.gamma + 1, generator=rng
    )
    self._simulated_bonus_seed = int(torch.randint(0, 2**31, (1,), generator=rng))
    segs = _fill_seg(self._simulated_correct_len, simulated_acc_len - 1)
    if segs is not None and self.verify_epilogue is not None:
        seed = _fill_seg(self.verify_epilogue.sim_seed_buf, self._simulated_bonus_seed)
        segs = None if seed is None else segs + seed
    if segs is None:
        self._simulated_correct_len.fill_(simulated_acc_len - 1)
        if self.verify_epilogue is not None:
            self.verify_epilogue.sim_seed_buf.fill_(self._simulated_bonus_seed)
        return None
    _ops().multi_copy(self._simulated_correct_len, segs)
    return None


_SCHEDULER = "sglang.srt.managers.scheduler.Scheduler"
_WORKER = "sglang.srt.speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2"

# record_stream calls taken over: (tensor, whether it waits for the step's pin)
_taken: list[tuple[torch.Tensor, bool]] = []
_deferred: list[tuple[torch.Tensor, torch.cuda.Stream]] = []
_pinned_ids: set[int] = set()
_record_stream = []


def _take_record_stream(tensor, stream):
    for i, (t, defer) in enumerate(_taken):
        if t is tensor:
            del _taken[i]
            if defer:
                _deferred.append((tensor, stream))
            elif id(tensor) not in _pinned_ids:
                _record_stream[0](tensor, stream)
            return None
    return _record_stream[0](tensor, stream)


def _take(tensor, defer: bool) -> bool:
    if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda or not torch.version.hip:
        return False
    if not _record_stream:
        _record_stream.append(torch.Tensor.record_stream)
        torch.Tensor.record_stream = _take_record_stream
    _taken.append((tensor, defer))
    return True


def _untake(tensor) -> None:
    _taken[:] = [(t, d) for t, d in _taken if t is not tensor]


def _flush_deferred() -> None:
    for tensor, stream in _deferred:
        if id(tensor) not in _pinned_ids:
            _record_stream[0](tensor, stream)
    _deferred.clear()


@sglang_route(f"{_SCHEDULER}.record_batch_in_overlap", versions=_V100, around=True)
def _record_batch_in_overlap(orig, self, batch):
    """The overlap scheduler keeps every field of the step's batch alive for two steps, and the step after
    it waits for the step's results: by then the forward stream is done with them. A field's
    ``record_stream`` onto the forward stream only makes freeing it record an event there."""
    _flush()
    out = orig(self, batch)
    pinned = self.batch_record_buf[self.batch_record_ct]
    _pinned_ids.clear()
    if pinned is not None:
        _pinned_ids.update(id(v) for v in pinned[1] if isinstance(v, torch.Tensor))
    _flush_deferred()
    return out


_OVERLAP = "sglang.srt.managers.overlap_utils"


def _plain_resolve(future_map, batch) -> bool:
    """Whether the step's inputs resolve through SGLang's ``resolve_forward_inputs`` to the spec extras'
    gather of the bonus tokens only."""
    overlap = sys.modules[_OVERLAP]
    scheduler = sys.modules.get("sglang.srt.managers.scheduler")
    return (
        not overlap._DEBUG_ASSERT
        and scheduler is not None
        and scheduler.Scheduler.resolve_forward_inputs is overlap.resolve_forward_inputs
        and batch.enable_overlap
        and not batch.spec_algorithm.is_none()
        and batch.prefill_input_ids_cpu is None
        and not future_map.spec_algo.is_ngram()
        and not future_map.need_topk
        and not future_map.need_hidden_states
    )


@sglang_route(f"{_FUTURE_MAP}.resolve_seq_lens_cpu", versions=_V100, around=True)
def _resolve_seq_lens_cpu(orig, self, batch, stream_ordered=False):
    """The GPU-only gather of the step's sequence lengths, held for the bonus tokens' (``_resolve_spec_extras``
    runs next): one launch for both."""
    fi = getattr(batch.spec_info, "future_indices", None)
    if (
        not stream_ordered
        or self.needs_cpu_seq_lens
        or _pend
        or fi is None
        or not fi.is_cuda
        or fi.shape[0] == 0
        or _ops() is None
        or not _plain_resolve(self, batch)
    ):
        return orig(self, batch, stream_ordered)
    buf = self.new_seq_lens_buf
    seq_lens = torch.empty((fi.shape[0], *buf.shape[1:]), dtype=buf.dtype, device=buf.device)
    seg = _gather_seg(seq_lens, buf, fi)
    if seg is None:
        return orig(self, batch, stream_ordered)
    if self.publish_ready is not None:
        self._publish_fresh = False
    batch.seq_lens = seq_lens
    batch.seq_lens_cpu = None
    batch.seq_lens_sum = None
    _hold([seg], [seq_lens, buf, fi])
    return None


@sglang_route(f"{_FUTURE_MAP}.flush_deferred_relay", versions=_V100, around=True)
def _flush_deferred_relay(orig, self):
    if self._deferred_relay is not None:
        _flush()
    return orig(self)


def _bonus_tokens(future_map, batch) -> bool:
    """``_resolve_spec_extras`` for a draft input that takes only its bonus tokens, with the held gather."""
    draft_input = batch.spec_info
    indices = getattr(draft_input, "future_indices", None)
    if (
        indices is None
        or not indices.is_cuda
        or indices.shape[0] == 0
        or getattr(draft_input, "future_dsa_topk_indices_available", True)
        or future_map.takes_deferred_relay(batch)
        or not _plain_resolve(future_map, batch)
    ):
        return False
    future_map.flush_deferred_relay()
    buf = future_map.output_tokens_buf
    bonus = torch.empty((indices.shape[0], *buf.shape[1:]), dtype=buf.dtype, device=buf.device)
    seg = _gather_seg(bonus, buf, indices)
    if seg is None:
        return False
    _take(indices, True)
    indices.record_stream(torch.cuda.current_stream())
    _hold([seg], [bonus, buf, indices])
    draft_input.bonus_tokens = bonus
    draft_input.dsa_topk_indices = None
    _flush()
    return True


@sglang_route(f"{_FUTURE_MAP}._resolve_spec_extras", versions=_V100, around=True)
def _resolve_spec_extras(orig, self, batch):
    if _deferred:
        _pinned_ids.clear()
        _flush_deferred()
    if _pend and _bonus_tokens(self, batch):
        return None
    _flush()
    indices = getattr(batch.spec_info, "future_indices", None)
    if not _take(indices, True):
        return orig(self, batch)
    try:
        return orig(self, batch)
    finally:
        _untake(indices)


@sglang_route(f"{_WORKER}._forward_decode", versions=_V100, around=True)
def _forward_decode(orig, self, batch, *args, **kwargs):
    _flush()
    seq_lens = batch.seq_lens
    if id(seq_lens) not in _pinned_ids or not _take(seq_lens, False):
        return orig(self, batch, *args, **kwargs)
    try:
        return orig(self, batch, *args, **kwargs)
    finally:
        _untake(seq_lens)
