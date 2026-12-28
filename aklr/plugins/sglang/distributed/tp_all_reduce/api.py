# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The all-reduce's api, and its route from SGLang 1.0.0's group coordinator.

A DeepSeek-V4.1-Flash prefill step at TP4 all-reduces 41 sums of [16384, 5120] bf16 rows (each layer's attention
output projection and MoE, and the embedding). SGLang hands them to its quick all-reduce at its INT6 regime
(``GroupCoordinator.all_reduce`` -> ``outplace_all_reduce`` -> ``_all_reduce_out_place(input_, "qr")`` ->
``QuickAllReduce.quick_all_reduce``), about 0.9 ms each, half the links' rate, overlapping nothing. Its decode step
(a DSpark verify of 48 requests: [288, 5120]) all-reduces the same 81 sums a step through the same function to aiter's
custom all-reduce (``_all_reduce_out_place(input_, "ca")`` -> ``CustomAllreduce.custom_all_reduce``, the two-stage
kernel), bf16 as it is, inside the decode CUDA graph: about 33 us each, 60% of the links' rate.

The route takes ``_all_reduce_out_place`` where SGLang resolved the call (``"auto"`` resolving as SGLang does) to its
quick all-reduce (``"qr"``) at a quantized regime with its fp16 cast (SGLang's default), as ``codec`` the regime, or to
aiter's custom all-reduce (``"ca"``; not SGLang's own, its deterministic one), as ``codec`` ``bf16``; in a process
that built DeepSeek-V4.1-Flash, on rows of at least two dimensions, contiguous; it hands them to ``tp_all_reduce`` as
[rows, width] at that codec and returns its sum in the input's shape. Every other call, any group's or model's, is
SGLang's. Every decision reads what every rank of the group has alike (the method SGLang resolved from the call's size,
the shapes, the regime, the model, the capture state, the group's verdicts), so the ranks take the same path.

Inside a graph capture the route takes only the custom all-reduce's calls (the quick all-reduce's stay SGLang's there),
and of those only a width the group agreed on outside a capture: SGLang's warm-up runs of each graph, eager, call it
first, and the op's dispatcher serves no Point inside a capture that never ran outside one. A width first called inside
a capture stays SGLang's (``not_warmed``), with no agreement: that is a collective over the CPU group and may set up a
kernel group. A capture does not vote (``failstop``) either: a replay runs no host code, so a wait that gave up in one is
seen at the group's next served call outside a graph, the words being sticky.

The op's kernel waits inside itself on every other rank of the group, so every rank must take the dispatcher's
verdict alike: at a width's first call, every rank's at the same point, the group agrees on its ranks' verdicts
over its CPU group, and the serving kernel's group is set up through its package's ``runtime.setup(cpu_group,
rank, world, device)`` (once a package, group and device; None where it cannot be; a runtime keeps one group a device,
so a later group is served only where it has the same ranks in the same order), its waits given up no sooner
than ``WAIT_SECONDS``, its ``health[0]`` voted on after every call (``failstop``). A width any rank declines, or
whose kernel group any rank cannot set up, stays SGLang's. ``AKLR_DISABLE=tp_all_reduce@1.0`` turns the route off.
While exporting (``AKLR_EXPORT``) the agreement's probe is the call's own rows and every later call of a declined
width is still asked, so the export counts every call the route takes."""

from __future__ import annotations

import importlib
import logging

import torch
import torch.distributed as dist

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.distributed.tp_all_reduce import failstop
from aklr.plugins.sglang.distributed.tp_all_reduce.contract import TP_ALL_REDUCE
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.deepseek_v41.api import serves_flash

__all__ = ["WAIT_SECONDS", "forget", "tp_all_reduce"]

_LOGGER = logging.getLogger(__name__)
# an in-kernel wait gives up after this long: a prefill rank can be late by more than a kernel's own default
WAIT_SECONDS = 600
# SGLang's quick-reduce regimes the contract states, as its codecs
_CODECS = {"INT8": "int8", "INT6": "int6", "INT4": "int4"}
# the bytes the dispatcher takes an operand's address on, alike on every rank
_ALIGN = 16
# the rows a call may have
_ROWS = TP_ALL_REDUCE.axes["n_tokens"]
# the group's verdict on rows of a width: the kernel's group state by (group, device, width, dtype, codec), or None
_AGREED: dict[tuple, object | None] = {}
# kernel groups by (group, device, the kernel's package), None where it could not be set up
_GROUPS: dict[tuple, object | None] = {}
# the global ranks of the kernel group a package's runtime holds, by (device, package): it keeps one a device
_HELD: dict[tuple, tuple[int, ...]] = {}
_SEEN: set[tuple] = set()


@api(TP_ALL_REDUCE)
def tp_all_reduce(inp, tp_size=4, codec="int6", out=None): ...


def forget() -> None:
    """Forget every width's verdict, every kernel group set up and watched (a test's fresh process)."""
    _AGREED.clear()
    _GROUPS.clear()
    _HELD.clear()
    _SEEN.clear()
    failstop.WATCHES.clear()


def _capturing() -> bool:
    """Whether the current stream is capturing a graph."""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _codec(group, method: str | None) -> str | None:
    """The contract's codec of the group's all-reduce ``method``: ``bf16`` for aiter's custom all-reduce, the quick
    all-reduce's regime; None for another method, SGLang's own custom all-reduce, a regime or cast it does not
    state."""
    if method == "ca":
        ca = getattr(group, "ca_comm", None)
        if ca is None or ca.disabled or not type(ca).__module__.startswith("aiter."):
            return None
        return "bf16"
    if method != "qr":
        return None
    qr = getattr(group, "qr_comm", None)
    if qr is None or qr.disabled or not qr.use_fp16_kernels:
        return None
    return _CODECS.get(qr.qr_quant_level.name)


def _aligned(x: torch.Tensor) -> torch.Tensor:
    """``x`` where the dispatcher takes its address, else a copy, which the allocator aligns."""
    return x.clone() if x.data_ptr() % _ALIGN else x


def _gathered(group, value) -> list:
    """Every rank's ``value`` over the group's CPU group, in rank order; this rank's alone without one."""
    if group.cpu_group is None:
        return [value]
    values = [None] * group.world_size
    dist.all_gather_object(values, value, group=group.cpu_group)
    return values


def _kernel_group(group, x: torch.Tensor, codec: str):
    """The kernel group serving ``x``'s width at ``codec`` on every rank, or None; asked once a width, every rank
    at the same call. The probe is one row (the op's rows are any size), the call's own while exporting."""
    key = (group.unique_name, x.device, x.shape[1], x.dtype, codec)
    if key not in _AGREED:
        _AGREED[key] = _agree(group, _aligned(x if env.AKLR_EXPORT else x[:1]), codec)
    return _AGREED[key]


def _agree(group, probe: torch.Tensor, codec: str):
    """``_kernel_group``'s verdict: the ranks' dispatchers' verdicts and kernels agreed, then the kernel's group
    set up on every rank."""
    served = tp_all_reduce.serving(probe, tp_size=group.world_size, codec=codec)
    if isinstance(served, FallbackReason):
        why, package = served.value, None
    else:
        why, package = "", served.misc["module_name"].rpartition(".")[0]
        if _HELD.get((probe.device, package), tuple(group.ranks)) != tuple(group.ranks):
            why = "the kernel's runtime holds a group of other ranks on this device"
    verdicts = _gathered(group, (why, package))
    why = next((w for w, _ in verdicts if w), "")
    if not why and len({p for _, p in verdicts}) != 1:
        why = "the ranks' dispatchers serve it with different kernels"
    kernel = None
    if not why:
        kernel = _set_up(group, probe.device, package)
        if not all(_gathered(group, kernel is not None)):
            why, kernel = "a rank's kernel group could not be set up", None
    width = probe.shape[1]
    if kernel is None:
        _LOGGER.warning("aklr tp_all_reduce: %s rows of %s stay SGLang's (%s)", codec, width, why)
    else:
        _LOGGER.warning(
            "aklr tp_all_reduce: %s rows of %s on %s by %s", codec, width, group.unique_name, package
        )
    return kernel


def _set_up(group, device: torch.device, package: str):
    """The kernel package's group over SGLang's group on ``device``, set up and watched once."""
    key = (group.unique_name, device, package)
    if key not in _GROUPS:
        runtime = importlib.import_module(f"{package}.runtime")
        kernel = runtime.setup(group.cpu_group, group.rank_in_group, group.world_size, device)
        if kernel is not None:
            _HELD[device, package] = tuple(group.ranks)
            kernel.wait_seconds = max(kernel.wait_seconds, WAIT_SECONDS)
            failstop.watch(kernel, group.unique_name, device)
        _GROUPS[key] = kernel
    return _GROUPS[key]


@sglang_route(
    "sglang.srt.distributed.parallel_state.GroupCoordinator._all_reduce_out_place", versions=("1.0.0",)
)
def _all_reduce_out_place(self, input_, outplace_all_reduce_method):
    """The group's quick or custom all-reduce of DeepSeek-V4.1-Flash's rows through ``tp_all_reduce`` at the group's
    codec, a new tensor of the input's shape; every other call is SGLang's."""
    method = outplace_all_reduce_method
    if method == "auto":
        method = self._resolve_outplace_all_reduce_method(input_)
    codec = _codec(self, method)
    capturing = _capturing()
    if (
        codec is None
        or input_.dim() < 2
        or not input_.is_contiguous()
        or not serves_flash()
        or (capturing and codec != "bf16")
    ):
        return FallbackReason.OUT_OF_CONTRACT
    if TP_ALL_REDUCE.contract_id in env.disabled_contracts():
        return FallbackReason.DISABLED
    x = input_.view(-1, input_.shape[-1])
    if not _ROWS.lo <= x.shape[0] <= _ROWS.hi:
        # the agreement is a width's, whatever its rows: a count the contract does not take is no rank's
        return FallbackReason.OUT_OF_CONTRACT
    # the width's first call is the agreement's probe: while exporting, its own rows
    first = (self.unique_name, x.device, x.shape[1], x.dtype, codec) not in _AGREED
    if first and capturing:
        # no agreement inside a capture: SGLang's eager warm-up of the graph makes it
        return FallbackReason.NOT_WARMED
    if _kernel_group(self, x, codec) is None:
        if env.AKLR_EXPORT and not first:
            # a width the group declined: the dispatcher still sees the call, so the export counts it
            tp_all_reduce.serving(x, tp_size=self.world_size, codec=codec)
        return FallbackReason.NO_WORKLOAD
    x = _aligned(x)
    out = tp_all_reduce(x, tp_size=self.world_size, codec=codec)
    if isinstance(out, FallbackReason):
        # the other ranks have launched it and wait in it for this one
        raise RuntimeError(
            f"aklr tp_all_reduce: this rank's dispatcher declines ({out.value}) the {codec} all-reduce every rank of "
            f"{self.unique_name} agreed to serve ({TP_ALL_REDUCE.contract_id} in AKLR_DISABLE runs SGLang's)"
        )
    if not capturing:
        failstop.check(self.unique_name, x.device, self.cpu_group)
    if (rows := x.shape[0]) not in _SEEN:
        _SEEN.add(rows)
        _LOGGER.info("aklr tp_all_reduce: %s rows of %s, %s", rows, x.shape[1], codec)
    return out.view(input_.shape)
