# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the route of an op that vLLM's TP ranks call together needs, whatever the model.

Such an op's kernel waits inside itself on every other rank of the TP group, so a rank that serves a call while
another declines it leaves the first spinning until its wait gives up. A route therefore decides only from what is the
same on every rank, and from verdicts the ranks agree on over the TP group's CPU group: the dispatcher's
(``agreed``), the peer memory's setup (``group``), a first call's check against vLLM's own code (``all_ranks`` of
``agrees``). What the dispatcher reads that a rank has alone, its operands' addresses, is made alike first
(``aligned``).

What a first call's check sees is the call's own rows. In a server the first eager call of a captured row count is
vLLM's capture warm-up, whose rows are all the same token at the same position: the check then covers a row's
arithmetic and the sum over the ranks on the model's weights, and cannot see rows that changed places. The op's
bench, on rows drawn apart, is what covers that.

The kernel keeps its group's state in its own sources (their ``runtime.py``); ``group`` sets it up through the
module of the kernel the dispatcher serves the call with, and ``watch`` checks its FAILED word after every step: a
rank whose in-kernel wait gives up fails the whole group, and the step's check stops vLLM before that step's output
leaves it."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.runtime.dispatch import FallbackReason

__all__ = [
    "after_step",
    "agreed",
    "agrees",
    "aligned",
    "all_ranks",
    "forget",
    "group",
    "layout",
    "row_sqnr",
    "served",
    "watch",
]

# the dispatcher declines an operand whose address is not a multiple of this (its fast key's MIN_PTR_ALIGN_BYTES)
ALIGN = 16
# the watch of each group set up in this process
_WATCHES: list[_FailStop] = []


def all_ranks(ok: bool, cpu_group) -> bool:
    """Whether every rank of ``cpu_group`` (None: this rank alone) passed ``ok``; every rank calls it at the same
    point."""
    if cpu_group is None:
        return ok
    flags = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(flags, ok, group=cpu_group)
    return all(flags)


def agrees(ours: torch.Tensor, theirs: torch.Tensor) -> bool:
    """Whether a kernel's bf16 out is vLLM's within bf16 roundings: 2**-7 of each value plus 2**-5 of its row's rms
    (a missing or doubled reduction is off by whole rows); never where either is not finite. In float64, whose
    squares of bf16 values do not overflow."""
    if not (ours.isfinite().all() and theirs.isfinite().all()):
        return False
    ours, theirs = ours.double(), theirs.double()
    rms = theirs.square().mean(-1, keepdim=True).sqrt()
    bound = 2.0**-7 * theirs.abs() + 2.0**-5 * rms
    return bool(((ours - theirs).abs() <= bound).all())


def row_sqnr(ours: torch.Tensor, theirs: torch.Tensor) -> list[float]:
    """Each row's SQNR of ``ours`` against ``theirs``, in dB, to one decimal: inf for a row that is theirs bit
    for bit (a row of zeros among a step's rows is zeros on both sides), -inf where a value of the row is not
    finite on either side. In float64, whose sums of squares of bf16 values do not overflow."""
    finite = (torch.isfinite(ours) & torch.isfinite(theirs)).all(-1)
    ours, theirs = ours.double(), theirs.double()
    signal = theirs.square().sum(-1)
    noise = (ours - theirs).square().sum(-1)
    db = 10.0 * torch.log10(signal.clamp_min(1e-300) / noise.clamp_min(1e-300))
    db = torch.where(noise == 0, float("inf"), db)
    db = torch.where(finite, db, float("-inf"))
    return [round(float(x), 1) for x in db]


def layout(*tensors: torch.Tensor) -> tuple:
    """The shape, strides and dtype of each of ``tensors``: with a call's device and scalars, the key of the verdicts
    (``agreed``) and checks a route keeps for the call's Point."""
    return tuple((tuple(t.shape), t.stride(), t.dtype) for t in tensors)


def aligned(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The operands at addresses the dispatcher takes on every rank: each on its alignment, else a copy (aligned, as
    every allocation)."""
    return tuple(t if t.data_ptr() % ALIGN == 0 else t.clone() for t in tensors)


def micro_batched() -> bool:
    """Whether the step runs as micro-batches (dual-batch overlap or vLLM's ubatching), as on every rank: two calls of
    an op may then be in flight at once, where its group's state takes one at a time."""
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available
    except ImportError:
        return False
    return is_forward_context_available() and get_forward_context().ubatch_slices is not None


def agreed(
    op: Any, args: tuple, kwargs: dict, key: tuple, cpu_group, verdicts: dict
) -> tuple[FallbackReason | None, str | None]:
    """``op``'s dispatcher's verdict on the call, the same on every rank of ``cpu_group``: (None, the package of the
    kernel it serves the call with) where every rank's serves it, else (the reason of the first rank, in rank order,
    whose declines it, None). Agreed at a key's first call, which every rank reaches at the same point, and kept in
    ``verdicts`` for the key's later calls (their operands as alike, ``aligned``), but for NOT_WARMED: a Point warms
    at its first eager call."""
    if key in verdicts:
        return verdicts[key]
    serving = op.serving(*args, **kwargs)
    local = serving.value if isinstance(serving, FallbackReason) else None
    reasons = [local]
    if cpu_group is not None:
        reasons = [None] * dist.get_world_size(cpu_group)
        dist.all_gather_object(reasons, local, group=cpu_group)
    verdict = next((FallbackReason(r) for r in reasons if r is not None), None)
    # the kernel's module (aklr's Python builders' metadata): its package holds the kernel's other sources
    package = None if verdict is not None else serving.misc["module_name"].rpartition(".")[0]
    if verdict is not FallbackReason.NOT_WARMED:
        verdicts[key] = (verdict, package)
    return verdict, package


def served(op: Any, args: tuple, kwargs: dict, what: str, contract_id: str) -> torch.Tensor:
    """``op``'s out on a call every rank's dispatcher agreed to serve: this rank declining it now would leave the
    others waiting in the kernel, so it raises instead."""
    out = op(*args, **kwargs)
    if isinstance(out, FallbackReason):
        raise RuntimeError(
            f"aklr {what}: this rank's dispatcher declines ({out.value}) a call every TP rank's agreed to serve; "
            f"the other ranks have launched it (AKLR_DISABLE={contract_id} runs vLLM's own code)"
        )
    return out


def group(device: torch.device, package: str, groups: dict, what: str, contract_id: str):
    """The group state on ``device`` of the kernel in ``package``, set up through that kernel's runtime over vLLM's TP
    group by the first call that gets here (every rank's, outside a capture), its fail-stop watched after every step;
    None where the ranks agreed it cannot be. Kept in ``groups``."""
    key = (device, package)
    if key not in groups:
        from vllm.distributed import get_tp_group

        runtime = importlib.import_module(f"{package}.runtime")
        tp = get_tp_group()
        state = runtime.setup(tp.cpu_group, tp.rank_in_group, tp.world_size, device)
        if state is not None:
            watch(state, what, contract_id)
        groups[key] = state
    return groups[key]


def forget(groups: dict) -> None:
    """Forget the groups ``group`` kept in ``groups``, here and in their kernels' runtimes (the device's group, the
    cached one over torch.distributed's default group, and the cache of the barrier after a build's first launch,
    whose key is the group), and stop watching them: the next call sets its group up anew, with new peer mappings
    and a clear FAILED word, and nothing keeps the forgotten group's scratch, counters and health words on the
    device. For a model reloaded in the process and for tests, never under a running step; a forgotten group's peer
    memory is left allocated, as a peer may still map it."""
    states = [state for state in groups.values() if state is not None]
    _WATCHES[:] = [w for w in _WATCHES if not any(w.group is state for state in states)]
    for (device, package), state in groups.items():
        if state is None:
            continue
        runtime = importlib.import_module(f"{package}.runtime")
        # a runtime that keeps neither (a stand-in's) has nothing of the group to drop
        kept = getattr(runtime, "GROUPS", {})
        if kept.get(device) is state:
            del kept[device]
        if hasattr(runtime, "default_group"):
            runtime.default_group.cache_clear()
        # a runtime whose kernel's first launch has no barrier has no such cache
        compiled = getattr(runtime, "every_rank_compiled", None)
        if compiled is not None:
            compiled.cache_clear()
    groups.clear()


def watch(group: Any, what: str, contract_id: str) -> None:
    """Check ``group``'s FAILED word after every step from now on (``after_step`` among the plugin's step watches);
    ``what`` names the op where the check raises."""
    from aklr.plugins import vllm as plugin

    _WATCHES.append(_FailStop(group, what, contract_id))
    if after_step not in plugin.AFTER_STEP:
        plugin.AFTER_STEP.append(after_step)


def after_step() -> Callable[[], None] | None:
    """The fail-stop watch of every group of this process, the vLLM plugin's step watch: once a step, on every rank,
    after the step's launches. Its check, run before the step's output leaves the worker, raises once a group's
    FAILED word was set in that step or before; None inside a graph capture (no host call there) or without a
    group."""
    checks = [check for check in (w.after_step() for w in list(_WATCHES)) if check is not None]
    if not checks:
        return None

    def check() -> None:
        for one in checks:
            one()

    return check


class _FailStop:
    """A step's verdict: this rank's group FAILED word as the step's launches left it, copied to a pinned slot on a
    stream of its own once the step's launches are done (the step's next kernels do not wait for the copy, nor does
    the host: no collective, no device read). Its check waits for that copy alone, in vLLM's output thread, and
    raises where the word is set. A slot is reused RING steps on, long after vLLM has read the step's output. The
    word is sticky, so a copy never reads it clearer than the step left it."""

    RING = 64

    def __init__(self, group: Any, what: str, contract_id: str) -> None:
        self.group, self.what, self.contract_id = group, what, contract_id
        self.hip, self.word, device = group.hip, group.failed_word, group.peer_table.device
        cuda = device.type == "cuda"
        self.host = torch.zeros(self.RING, dtype=torch.int32, pin_memory=cuda)
        self.stream = torch.cuda.Stream(device) if cuda else None
        # each slot's events: the step's launches done (on the step's stream), its copy landed
        self.ready = [torch.cuda.Event() for _ in range(self.RING)] if cuda else None
        self.copied = [torch.cuda.Event(blocking=True) for _ in range(self.RING)] if cuda else None
        self.steps = 0

    def after_step(self) -> Callable[[], None] | None:
        if torch.cuda.is_current_stream_capturing():
            return None
        slot = self.steps % self.RING
        self.steps += 1
        host, copied = self.host[slot : slot + 1], None
        if self.stream is None:
            self.hip.copy_word(host, self.word, None)
        else:
            self.ready[slot].record(torch.cuda.current_stream(self.stream.device))
            self.stream.wait_event(self.ready[slot])
            self.hip.copy_word(host, self.word, self.stream.cuda_stream)
            copied = self.copied[slot]
            copied.record(self.stream)

        def check() -> None:
            if copied is not None:
                copied.synchronize()
            if host.item():
                raise RuntimeError(
                    f"{self.what}: a TP rank gave up an in-kernel wait in this step or before (each rank's group "
                    f"health records its own); stopping (AKLR_DISABLE={self.contract_id} runs vLLM's own code)"
                )

        return check
