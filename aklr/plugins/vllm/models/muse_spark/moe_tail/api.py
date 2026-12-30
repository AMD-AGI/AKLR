# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE tail's api and its vLLM routes.

vLLM runs the tail in three places: the finalize inside ``vllm::moe_forward`` (``MuseSparkTopKWeightAndReduce.apply``),
the all-reduce in ``MoERunner._maybe_reduce_final_output`` and the unpooler in ``MuseSparkMoE.forward``. Three routes
make them one op call:

- ``_forward`` (``MuseSparkMoE.forward``) is the scope: it asks the MoE block op first (``moe_block.block``), which
  runs the whole MoE as one launch where it serves the step and otherwise declines before anything is launched;
  for a step the block declines and the op may serve it opens a context and runs
  vLLM's own forward up to the experts, so the router, the pooler and the experts run as they do without this op
  (or, where the front op serves the step, ``moe_front.front`` in place of the router and the pooler);
- ``_finalize`` and ``_all_reduce``, inside an open context, launch nothing: the first keeps the routes' outputs, the
  router weights and the norm for the scope and returns vLLM's output buffer unwritten, the second hands that buffer
  on without a collective;
- the scope then calls the op on what ``_finalize`` kept and the unpooler's weight, and returns the op's out in
  place of the unpooler's.

Outside a context the inner routes go back to vLLM, so no other model's and no unserved step's finalize or all-reduce
changes. Whether a step is served is decided where the op's operands exist (``_finalize``) and, as for every op its
ranks call together (``aklr.plugins.vllm.ranks``), only from what every rank has alike and from verdicts the ranks
agree on. A step the op does not serve runs vLLM's forward; each distinct reason is logged once, at debug level.

A decode-size step of vLLM 0.35.0 runs on kernels of vLLM's own (``MuseSparkDecodeMoE``) in place of the experts a
route a row, which the scope's own path still calls. The block op is asked first, as for any step; the scope's own
path takes such a step only in a layer whose last eager step of that row count the tail op served (``_SERVED``).
Any other is vLLM's forward, its decode kernels included.

The first eager call of a row count is checked against vLLM's own tail on the same operands (``_checked``), once. In
a server that call is vLLM's capture warm-up, whose rows are all the same token at the same position: the check
covers a row's arithmetic and the sum over the ranks on the model's weights, not rows that changed places (the op's
bench, on rows drawn apart, covers those).

The kernel keeps its group's state in its own sources (their ``runtime.py``); a rank whose in-kernel wait gives up
(after ``runtime.WAIT_SECONDS``, 10 s) fails the whole group, and the step's check stops vLLM before that step's
output leaves it. ``AKLR_DISABLE=muse_spark_moe_tail@1.0`` hands every call to vLLM's tail.

What the routes give a call, the op's api alone does not: the kernel keeps one mailbox state a device, so the calls
on a device are serialized on one stream (vLLM's forward stream, which its graph replays run on too), and a launch
whose wait gave up writes an out made of stale data, which only the step's check stops. A caller of
``muse_spark_moe_tail`` outside the routes (validation's ranks) calls it on one stream a device, the same number of
times on every rank, and reads the group's FAILED word (``runtime.GROUPS[device].failed_word``) before it trusts an
out."""

from __future__ import annotations

import functools
import json
import logging

import torch

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.muse_spark._fp8 import fp8_dense
from aklr.plugins.vllm.models.muse_spark.moe_block import api as moe_block
from aklr.plugins.vllm.models.muse_spark.moe_front import api as moe_front
from aklr.plugins.vllm.models.muse_spark.moe_tail.contract import MUSE_SPARK_MOE_TAIL

__all__ = ["committed_rows", "forget", "muse_spark_moe_tail"]

_LOGGER = logging.getLogger(__name__)
_VERSIONS = ("0.35.0", "0.36.0")
_GROUP = "muse_spark.moe_tail"
_WHAT = "Muse Spark MoE tail"
_ID = MUSE_SPARK_MOE_TAIL.contract_id
_IN_A_CAPTURE = "first reached inside a graph capture: the peer memory is set up outside one"
_UNCHECKED_IN_A_CAPTURE = "a row count first reached inside a graph capture: its check runs outside one"
# the first eager call of each row count is checked against vLLM's tail (``_checked``)
_CHECK = True
_SEEN: set[str] = set()
# the group state by (device, the serving kernel's package), None where the ranks agreed it cannot be set up
_GROUPS: dict[tuple[torch.device, str], object | None] = {}
# the first-call check's agreed verdict by the call's Point: (device, the operands' ranks.layout, tp_size, eps,
# gain_center)
_CHECKED: dict[tuple, bool] = {}
# the dispatcher's agreed verdict by (the call's Point, capturing)
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}
# the open contexts, innermost last: one a ``_forward`` in flight
_CONTEXTS: list[_Context] = []
# where vLLM has kernels of its own for the step (0.35.0's decode MoE): whether the layer's last step of the row
# count the scope's path ran had the tail op serve the routes of an experts' route (muse_spark_moe's), by (the layer's
# id, rows). The same on every rank: both ops' verdicts are agreed
_SERVED: dict[tuple[int, int], bool] = {}


@api(MUSE_SPARK_MOE_TAIL)
def muse_spark_moe_tail(
    routed,
    topk_weights,
    norm_weight,
    up_weight,
    tp_size=8,
    eps=1e-8,
    gain_center=1.0,
    out_dtype=None,
    out=None,
): ...


def forget() -> None:
    """Forget what the routes agreed and set up in this process (the verdicts, the checks, the groups and their
    watches, the logged reasons): the next step agrees anew. For a model reloaded in the process and for tests,
    never under a running step."""
    ranks.forget(_GROUPS)
    for state in (_SEEN, _CHECKED, _VERDICTS, _SERVED):
        state.clear()


class _Context:
    """One ``MuseSparkMoE.forward`` the op may serve: the unpooler's weight, then what ``_finalize`` kept."""

    def __init__(self, up_weight: torch.Tensor) -> None:
        self.up_weight = up_weight
        # the op's operands and scalars, their Point, the group state: set by _finalize where it defers
        self.args: tuple | None = None
        self.kwargs: dict | None = None
        self.point: tuple | None = None
        self.group = None
        # vLLM's finalize as it was called, for the first call's check
        self.vllm: tuple | None = None
        # vLLM's output buffer, unwritten, and whether its all-reduce was skipped
        self.output: torch.Tensor | None = None
        self.reduce_skipped = False
        # whether the routes are an experts' route's parked output (muse_spark_moe's), not vLLM's experts' own
        self.experts_route = False


def _once(reason: str) -> None:
    """Log each distinct reason the routes hand a step back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.debug("aklr %s runs vLLM's tail: %s", _WHAT, reason)


@functools.cache
def committed_rows() -> frozenset[int]:
    """The row counts the committed schemas of the op serve: a step of any other goes back to vLLM before the
    dispatcher's verdict, which every rank agrees on with a collective at each new row count (prefill's would be
    many)."""
    paths = committed_schema_paths(op_dir(MUSE_SPARK_MOE_TAIL.op_package))
    return frozenset(
        w["axes"]["n_tokens"] for path in paths for w in json.loads(path.read_text())["workloads"]
    )


def _stages() -> int:
    """vLLM's pipeline stages."""
    from vllm.distributed import get_pp_group

    return get_pp_group().world_size


def _same_buffer(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.data_ptr() == b.data_ptr() and a.shape == b.shape


def _decode_kernels(moe, n: int) -> bool:
    """Whether vLLM runs a step of ``n`` rows of this layer on kernels of its own in place of the experts a route a
    row (vLLM 0.35.0's ``MuseSparkDecodeMoE``); read from the layer and the row count alone, the same on every
    rank."""
    decode_moe = getattr(moe, "decode_moe", None)
    return decode_moe is not None and decode_moe.kernels(moe, n) is not None


@vllm_route(
    "vllm.models.muse_spark.amd.model.MuseSparkDecoderLayer.after_attention",
    "vllm.models.muse_spark.amd.model.MuseSparkMoE.forward",
    versions=("0.36.0",),
    group=_GROUP,
)
def _forward(self, hidden_states, shard=None, fp8_act=None):
    """Muse Spark's MoE block of a step its fused ops may serve: the block op (``moe_block``) where it serves the
    step; else the front op (``moe_front``) or vLLM's router and pooler, vLLM's experts as they are, then the
    finalize, the all-reduce and the unpooler as one op call. Returns what vLLM's forward does, the MoE's output
    [n, hidden], the same on every rank. A step vLLM 0.35.0 keeps by token (``shard``: this rank's rows) is vLLM's
    forward, as is a step its decode MoE has kernels for (``decode_moe``) in a layer whose last step of the row
    count here the tail op did not serve, or served on vLLM's experts rather than an experts' route's output.
    Where the layer all-reduces the experts' output itself (``defer_reduce``) rather than the runner, the op's
    reduce stands for the layer's. vLLM 0.36.0's FP8 pooler or unpooler (``_fp8``), and the pre-FFN norm's FP8 rows it
    hands such a pooler (``fp8_act``), are vLLM's forward."""
    if shard is not None:
        _once("a step whose stream vLLM keeps by token")
        return FallbackReason.OUT_OF_CONTRACT
    if fp8_act is not None or fp8_dense(getattr(self, "pooler", None), getattr(self, "unpooler", None)):
        _once("an FP8 pooler or unpooler")
        return FallbackReason.OUT_OF_CONTRACT
    # the block's first call is checked against vLLM's own forward of the layer, its decode kernels included
    out = moe_block.block(self, hidden_states, lambda rows: original(_forward)(self, rows))
    if not isinstance(out, FallbackReason):
        return out
    n = hidden_states.shape[0]
    tail_rows, front_rows = n in committed_rows(), n in moe_front.committed_rows()
    if not (tail_rows or front_rows):
        _once(f"{n} rows, not the committed schemas' {sorted(committed_rows() | moe_front.committed_rows())}")
        return FallbackReason.NO_WORKLOAD
    checks = (
        ("sequence-parallel MoE", bool(getattr(self, "is_sequence_parallel", False))),
        ("no unpooler", getattr(self, "unpooler", None) is None),
        # the BF16 experts of the first and last layers leave the other ranks' routes unwritten, not zero
        ("experts that are not MXFP4", not getattr(self, "_experts_take_expanded_input", False)),
        # MoERunner.forward scales the finalized rows in place
        ("a routed scaling factor", getattr(self.experts, "routed_scaling_factor", 1.0) != 1.0),
        # only the last stage's output leaves its workers, through the fail-stop's check
        ("pipeline parallel", _stages() != 1),
        # vLLM's LoRA wrappers: their weight is the base layer's alone, their forward adds the adapters' share
        (
            "LoRA on the experts or unpooler",
            any(hasattr(getattr(self, name), "base_layer") for name in ("experts", "unpooler")),
        ),
    )
    failed = [name for name, bad in checks if bad]
    if failed:
        _once(f"out of contract ({', '.join(failed)})")
        return FallbackReason.OUT_OF_CONTRACT
    capturing = torch.cuda.is_current_stream_capturing()
    # vLLM's own kernels for the step: the path below runs the experts a route a row instead, so it takes the step
    # only where its last step of the layer and row count had both the experts' route and the tail op serve
    decode_kernels, served = _decode_kernels(self, n), _SERVED.get((id(self), n))
    if decode_kernels and (served is False or (served is None and (capturing or not tail_rows))):
        _once(
            f"vLLM's decode MoE kernels take a step of {n} rows "
            + ("the ops did not serve" if served is False else "no eager step has tried the ops on")
        )
        return FallbackReason.OUT_OF_CONTRACT
    context = _Context(self.unpooler.weight) if tail_rows else None
    if context is not None:
        _CONTEXTS.append(context)
    try:
        front = moe_front.front(self, hidden_states) if front_rows else FallbackReason.NO_WORKLOAD
        if isinstance(front, FallbackReason):
            router_logits = self._router_logits(hidden_states)
            pooled = self._pool(hidden_states)
            experts_out = self.experts(hidden_states=pooled, router_logits=router_logits)
        else:
            with front.routing():
                experts_out = self.experts(hidden_states=front.pooled, router_logits=front.router_logits)
    finally:
        if context is not None:
            _CONTEXTS.pop()
    layer_reduces = bool(getattr(self, "defer_reduce", False))
    if context is None or context.args is None:
        # the finalize was not deferred: vLLM's own finalize and all-reduce ran, or the layer's all-reduce runs
        if decode_kernels:
            _SERVED[(id(self), n)] = False
            if capturing:
                # the graph keeps the experts a route a row where vLLM's forward would have run its decode kernels
                _LOGGER.warning(
                    "aklr %s: a step of %d rows the op served eagerly is not served inside a graph capture; the "
                    "graph runs vLLM's experts a route a row, not its decode MoE kernels",
                    _WHAT,
                    n,
                )
        if layer_reduces:
            from vllm.distributed import tensor_model_parallel_all_reduce

            experts_out = tensor_model_parallel_all_reduce(experts_out)
        out, _ = self.unpooler(experts_out)
        return out
    if not ((layer_reduces or context.reduce_skipped) and _same_buffer(experts_out, context.output)):
        raise RuntimeError(
            f"aklr {_WHAT}: vLLM's MoE did not hand the deferred finalize's buffer through its all-reduce "
            f"(AKLR_DISABLE={_ID} runs vLLM's tail)"
        )
    if decode_kernels:
        # vLLM's experts a route a row under the tail op are no trade for its decode kernels
        _SERVED[(id(self), n)] = context.experts_route
    if _CHECK and not capturing and context.point not in _CHECKED:
        out = _checked(context, n)
        if decode_kernels and not _CHECKED[context.point]:
            _SERVED[(id(self), n)] = False
        return out
    return ranks.served(muse_spark_moe_tail, context.args, context.kwargs, _WHAT, _ID)


@vllm_route(
    "vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep.MoEPrepareAndFinalizeNoDPEPModular.finalize",
    "vllm.models.muse_spark.amd.muse_moe_runner.MuseSparkTopKWeightAndReduce.apply",
    versions=_VERSIONS,
    group=_GROUP,
)
def _finalize(self, output, fused_expert_output, topk_weights, topk_ids, apply_router_weight_on_input):
    """Inside ``_forward``'s context, where every rank's dispatcher serves the call: nothing is launched; the
    routes' outputs, the router weights and the norm are kept for the scope, and vLLM's output buffer goes back
    unwritten. Anywhere else, and where the op does not serve, vLLM's finalize."""
    if not _CONTEXTS:
        return FallbackReason.OUT_OF_CONTRACT
    context = _CONTEXTS[-1]
    norm = getattr(self, "fused_norm", None)
    checks = (
        ("router weights on the input", bool(apply_router_weight_on_input)),
        # then the routes are partial sums, reduced before the norm
        ("the all-reduce before the norm", bool(self.pre_norm_all_reduce)),
        (
            "no fused post-expert norm",
            norm is None or not norm.has_weight or not norm.applies_weight_before_norm,
        ),
        # experts that leave other ranks' routes unwritten: vLLM's finalize masks them
        ("routes masked by an expert map", _masked(self)),
        ("no output buffer", output is None),
    )
    failed = [name for name, bad in checks if bad]
    if failed:
        _once(f"out of contract ({', '.join(failed)})")
        return FallbackReason.OUT_OF_CONTRACT
    n, topk = topk_ids.shape
    device = output.device
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    parked = self.take_route_output
    # the experts' own buffer unless a route parked its output: read without taking it, vLLM's finalize takes it
    own = getattr(getattr(parked, "__self__", None), "_route_output", None) if parked is not None else None
    routed = (fused_expert_output if own is None else own).view(n, topk, -1)
    kwargs = {
        "tp_size": tp.world_size,
        "eps": float(norm.variance_epsilon),
        "gain_center": float(norm.fused_gain_center),
    }
    point = (device, ranks.layout(routed, topk_weights, norm.weight, context.up_weight), *kwargs.values())
    if _CHECKED.get(point) is False:
        return FallbackReason.INACCURATE
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and all(d != device for d, _ in _GROUPS):
        _once(_IN_A_CAPTURE)
        return FallbackReason.NOT_WARMED
    if capturing and _CHECK and point not in _CHECKED:
        # the first call's check runs eagerly; graph replays never reach it
        _once(_UNCHECKED_IN_A_CAPTURE)
        return FallbackReason.NOT_WARMED
    args = ranks.aligned(routed, topk_weights, norm.weight, context.up_weight)
    reason, package = ranks.agreed(
        muse_spark_moe_tail, args, kwargs, (point, capturing), tp.cpu_group, _VERDICTS
    )
    if reason is not None:
        _once(f"the dispatcher's verdict at {n} rows: {reason.value}")
        return reason
    if capturing and (device, package) not in _GROUPS:
        # another kernel's group than the one set up on this device
        _once(_IN_A_CAPTURE)
        return FallbackReason.NOT_WARMED
    group = ranks.group(device, package, _GROUPS, _WHAT, _ID)
    if group is None:
        _once("the group's peer memory could not be set up")
        return FallbackReason.OUT_OF_CONTRACT
    if parked is not None:
        parked()  # taken, as vLLM's finalize would
    context.args, context.kwargs, context.point = args, kwargs, point
    context.group, context.output = group, output
    context.vllm = (self, routed, topk_weights, topk_ids)
    context.experts_route = own is not None
    return output


def _masked(reducer) -> bool:
    """Whether the finalize masks the routes by an expert map: one the experts parked with them (vLLM 0.35.0 hands
    every reducer the experts' own taker of it, which returns None where none was parked), or another taker than
    the experts' own (the experts' route's, for the routes of muse_spark_moe_owned)."""
    take = getattr(reducer, "take_route_expert_map", None)
    if take is None:
        return False
    experts = getattr(take, "__self__", None)
    return experts is None or getattr(experts, "_route_expert_map", None) is not None


@vllm_route(
    "vllm.model_executor.layers.fused_moe.runner.moe_runner.MoERunner._maybe_reduce_final_output",
    "vllm.model_executor.layers.fused_moe.runner.moe_runner.tensor_model_parallel_all_reduce",
    versions=("0.34.0", "0.35.0", "0.36.0"),
    group=_GROUP,
)
def _all_reduce(input_):
    """The deferred finalize's buffer goes on as it is: the op reduces. Any other all-reduce is vLLM's."""
    if not _CONTEXTS:
        return FallbackReason.OUT_OF_CONTRACT
    context = _CONTEXTS[-1]
    if context.output is None or not _same_buffer(input_, context.output):
        return FallbackReason.OUT_OF_CONTRACT
    context.reduce_skipped = True
    return input_


def _checked(context: _Context, n: int) -> torch.Tensor:
    """The op's out on ``n`` rows, checked against vLLM's tail on the same operands; the ranks agree on the verdict,
    and where any rank's differs the call's Point stays with vLLM (this call returns vLLM's out). The operands are
    the call's: a capture warm-up's identical rows show a wrong row and a wrong sum over the ranks, not rows in each
    other's place."""
    ours = ranks.served(muse_spark_moe_tail, context.args, context.kwargs, _WHAT, _ID)
    reducer, routed, topk_weights, topk_ids = context.vllm
    pooled = original(_finalize)(reducer, context.output, routed, topk_weights, topk_ids, False)
    # vLLM's unpooler as its MuseSparkTorchLinearMethod.apply runs it: the module's call may be another route's
    theirs = torch.nn.functional.linear(original(_all_reduce)(pooled), context.up_weight)
    agreed = ranks.all_ranks(ranks.agrees(ours, theirs), context.group.cpu_group)
    _CHECKED[context.point] = agreed
    if not agreed:
        _LOGGER.warning(
            "aklr %s: the kernel's out for %d rows differs from vLLM's on some TP rank; steps of %d rows stay with "
            "vLLM",
            _WHAT,
            n,
            n,
        )
        return theirs
    return ours
