# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE block's api, and how it stands in for vLLM's ``MuseSparkMoE.forward``.

The op has no route of its own: ``block`` is the first call of the MoE scope (the route on ``MuseSparkMoE.forward``,
in ``moe_tail.api``), which hands a step ``block`` declines to its own fused ops and vLLM's functions. ``block``
decides before anything is launched, so a declined step reaches them untouched.

As for every op its ranks call together (``aklr.plugins.vllm.ranks``), a step is served only where every rank's
dispatcher agrees, the first eager call of a row count is checked against the path it replaces (vLLM's own forward
of the layer, which the scope hands over: its router, pooler, experts, finalize, all-reduce and unpooler, or from
vLLM 0.35.0 its decode MoE kernels, on the same rows; on rows of the check's own unless every rank holds the same
call rows and they are not all zeros: a graph capture's warm-up hands rows vLLM's all-reduce did not write), and a
rank whose in-kernel wait gives up stops the step. ``AKLR_DISABLE=muse_spark_moe_block@1.0`` hands every step back
to the scope."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import logging
from collections.abc import Callable

import torch
import torch.distributed as dist

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.models.muse_spark._fp8 import fp8_dense
from aklr.plugins.vllm.models.muse_spark.moe_block.contract import MUSE_SPARK_MOE_BLOCK

__all__ = ["block", "committed_rows", "forget", "muse_spark_moe_block"]

_LOGGER = logging.getLogger(__name__)
_WHAT = "Muse Spark MoE block"
_ID = MUSE_SPARK_MOE_BLOCK.contract_id
# the first eager call of each row count is checked against the path it replaces (``_first_call_agrees``)
_CHECK = True
# the check's bound: each row of the kernel's out against vLLM's, in dB, the op's own bound against its reference
# (MOE_MXFP4_SNR). Both paths quantize the experts' activations to MXFP4 twice, and a pooled value the two round
# apart may take another fp4 code, which the second quantization spreads: on random weights two correct paths
# agree to about 19 dB a row, and on Muse Spark's weights on the check's own rows of 16 to 23 dB. So it catches a
# missing or doubled stage (0 to 3 dB), not a wrong route of a low weight (about 15 dB)
_MIN_ROW_SQNR_DB = 10.0
_SEEN: set[str] = set()
# the group state by (device, the serving kernel's package), None where the ranks agreed it cannot be set up
_GROUPS: dict[tuple[torch.device, str], object | None] = {}
# the first-call check's agreed verdict by the call's Point (``_point``)
_CHECKED: dict[tuple, bool] = {}
# the dispatcher's agreed verdict by (the call's Point, tp_size, capturing)
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}


@api(MUSE_SPARK_MOE_BLOCK)
def muse_spark_moe_block(
    x,
    router_weight,
    expert_bias,
    pool_weight,
    pre_norm_weight,
    expert_mask,
    w1,
    w1_scale,
    w2,
    w2_scale,
    post_norm_weight,
    up_weight,
    tp_size=8,
    topk=8,
    division_eps=1e-15,
    route_scale=1.0,
    pre_eps=1e-5,
    pre_gain_center=1.0,
    post_eps=1e-8,
    post_gain_center=1.0,
    out_dtype=None,
    out=None,
): ...


def forget() -> None:
    """Forget what the op agreed and set up in this process (the verdicts, the checks, the groups and their
    watches, the logged reasons): the next step agrees anew. For a model reloaded in the process and for tests,
    never under a running step."""
    ranks.forget(_GROUPS)
    for state in (_SEEN, _CHECKED, _VERDICTS):
        state.clear()


def _once(reason: str) -> None:
    """Log each distinct reason a step's MoE goes back to the scope, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.debug("aklr %s declines: %s", _WHAT, reason)


@functools.cache
def committed_rows() -> frozenset[int]:
    """The row counts the committed schemas of the op serve: a step of any other is declined before the
    dispatcher's verdict, which every rank agrees on with a collective at each new row count."""
    paths = committed_schema_paths(op_dir(MUSE_SPARK_MOE_BLOCK.op_package))
    return frozenset(
        w["axes"]["n_tokens"] for path in paths for w in json.loads(path.read_text())["workloads"]
    )


def _stages() -> int:
    """vLLM's pipeline stages."""
    from vllm.distributed import get_pp_group

    return get_pp_group().world_size


def _microbatched() -> bool:
    """Whether vLLM runs this forward as one of a step's overlapped microbatches (``--enable-dbo``)."""
    try:
        from vllm.v1.worker.ubatching import dbo_enabled
    except ImportError:
        return False
    return dbo_enabled()


def _operands(moe, hidden_states) -> tuple[tuple, dict] | str:
    """The op's operands and scalars of ``moe`` on ``hidden_states``, else why vLLM's forward is not the op (what
    the op states that this layer does otherwise)."""
    experts = getattr(getattr(moe, "experts", None), "routed_experts", None)
    quant = getattr(getattr(experts, "quant_method", None), "moe_quant_config", None)
    config = getattr(experts, "moe_config", None)
    router, pre, post = (
        getattr(moe, name, None) for name in ("moe_router", "pre_expert_norm", "post_expert_norm")
    )
    if None in (experts, quant, config, router, pre, post):
        return "not Muse Spark's MoE as vLLM 0.34 and 0.35 build it"
    if getattr(moe, "pooler", None) is None or getattr(moe, "unpooler", None) is None:
        return "out of contract (no pooler or unpooler)"
    activation = getattr(getattr(experts, "activation", None), "name", None)
    checks = (
        ("sequence-parallel MoE", bool(getattr(moe, "is_sequence_parallel", False))),
        # the BF16 experts of the first and last layers
        ("experts that are not MXFP4 w4a4", not getattr(quant, "use_mxfp4_w4a4", False)),
        ("experts that do not take one row a route", not getattr(moe, "_experts_take_expanded_input", False)),
        ("expert biases", quant.w1_bias is not None or quant.w2_bias is not None),
        ("an activation that is not SiLU", activation != "SILU"),
        ("no expert parallelism", not getattr(experts, "use_ep", False) or experts.expert_mask is None),
        ("padded experts", config.hidden_dim_unpadded != moe.pooler.weight.shape[0]
         or config.intermediate_size_per_partition != config.intermediate_size_per_partition_unpadded
         or getattr(config, "intermediate_pad", None) not in (None, 0)),
        # MoERunner.forward scales the finalized rows in place
        ("a routed scaling factor", getattr(moe.experts, "routed_scaling_factor", 1.0) != 1.0),
        ("a router output multiplier not folded in", getattr(router, "router_output_multiplier", 1) is not None),
        ("scores that are not sigmoids", getattr(router, "router_score_normalization", None) != "sigmoid"),
        ("a pre-expert norm the op does not state", not pre.has_weight or pre.applies_weight_before_norm),
        ("a post-expert norm the op does not state", not post.has_weight or not post.applies_weight_before_norm),
        ("hidden rows that are not bf16", hidden_states.dtype != torch.bfloat16),
        # only the last stage's output leaves its workers, through the fail-stop's check
        ("pipeline parallel", _stages() != 1),
        # a rank's scratch and mailbox tags hold one call at a time, the ranks' calls paired in launch order
        ("dual-batch overlap", _microbatched()),
        # vLLM's LoRA wrappers: their weight is the base layer's alone, their forward adds the adapters' share
        (
            "LoRA on the router, pooler, unpooler or experts",
            any(hasattr(getattr(moe, name), "base_layer") for name in ("router", "pooler", "unpooler", "experts")),
        ),
        # vLLM 0.36.0's online FP8 of the pooler and unpooler: their weights are not the bf16 matrices the op takes
        ("an FP8 pooler or unpooler", fp8_dense(moe.pooler, moe.unpooler)),
    )  # fmt: skip
    failed = [name for name, bad in checks if bad]
    if failed:
        return f"out of contract ({', '.join(failed)})"
    args = ranks.aligned(
        hidden_states,
        moe.router.weight,
        moe.expert_bias,
        moe.pooler.weight,
        pre.weight,
        experts.expert_mask,
        experts.w13_weight,
        quant.w1_scale,
        experts.w2_weight,
        quant.w2_scale,
        post.weight,
        moe.unpooler.weight,
    )
    kwargs = {
        "topk": int(moe.top_k),
        "division_eps": float(router.router_score_division_eps or 0.0),
        "route_scale": float(router.route_scale),
        "pre_eps": float(pre.variance_epsilon),
        "pre_gain_center": float(pre.fused_gain_center),
        "post_eps": float(post.variance_epsilon),
        "post_gain_center": float(post.fused_gain_center),
    }
    return args, kwargs


def block(
    moe, hidden_states, vllm: Callable[[torch.Tensor], torch.Tensor] | None = None
) -> torch.Tensor | FallbackReason:
    """Muse Spark's MoE of a step as one op call, for the MoE scope: the MoE's output [n, hidden], the same on
    every rank, else the reason the scope's own path runs. Every rank gets the same answer. ``vllm`` is vLLM's own
    forward of the layer on rows of the step's shape (the scope's saved one), which the first call of a row count
    is checked against; without it, the forward's body with the experts a route a row (``_vllm``)."""
    if vllm is None:
        vllm = functools.partial(_vllm, moe)
    n = hidden_states.shape[0]
    if n not in committed_rows():
        _once(f"{n} rows, not the committed schemas' {sorted(committed_rows())}")
        return FallbackReason.NO_WORKLOAD
    operands = _operands(moe, hidden_states)
    if isinstance(operands, str):
        _once(operands)
        return FallbackReason.OUT_OF_CONTRACT
    args, kwargs = operands
    device = hidden_states.device
    point = _point(device, args, kwargs)
    if _CHECKED.get(point) is False:
        return FallbackReason.INACCURATE
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and all(d != device for d, _ in _GROUPS):
        _once("first reached inside a graph capture: the peer memory is set up outside one")
        return FallbackReason.NOT_WARMED
    if capturing and _CHECK and point not in _CHECKED:
        # the first call's check runs eagerly; graph replays never reach it
        _once("a row count first reached inside a graph capture: its check runs outside one")
        return FallbackReason.NOT_WARMED
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    kwargs["tp_size"] = tp.world_size
    key = (point, tp.world_size, capturing)
    reason, package = ranks.agreed(muse_spark_moe_block, args, kwargs, key, tp.cpu_group, _VERDICTS)
    if reason is not None:
        _once(f"the dispatcher's verdict at {n} rows: {reason.value}")
        return reason
    group = ranks.group(device, package, _GROUPS, _WHAT, _ID)
    if group is None:
        _once("the group's peer memory could not be set up")
        return FallbackReason.OUT_OF_CONTRACT
    ours = ranks.served(muse_spark_moe_block, args, kwargs, _WHAT, _ID)
    if _CHECK and not capturing and point not in _CHECKED:
        agreed = ranks.all_ranks(
            _first_call_agrees(vllm, hidden_states, ours, args, kwargs, tp, group.cpu_group), group.cpu_group
        )
        _CHECKED[point] = agreed
        if not agreed:
            _LOGGER.warning(
                "aklr %s: the kernel's out for %d rows differs from vLLM's on some TP rank (the bound: %.0f dB a "
                "row); steps of %d rows stay with vLLM",
                _WHAT,
                n,
                _MIN_ROW_SQNR_DB,
                n,
            )
            return vllm(hidden_states)
    return ours


def _point(device: torch.device, args: tuple, kwargs: dict) -> tuple:
    """What the dispatcher reads of a call, the key of its verdict and its first call's check: the device, each
    operand's shape, strides, dtype and layout fact (``is_shuffled``), and the layer's scalars."""
    layouts = tuple((tuple(a.shape), a.stride(), a.dtype, getattr(a, "is_shuffled", None)) for a in args)
    return device, layouts, *sorted(kwargs.items())


def _first_call_agrees(vllm, hidden_states, ours, args, kwargs, tp, cpu_group) -> bool:
    """Whether the kernel's out is vLLM's (``vllm``, its forward of the layer) on this rank, at a row count's first
    eager call: on the call's rows
    (``ours`` the kernel's out for them) where every rank holds the same rows, finite and not all zeros, else on
    rows of the check's own, the same on every rank. A graph capture's warm-up hands rows vLLM's all-reduce did not
    write (``torch.empty_like``): zeros, which every path maps to zeros, or whatever the memory held, which differs
    by rank while the kernel shares the ranks' pooled columns. The ranks agree on which rows before any of them
    launches the kernel again (the kernel's hand-offs pair the ranks' launches by count). vLLM's collectives do
    their work for the check (``_reducing``); a path of vLLM's that still answers zeros for rows that are not
    proves nothing, and the row count stays with it."""
    rows = hidden_states
    if not _alike(rows, cpu_group):
        rows = _probe(rows)
        ours = ranks.served(muse_spark_moe_block, (*ranks.aligned(rows), *args[1:]), kwargs, _WHAT, _ID)
    with _reducing(tp):
        theirs = vllm(rows)
    db = _row_sqnr(ours, theirs)
    _LOGGER.debug(
        "aklr %s: first call of %d rows (%s), dB a row against vLLM's: %s",
        _WHAT,
        rows.shape[0],
        "the call's" if rows is hidden_states else "the check's own: the call's are zeros or differ by rank",
        db,
    )
    return bool(theirs.any()) and min(db) >= _MIN_ROW_SQNR_DB


def _alike(rows: torch.Tensor, cpu_group) -> bool:
    """Whether every rank of ``cpu_group`` (None: this rank alone) holds these rows and they are finite and not all
    zeros, the same answer on every rank; every rank calls it at the same point."""
    data = rows.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    mine = (bool(rows.any()) and bool(torch.isfinite(rows).all()), hashlib.sha256(data).digest())
    if cpu_group is None:
        return mine[0]
    theirs = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(theirs, mine, group=cpu_group)
    return theirs[0][0] and all(t == theirs[0] for t in theirs)


def _probe(x: torch.Tensor) -> torch.Tensor:
    """Rows of x's shape for a check x itself cannot make, the same on every rank: row i, column j holds
    ((7 i + j) mod 13 - 6) / 8."""
    rows = torch.arange(x.shape[0], device=x.device)[:, None] * 7
    columns = torch.arange(x.shape[1], device=x.device)[None, :]
    return (((rows + columns) % 13 - 6) / 8).to(x.dtype)


@contextlib.contextmanager
def _reducing(tp):
    """vLLM's TP collectives reducing for the block: inside a graph capture's warm-up (its context entered, nothing
    being captured yet) a custom all-reduce only mimics its allocation and answers a buffer it did not write, so its
    capturing flag is down for the check's call of vLLM's path and put back after it."""
    comm = getattr(tp, "device_communicator", None)
    lowered = []
    for name in ("aiter_ar_comm", "ca_comm"):
        holder = getattr(comm, name, None)
        for reducer in (holder, getattr(holder, "_impl", None)):
            if reducer is not None and getattr(reducer, "_IS_CAPTURING", False) is True:
                reducer._IS_CAPTURING = False
                lowered.append(reducer)
    try:
        yield
    finally:
        for reducer in lowered:
            reducer._IS_CAPTURING = True


def _vllm(moe, hidden_states) -> torch.Tensor:
    """The path the op replaces, on the same rows: ``MuseSparkMoE.forward``'s body as vLLM runs it, the layer's
    all-reduce of the experts' output included where the layer reduces it rather than the runner (vLLM 0.35.0's
    ``defer_reduce``)."""
    router_logits = moe._router_logits(hidden_states)
    experts_out = moe.experts(hidden_states=moe._pool(hidden_states), router_logits=router_logits)
    if getattr(moe, "defer_reduce", False):
        from vllm.distributed import tensor_model_parallel_all_reduce

        experts_out = tensor_model_parallel_all_reduce(experts_out)
    out, _ = moe.unpooler(experts_out)
    return out


def _row_sqnr(ours: torch.Tensor, theirs: torch.Tensor) -> list[float]:
    """Each row's SQNR of the kernel's out against vLLM's, in dB, to one decimal: inf for a row that is vLLM's bit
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
