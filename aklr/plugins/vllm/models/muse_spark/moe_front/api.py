# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE front's api, and how it stands in for vLLM's router and pooler inside the MoE scope.

The op has no scope of its own: ``front`` is called by the MoE scope (``moe_tail.api``'s route on
``MuseSparkMoE.forward``) in place of vLLM's ``_router_logits`` and ``_pool``. It hands back the experts' input (the
pooled rows through vLLM's own ``fused_rmsnorm_expand``, which the experts' route defers as ever) and a stand-in for
the router's logits; inside ``Front.routing()`` the route on ``MuseSparkRouter._compute_routing`` hands vLLM's MoE
runner the op's routes instead of launching the routing kernel. Outside it that route is vLLM's. The stand-in
holds no logits, so ``front`` serves only in a process where that route is installed: without it vLLM's routing
kernel would read what nothing wrote.

As for every op its ranks call together (``aklr.plugins.vllm.ranks``), a step is served only where every rank's
dispatcher agrees, the first eager call of a row count is checked against vLLM's own router, pooler and routing
kernel, and a rank whose in-kernel wait gives up stops the step. In a server that first call is vLLM's capture
warm-up, where from the first layer on the rows are a buffer vLLM's custom all-reduce did not write
(``torch.empty_like``): zeros in the runs so far, on which the check proves the plumbing, not a row's arithmetic.
Rows that differ by rank fail the check on every rank alike (the ranks agree on the verdict) and keep that row
count with vLLM: slower, never wrong. The arithmetic rests on the op's validation and bench, on rows drawn apart.
``AKLR_DISABLE=muse_spark_moe_front@1.0`` hands every step to vLLM's front."""

from __future__ import annotations

import contextlib
import functools
import json
import logging

import torch

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.muse_spark._fp8 import fp8_dense
from aklr.plugins.vllm.models.muse_spark.moe_front.contract import MUSE_SPARK_MOE_FRONT

__all__ = ["Front", "committed_rows", "forget", "front", "muse_spark_moe_front"]

_LOGGER = logging.getLogger(__name__)
_VERSIONS = ("0.35.0", "0.36.0")
_WHAT = "Muse Spark MoE front"
_ID = MUSE_SPARK_MOE_FRONT.contract_id
_IN_A_CAPTURE = "first reached inside a graph capture: the peer memory is set up outside one"
_UNCHECKED_IN_A_CAPTURE = "a row count first reached inside a graph capture: its check runs outside one"
# the first eager call of each row count is checked against vLLM's front (``_agrees_with_vllm``)
_CHECK = True
_SEEN: set[str] = set()
# the group state by (device, the serving kernel's package), None where the ranks agreed it cannot be set up
_GROUPS: dict[tuple[torch.device, str], object | None] = {}
# the first-call check's agreed verdict by the call's Point: (device, each operand's shape, strides and dtype, top-k,
# tp_size, division eps, route scale)
_CHECKED: dict[tuple, bool] = {}
# the dispatcher's agreed verdict by (the call's Point, capturing)
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}
# the routes of the fronts in flight, innermost last: what _compute_routing hands vLLM's runner
_ROUTINGS: list[Front] = []


@api(MUSE_SPARK_MOE_FRONT)
def muse_spark_moe_front(
    x,
    router_weight,
    expert_bias,
    pool_weight,
    tp_size=8,
    division_eps=1e-15,
    route_scale=1.0,
    pooled=None,
    topk_weights=None,
    topk_ids=None,
): ...


def forget() -> None:
    """Forget what the op agreed and set up in this process (the verdicts, the checks, the groups and their
    watches, the logged reasons): the next step agrees anew. For a model reloaded in the process and for tests,
    never under a running step."""
    ranks.forget(_GROUPS)
    for state in (_SEEN, _CHECKED, _VERDICTS):
        state.clear()


class Front:
    """A served front: the experts' input and a stand-in for the router's logits, to pass to vLLM's experts inside
    ``routing()``."""

    def __init__(self, pooled, router_logits, topk_weights, topk_ids) -> None:
        self.pooled, self.router_logits = pooled, router_logits
        self.topk_weights, self.topk_ids = topk_weights, topk_ids
        self.taken = False

    @contextlib.contextmanager
    def routing(self):
        """vLLM's router hands out this front's routes inside; raises if it did not ask for them."""
        _ROUTINGS.append(self)
        try:
            yield self
        finally:
            _ROUTINGS.pop()
        if not self.taken:
            raise RuntimeError(
                f"aklr {_WHAT}: vLLM's MoE did not route through MuseSparkRouter (AKLR_DISABLE={_ID} runs vLLM's "
                "front)"
            )


def _once(reason: str) -> None:
    """Log each distinct reason a step's front goes back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.debug("aklr %s runs vLLM's front: %s", _WHAT, reason)


@functools.cache
def committed_rows() -> frozenset[int]:
    """The row counts the committed schemas of the op serve."""
    paths = committed_schema_paths(op_dir(MUSE_SPARK_MOE_FRONT.op_package))
    return frozenset(
        w["axes"]["n_tokens"] for path in paths for w in json.loads(path.read_text())["workloads"]
    )


def _layout(*tensors: torch.Tensor) -> tuple:
    """The shape, strides and dtype of each of ``tensors``: with the call's device, top-k and scalars, its Point."""
    return tuple((tuple(t.shape), t.stride(), t.dtype) for t in tensors)


def _routed() -> bool:
    """Whether vLLM's router reaches ``_compute_routing`` in this process (the route is installed: this vLLM is one
    of its versions, and the plugin's routes are in)."""
    try:
        original(_compute_routing)
    except RuntimeError:
        return False
    return True


def front(moe, hidden_states) -> Front | FallbackReason:
    """Muse Spark's router, pooler and top-k of a step as one op call, for the MoE scope: the ``Front`` to run
    vLLM's experts with, else the reason vLLM's ``_router_logits`` and ``_pool`` run. Every rank gets the same
    answer."""
    n = hidden_states.shape[0]
    if n not in committed_rows():
        _once(f"{n} rows, not the committed schemas' {sorted(committed_rows())}")
        return FallbackReason.NO_WORKLOAD
    if not _routed():
        # vLLM's routing kernel would read the stand-in for the logits, which nothing writes
        _once("the route on MuseSparkRouter._compute_routing is not installed")
        return FallbackReason.OUT_OF_CONTRACT
    router, norm = getattr(moe, "moe_router", None), getattr(moe, "pre_expert_norm", None)
    checks = (
        ("no pooler", getattr(moe, "pooler", None) is None),
        # the experts' route takes the pooled rows unnormalized through fused_rmsnorm_expand
        ("experts that do not take one row a route", not getattr(moe, "_experts_take_expanded_input", False)),
        ("no pre-expert norm", norm is None),
        (
            "a router output multiplier not folded in",
            getattr(router, "router_output_multiplier", 1) is not None,
        ),
        ("scores that are not sigmoids", getattr(router, "router_score_normalization", None) != "sigmoid"),
        # vLLM's LoRA wrappers: their weight is the base layer's alone, their forward adds the adapters' share
        (
            "LoRA on the router or pooler",
            any(hasattr(getattr(moe, name), "base_layer") for name in ("router", "pooler")),
        ),
        # vLLM 0.36.0's online FP8 of the pooler: its weight is not the bf16 matrix the op takes
        ("an FP8 pooler", fp8_dense(getattr(moe, "pooler", None))),
    )
    failed = [name for name, bad in checks if bad]
    if failed:
        _once(f"out of contract ({', '.join(failed)})")
        return FallbackReason.OUT_OF_CONTRACT
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    device = hidden_states.device
    operands = (hidden_states, moe.router.weight, moe.expert_bias, moe.pooler.weight)
    kwargs = {
        "tp_size": tp.world_size,
        "division_eps": float(router.router_score_division_eps or 0.0),
        "route_scale": float(router.route_scale),
    }
    point = (device, _layout(*operands), moe.top_k, *kwargs.values())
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
    args = ranks.aligned(*operands)
    # the routes' buffers are the call's: no input states how many routes a row has
    kwargs["topk_weights"] = hidden_states.new_empty((n, moe.top_k), dtype=torch.float32)
    kwargs["topk_ids"] = hidden_states.new_empty((n, moe.top_k), dtype=torch.int32)
    reason, package = ranks.agreed(
        muse_spark_moe_front, args, kwargs, (point, capturing), tp.cpu_group, _VERDICTS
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
    pooled, topk_weights, topk_ids = ranks.served(muse_spark_moe_front, args, kwargs, _WHAT, _ID)
    if _CHECK and not capturing and point not in _CHECKED:
        agreed = ranks.all_ranks(
            _agrees_with_vllm(moe, hidden_states, pooled, topk_weights, topk_ids), group.cpu_group
        )
        _CHECKED[point] = agreed
        if not agreed:
            _LOGGER.warning(
                "aklr %s: the kernel's outputs for %d rows differ from vLLM's on some TP rank; steps of %d rows "
                "stay with vLLM",
                _WHAT,
                n,
                n,
            )
            return FallbackReason.INACCURATE
    from vllm.models.muse_spark.amd import model

    # as MuseSparkMoE._pool after its pooler: the experts' route defers this norm into its op
    expanded = model.fused_rmsnorm_expand(
        pooled,
        norm.weight if norm.has_weight else None,
        norm.variance_epsilon,
        norm.fused_gain_center,
        norm.applies_weight_before_norm and norm.has_weight,
        moe.top_k,
    )
    # the runner hands the logits to the router alone, which hands out this front's routes instead
    stand_in = topk_weights.new_empty((n, moe.router.weight.shape[0]))
    return Front(expanded, stand_in, topk_weights, topk_ids)


def _agrees_with_vllm(moe, hidden_states, pooled, topk_weights, topk_ids) -> bool:
    """Whether the op's outputs are vLLM's own on the same rows: the same experts in the same order, their weights
    within float32 roundings, the pooled rows within bf16 roundings. The rows are the call's: a capture warm-up's
    are all alike."""
    theirs_pooled, _ = moe.pooler(hidden_states)
    weights, ids = moe.moe_router._compute_routing(hidden_states, moe._router_logits(hidden_states), None)
    return bool(
        ranks.agrees(pooled, theirs_pooled)
        and torch.equal(ids.to(topk_ids.dtype), topk_ids)
        and torch.allclose(weights.float(), topk_weights, rtol=1e-4, atol=1e-6)
    )


@vllm_route(
    "vllm.model_executor.layers.fused_moe.router.base_router.BaseRouter._select_experts",
    "vllm.models.muse_spark.common.moe.MuseSparkRouter._compute_routing",
    versions=_VERSIONS,
)
def _compute_routing(self, hidden_states, router_logits, indices_type, *, input_ids=None, is_padding=None):
    """Inside a served front's ``routing()``: the routes the front's op computed, no launch. Anywhere else, vLLM's
    routing kernel. vLLM 0.35.0's routes set ahead of the call (``set_precomputed_routes``) belong to a step whose
    stream vLLM keeps by token, which the MoE scope hands to vLLM whole: no served front is open then."""
    if not _ROUTINGS:
        return FallbackReason.OUT_OF_CONTRACT
    served = _ROUTINGS[-1]
    stand_in = served.router_logits
    if router_logits.data_ptr() != stand_in.data_ptr() or router_logits.shape != stand_in.shape:
        return FallbackReason.OUT_OF_CONTRACT
    if served.taken or is_padding is not None:
        # the stand-in holds no logits: vLLM's routing kernel must not read it
        raise RuntimeError(
            f"aklr {_WHAT}: vLLM's router asked for a served front's routes twice or with padded rows "
            f"(AKLR_DISABLE={_ID} runs vLLM's front)"
        )
    served.taken = True
    ids = served.topk_ids
    if indices_type is not None and indices_type != ids.dtype:
        ids = ids.to(indices_type)
    return served.topk_weights, ids
