# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE finalize's api and its vLLM route.

vLLM finalizes Muse Spark's routes in ``MuseSparkTopKWeightAndReduce.apply``, which its prepare-finalize calls from
``FusedMoEKernelModularImpl._finalize``. The route takes that call in an eager step where ``muse_spark_moe`` or
``muse_spark_moe_owned`` served the experts: the experts' route (``muse_spark.api._experts_apply``) parks, beside
the route output, the experts' mask, so the op reads the rank's routes alone. ``muse_spark_moe`` writes zeros to
the other ranks' routes and ``muse_spark_moe_owned`` leaves them unwritten; the op loads neither. It writes vLLM's
output buffer and takes the parked buffer and mask as vLLM's finalize would; the all-reduce after it is vLLM's.

A step in a CUDA graph (the decode steps, whose MoE tail and block are other ops') and a row count the MoE tail's
schemas serve keep vLLM's finalize, as does every call without a parked mask (experts other than those two ops')
or outside the contract. vLLM's own experts that leave routes unwritten (its Triton experts) hand its finalize an
expert map: those calls stay vLLM's too. For ``muse_spark_moe_owned``'s routes the reducer carries such a map as
well (``muse_spark.api._finalize_impl``), and where this op declines them, vLLM's finalize takes it and masks the
unwritten routes. The op runs on each rank alone: nothing in it waits on another rank, so the ranks need not agree.
``AKLR_DISABLE=muse_spark_moe_finalize@1.0`` hands every call to vLLM's finalize."""

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.muse_spark import api as muse_spark
from aklr.plugins.vllm.models.muse_spark.moe_finalize.contract import MUSE_SPARK_MOE_FINALIZE
from aklr.plugins.vllm.models.muse_spark.moe_tail import api as moe_tail

__all__ = ["muse_spark_moe_finalize"]

_LOGGER = logging.getLogger(__name__)
_VERSIONS = ("0.34.0", "0.35.0", "0.36.0")
_SEEN: set[str] = set()


@api(MUSE_SPARK_MOE_FINALIZE)
def muse_spark_moe_finalize(
    routed,
    topk_weights,
    topk_ids,
    expert_mask,
    norm_weight,
    ep_size=8,
    eps=1e-8,
    gain_center=1.0,
    out_dtype=None,
    out=None,
): ...


def _once(reason: str) -> None:
    """Log each distinct reason the route hands a finalize back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.debug("aklr Muse Spark MoE finalize runs vLLM's: %s", reason)


@vllm_route(
    "vllm.model_executor.layers.fused_moe.modular_kernel.FusedMoEKernelModularImpl._finalize",
    "vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep.MoEPrepareAndFinalizeNoDPEPModular.finalize",
    versions=_VERSIONS,
)
def _finalize(
    self,
    output,
    fused_expert_output,
    topk_weights,
    topk_ids,
    apply_router_weight_on_input,
    weight_and_reduce_impl,
):
    """Muse Spark's finalize of an eager step as one op call on the rank's routes; vLLM's elsewhere."""
    reducer = weight_and_reduce_impl
    parked = getattr(reducer, "take_route_output", None)
    holder = getattr(parked, "__self__", None)
    norm = getattr(reducer, "fused_norm", None)
    if holder is None or norm is None:
        # not Muse Spark's finalize, or its routes not handed over by the experts
        return FallbackReason.OUT_OF_CONTRACT
    n = topk_ids.shape[0]
    checks = (
        ("a step in a CUDA graph", torch.cuda.is_current_stream_capturing()),
        ("a row count of the MoE tail's", n in moe_tail.committed_rows()),
        ("router weights on the input", bool(apply_router_weight_on_input)),
        ("the all-reduce before the norm", bool(getattr(reducer, "pre_norm_all_reduce", True))),
        (
            "no weighted post-expert norm, weight first",
            not norm.has_weight or not norm.applies_weight_before_norm,
        ),
        # vLLM's experts that leave other ranks' routes unwritten park vLLM's expert map, not the experts' mask:
        # vLLM's finalize masks them. muse_spark_moe_owned's routes come with the mask: the op reads the rank's
        (
            "routes masked by vLLM's expert map",
            getattr(reducer, "take_route_expert_map", None) is not None
            and not muse_spark.owned_routes(getattr(holder, "_route_output", None)),
        ),
        ("no output buffer", output is None),
    )
    failed = [name for name, bad in checks if bad]
    if failed:
        _once(f"out of contract ({', '.join(failed)})")
        return FallbackReason.OUT_OF_CONTRACT
    # what the experts' route parked: the route output and the experts' mask
    routed, mask = getattr(holder, "_route_output", None), getattr(holder, "_route_expert_map", None)
    if routed is None or mask is None:
        _once("no route output with the experts' mask parked")
        return FallbackReason.OUT_OF_CONTRACT
    from vllm.distributed import get_ep_group

    out = muse_spark_moe_finalize(
        routed.view(n, topk_ids.shape[1], -1),
        topk_weights,
        topk_ids,
        mask,
        norm.weight,
        ep_size=get_ep_group().world_size,
        eps=float(norm.variance_epsilon),
        gain_center=float(norm.fused_gain_center),
        out=output,
    )
    if isinstance(out, FallbackReason):
        _once(f"the dispatcher's verdict at {n} rows: {out.value}")
        return out
    # taken, as vLLM's finalize takes them
    parked()
    holder._take_route_expert_map()
    return None
