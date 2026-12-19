# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts over an EP8 group whose ranks also hold replicas of other ranks' experts (each MoE layer's
replica table, read as ``balance.py`` reads it, exchanged where vLLM prepares amd_kernels' experts: ``replicas.py``).

Every rank calls the op once a MoE layer, on the step's rows and routes, the same on every rank. A route goes to the
one rank ``balance.assign`` gives its expert; that rank computes it on the copy it holds: its own, or its replica. The
op's time is the group's: the slowest rank's, which the split evens out (a decode step reads the weights of the
experts its routes activate, and the owner's count is what the split moves)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, IntRangeDistribution
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.ergo.routed_experts.contract import ERGO_ROUTED_EXPERTS
from aklr.plugins.vllm.models.ergo.routed_experts_balanced.baseline import ErgoRoutedExpertsBalancedBaseline
from aklr.plugins.vllm.models.ergo.routed_experts_balanced.reference import ErgoRoutedExpertsBalancedReference

__all__ = ["CONTRACTS", "ERGO_ROUTED_EXPERTS_BALANCED"]

_BASE = ERGO_ROUTED_EXPERTS.inputs
_SHUFFLED = ERGO_ROUTED_EXPERTS.layout_variants.by_name["a16w4_shuffled"]


def _shared(name: str, description: str) -> TensorSpec:
    return _BASE[name].model_copy(update={"description": description, "shared": True})


def _replica(name: str) -> TensorSpec:
    spec = _BASE[name]
    return spec.model_copy(
        update={
            "description": f"{spec.description} Of the rank's replicas, in its replica slots' order (rep_ids).",
            "shape": ("n_replicas", *spec.shape[1:]),
        }
    )


ERGO_ROUTED_EXPERTS_BALANCED = OpContract(
    contract_id="ergo_routed_experts_balanced@1.0",
    description=(
        "Every rank r of an EP group of ep_size ranks calls the op once, with the same x_codes, x_scales, "
        "topk_weights and topk_ids, its own experts (global ids 32 r to 32 r + 31: w1, w1_scale, w2, w2_scale) and "
        "its replicas (rep_w1, rep_w1_scale, rep_w2, rep_w2_scale: the experts rep_ids[n_replicas r : n_replicas r + "
        "n_replicas] names, in that order); r is the caller's rank in torch.distributed's default group. rep_ids, the "
        "layer's replica table, the same on every rank: rank r's replica slot 32 + i holds expert rep_ids[n_replicas "
        "r + i], that rank being the expert's second holder, unless the expert is r's own (then the slot holds "
        "nothing). balance.assign(topk_ids, rep_ids) gives every expert the step's routes pick one of its holders. "
        "Rank r's out is ergo_routed_experts@1.0's out over the routes to the experts assigned to r, each on r's copy: "
        "an own expert's weights, a replica's rep_ weights, norm_scale's row of the expert's slot (own 0 to 31, "
        "replicas 32 on); the other routes add nothing. Over the group, every route is summed once. "
        "The caller calls the op only where every rank's dispatcher serves the call, agreed on the host at the "
        "call's first step alone (one all_gather of the verdicts on the EP group's CPU side), else every rank runs "
        "ergo_routed_experts@1.0 on its own experts; the op itself waits on no other rank. "
        "ergo_routed_experts@1.0: " + ERGO_ROUTED_EXPERTS.description
    ),
    op_type="routed_experts_balanced",
    axes={
        **ERGO_ROUTED_EXPERTS.axes,
        "n_replicas": axis("Other ranks' experts this rank also holds.", 1, 64),
        "n_held": derived_axis(
            "Experts this rank holds: its own, then its replicas.", "n_experts + n_replicas"
        ),
        "n_group_replicas": derived_axis("The group's replica slots: 8 ranks' n_replicas.", "8 * n_replicas"),
    },
    attrs={
        "ep_size": attr(
            "Ranks of the expert-parallel group.", 8, default=8, param_name="ep_size", abbrev="ep"
        )
    },
    # heat4.py's tables: 32 experts a rank and 4 replicas, over 8 ranks
    constraints=("n_experts == 32", "n_replicas == 4"),
    inputs={
        "x_codes": _shared("x_codes", "The router's MXFP8 rows: e4m3 codes, the same on every rank."),
        "x_scales": _shared("x_scales", "One e8m0 per 1 x 32 block of x_codes, the same on every rank."),
        "w1": _BASE["w1"],
        "w1_scale": _BASE["w1_scale"],
        "w2": _BASE["w2"],
        "w2_scale": _BASE["w2_scale"],
        "rep_w1": _replica("w1"),
        "rep_w1_scale": _replica("w1_scale"),
        "rep_w2": _replica("w2"),
        "rep_w2_scale": _replica("w2_scale"),
        "topk_weights": _shared("topk_weights", "Each route's router weight, the same on every rank."),
        "topk_ids": _shared(
            "topk_ids",
            "Each row's routed experts, distinct within a row: the group's ids, the same on every rank.",
        ).model_copy(
            update={
                "distribution": (
                    (None, IntRangeDistribution(lo="0", hi="ep_size * n_experts - 1", distinct=True)),
                )
            }
        ),
        "rep_ids": TensorSpec(
            description=(
                "The layer's replica table, the same on every rank: rank r's replica slots hold experts "
                "rep_ids[n_replicas r : n_replicas r + n_replicas]; distinct, so an expert has at most one second holder."
            ),
            shape=("n_group_replicas",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(lo="0", hi="8 * n_experts - 1", distinct=True),
            shared=True,
        ),
        "norm_scale": _BASE["norm_scale"].model_copy(
            update={
                "description": "Each held expert's output RMSNorm scale: the rank's own, then its replicas'.",
                "shape": ("n_held", "model_dim"),
            }
        ),
        "eps": _BASE["eps"],
    },
    outputs=ERGO_ROUTED_EXPERTS.outputs,
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": ERGO_ROUTED_EXPERTS.layout_variants.by_name["row_major"],
            "a16w4_shuffled": LayoutVariant(
                layouts=_SHUFFLED.layouts | {f"rep_{name}": v for name, v in _SHUFFLED.layouts.items()},
                detect_facts=_SHUFFLED.detect_facts,
            ),
        }
    ),
    compare=ERGO_ROUTED_EXPERTS.compare,
    ranks="ep_size",
    reference=ErgoRoutedExpertsBalancedReference(),
    baseline=ErgoRoutedExpertsBalancedBaseline(),
)

CONTRACTS = (ERGO_ROUTED_EXPERTS_BALANCED,)
