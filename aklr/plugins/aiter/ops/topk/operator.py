# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import os
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.topk.baseline import BiasedGroupedTopkBaseline, TopkGatingBaseline
from aklr.plugins.aiter.ops.topk.initializer import TopkInitializer
from aklr.plugins.aiter.ops.topk.reference import BiasedGroupedTopkReference, TopkGatingReference

n_tokens = Axis(name="n_tokens", description="tokens to route")
n_experts = Axis(name="n_experts", description="experts scored per token")
topk = Axis(name="topk", description="experts selected per token")
_DTYPES = (torch.bfloat16, torch.float32)
_GROUPS = (1, 2, 4, 8)
_LOGITS = Tensor(shape=(n_tokens, n_experts), dtypes=_DTYPES, description="router logits")
_WEIGHTS = Tensor(
    shape=(n_tokens, topk), dtypes=(torch.float32,), description="scaled unbiased weights", mutable=True
)
_IDS = Tensor(
    shape=(n_tokens, topk),
    dtypes=(torch.int32,),
    description="expert ids in biased score order",
    mutable=True,
)
_SCALE = Scalar(type=float, description="multiplier for the weights", optional=True, default=1.0)
_VALID_ROWS = Tensor(shape=(), dtypes=(torch.int32,), description="number of non-padding rows", optional=True)


def _herd_enabled() -> bool:
    """HERD can drop a candidate by batch popularity instead of taking the exact top-k."""
    return os.environ.get("AITER_FLYDSL_USE_HERD", "0") == "1"


class _Topk(Operator):
    requires = {"aiter": ">=0.1.30"}
    initializer = TopkInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        # Python considers True and 1 equal, but only one is a valid renormalization flag.
        scalar_types = tuple(type(v) for v in call.values() if not isinstance(v, torch.Tensor))
        return super().fingerprint(call), scalar_types, _herd_enabled()

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call) or call["num_valid_rows"] is not None:
            return False
        if call.get("num_expert_group", 1) == 1 and _herd_enabled():
            return False
        logits = call["gating_output"]
        bias = call["correction_bias"]
        tokens, experts = logits.shape
        scale = call["routed_scaling_factor"]
        return (
            bias is not None
            and bias.dtype == logits.dtype
            and 1 <= tokens <= 65536
            and 1 <= call["topk_weights"].shape[1] <= experts <= 1024
            and isinstance(call["need_renorm"], bool)
            and isinstance(scale, (int, float))
            and not isinstance(scale, bool)
            and abs(scale) <= torch.finfo(torch.float32).max
            and all(
                t.is_contiguous() and t.data_ptr() % 16 == 0 and t.device == logits.device
                for t in call.values()
                if isinstance(t, torch.Tensor)
            )
        )


@aiter_op(target="biased_grouped_topk", op_version=1, version=">=0.1.30", path="aiter/ops/topk.py")
class BiasedGroupedTopk(_Topk):
    """Route by biased sigmoid scores when every group is kept."""

    name = "aiter.biased_grouped_topk@1"
    definition = Definition(
        description="Rank all experts by sigmoid score plus bias and weight them by unbiased score.",
        inputs={
            "gating_output": _LOGITS,
            "correction_bias": Tensor(shape=(n_experts,), dtypes=_DTYPES, description="per-expert bias"),
            "topk_weights": _WEIGHTS,
            "topk_ids": _IDS,
            "num_expert_group": Scalar(type=int, values=_GROUPS, description="number of equal groups"),
            "topk_group": Scalar(type=int, values=_GROUPS, description="number of groups kept"),
            "need_renorm": Scalar(type=bool, description="divide selected scores by their sum"),
            "routed_scaling_factor": _SCALE,
            "num_valid_rows": _VALID_ROWS,
        },
        outputs={},
    )
    reference = BiasedGroupedTopkReference
    baseline = BiasedGroupedTopkBaseline

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        groups = call["num_expert_group"]
        return (
            super().supports(call)
            and type(groups) is int
            and type(call["topk_group"]) is int
            and call["topk_group"] == groups
            and call["gating_output"].shape[1] % groups == 0
        )


@aiter_op(target="topk_gating", op_version=1, version=">=0.1.30", path="aiter/ops/topk.py")
class TopkGating(_Topk):
    """Route by biased sigmoid scores in a single group without shared experts."""

    name = "aiter.topk_gating@1"
    definition = Definition(
        description="Select experts in one group by biased sigmoid score and write their ids and weights.",
        inputs={
            "topk_weights": _WEIGHTS,
            "topk_indices": _IDS,
            "gating_output": _LOGITS,
            "correction_bias": Tensor(
                shape=(n_experts,), dtypes=_DTYPES, description="per-expert bias", optional=True
            ),
            "need_renorm": Scalar(
                type=bool, description="divide selected scores by their sum", optional=True, default=True
            ),
            "routed_scaling_factor": _SCALE,
            "score_func": Scalar(
                type=str,
                values=("sigmoid",),
                description="scoring function",
                optional=True,
                default="sqrtsoftplus",
            ),
            "num_shared_experts": Scalar(
                type=int, values=(0,), description="trailing shared experts", optional=True, default=0
            ),
            "num_valid_rows": _VALID_ROWS,
        },
        outputs={},
    )
    reference = TopkGatingReference
    baseline = TopkGatingBaseline

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        return (
            super().supports(call)
            and call["score_func"] is not None
            and type(call["num_shared_experts"]) is int
        )
