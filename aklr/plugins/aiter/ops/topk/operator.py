# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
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
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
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
_VALID_ROWS = Tensor(
    shape=(),
    dtypes=(torch.int32,),
    description="number of non-padding rows, as its first element",
    optional=True,
)
# aiter gives each pick one lane of a 64-lane wave. topk_gating checks this; biased_grouped_topk writes junk
# past it.
_MAX_TOPK = 64
# experts per lane on the register path of aiter's biased_grouped_topk; other counts take the LDS path
_REGISTER_EXPERTS_PER_LANE = (2, 3, 4, 6, 8, 14, 16, 32)


class _TopkDefinition(Definition):
    """Binds num_valid_rows as its first element, the only one aiter reads, so a count of any shape matches.
    An empty count stays as it is, and supports rejects it, as aiter does.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        rows = call["num_valid_rows"]
        if isinstance(rows, torch.Tensor) and rows.dim() and rows.numel():
            call["num_valid_rows"] = rows[(0,) * rows.dim()]
        return call


def _herd_routes(
    weights: torch.Tensor,
    ids: torch.Tensor,
    logits: torch.Tensor,
    bias: torch.Tensor,
    score_func: str,
    need_renorm: bool,
) -> bool:
    """Whether aiter routes the call by HERD, which can drop a candidate by batch popularity instead of
    taking the exact top-k. It asks aiter's own test, which reads AITER_FLYDSL_USE_HERD once, at import.
    """
    from aiter.ops.topk import _use_flydsl_herd

    return _use_flydsl_herd(weights, ids, logits, bias, score_func, need_renorm)


def _lds_groups_exact(experts: int, groups: int, kept: int, picks: int) -> bool:
    """Whether the LDS path of aiter's biased_grouped_topk takes the exact grouped top-k.

    It is built for 1, 2, 4 or 8 equal groups. It reads a group in float4 vectors (else float2, else
    float). A group narrower than one vector scores -inf, and picking among such groups writes -inf past
    the group scores, over expert 0's weight. When it drops groups, it scores 2 or 4 groups by one lane's
    experts only, and 8 groups need whole float4 vectors. The DeepSeek-V3 shape takes another kernel,
    which writes its picks in another order.
    """
    if groups not in (1, 2, 4, 8) or experts % groups:
        return False
    if groups == 1:
        return True
    vector = 4 if experts % 4 == 0 else 2 if experts % 2 == 0 else 1
    if experts // groups < vector:
        return False
    return kept == groups or (groups == 8 and experts % 32 == 0 and (experts, kept, picks) != (256, 4, 8))


class _Topk(Operator):
    initializer = TopkInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        device = call["gating_output"].device
        # The kernels read rows at raw pointers, without strides. aiter reads the bias with unit stride, and
        # num_valid_rows, bound as one element, on the device.
        return (
            call["routed_scaling_factor"] is not None
            and call["topk_weights"].shape[1] <= _MAX_TOPK
            and all(
                value.device == device and value.is_contiguous()
                for value in call.values()
                if isinstance(value, torch.Tensor)
            )
        )


@aiter_op(target="biased_grouped_topk", op_version=1, version=">=0.1.30", path="aiter/ops/topk.py")
class BiasedGroupedTopk(_Topk):
    """Route by biased sigmoid scores within the best groups."""

    name = "aiter.biased_grouped_topk@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _TopkDefinition(
        description="Rank the experts of the kept groups by sigmoid score plus bias and weight them by"
        " unbiased score.",
        inputs={
            "gating_output": _LOGITS,
            "correction_bias": Tensor(shape=(n_experts,), dtypes=_DTYPES, description="per-expert bias"),
            "topk_weights": _WEIGHTS,
            "topk_ids": _IDS,
            "num_expert_group": Scalar(type=int, description="number of equal groups"),
            "topk_group": Scalar(type=int, description="number of groups kept"),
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
        if not super().supports(call):
            return False
        logits, bias = call["gating_output"], call["correction_bias"]
        tokens, experts = logits.shape
        picks = call["topk_ids"].shape[1]
        groups, kept = call["num_expert_group"], call["topk_group"]
        if not 1 <= kept <= groups:
            return False
        if tokens == 0:  # aiter returns before it picks a path
            return True
        if (
            kept == groups
            and experts % 4 == 0
            and -(-experts // 64) in _REGISTER_EXPERTS_PER_LANE
            and 4 <= picks <= 32
        ):
            # The register path skips groups when it drops none. It reads an fp32 bias with any logits.
            exact = bias.dtype in (logits.dtype, torch.float32)
        else:
            exact = bias.dtype == logits.dtype and _lds_groups_exact(experts, groups, kept, picks)
        weights, ids, renorm = call["topk_weights"], call["topk_ids"], call["need_renorm"]
        herd = groups == kept == 1 and _herd_routes(weights, ids, logits, bias, "sigmoid", renorm)
        return exact and not herd


@aiter_op(target="topk_gating", op_version=1, version=">=0.1.30", path="aiter/ops/topk.py")
class TopkGating(_Topk):
    """Route by biased scores in a single group without shared experts."""

    name = "aiter.topk_gating@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _TopkDefinition(
        description="Select experts in one group by score plus bias and write their ids and unbiased"
        " weights.",
        inputs={
            "topk_weights": _WEIGHTS,
            "topk_indices": _IDS,
            "gating_output": _LOGITS,
            "correction_bias": Tensor(
                shape=(n_experts,),
                dtypes=(torch.bfloat16, torch.float32),
                description="per-expert bias",
                optional=True,
            ),
            "need_renorm": Scalar(
                type=bool, description="divide selected scores by their sum", optional=True, default=True
            ),
            "routed_scaling_factor": _SCALE,
            # Not softmax: some of aiter's kernels weigh a biased softmax by (score + bias) - bias, others by
            # the score, and the two differ past the tolerance once renormalized.
            "score_func": Scalar(
                type=str,
                values=("sigmoid", "sqrtsoftplus"),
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
        if not super().supports(call):
            return False
        logits, bias = call["gating_output"], call["correction_bias"]
        tokens, experts = logits.shape
        score_func = call["score_func"]
        weights, ids, renorm = call["topk_weights"], call["topk_indices"], call["need_renorm"]
        return (
            # Without a bias, 16-bit logits tie often. Each of aiter's kernels breaks a tie by lane, in an
            # order of its own, where the reference takes the lower id.
            bias is not None
            and score_func is not None
            and call["num_shared_experts"] is not None
            # aiter launches an empty grid for no rows, which fails, and checks the experts
            and tokens >= 1
            and experts >= 1
            and ids.shape[1] <= experts
            # aiter offsets a row by its token times the row stride, in int32
            and (tokens - 1) * logits.stride(0) < 2**31
            # aiter's bias dtypes: fp16 logits come with an fp32 bias only
            and (logits.dtype != torch.float16 or bias.dtype == torch.float32)
            and not _herd_routes(weights, ids, logits, bias, score_func, renorm)
        )
