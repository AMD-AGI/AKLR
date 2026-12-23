# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.topk.baseline import (
    BiasedGroupedTopkBaseline,
    TopkGatingBaseline,
    TopKPerRowDecodeBaseline,
)
from aklr.plugins.aiter.ops.topk.initializer import TopkInitializer, TopKPerRowDecodeInitializer
from aklr.plugins.aiter.ops.topk.reference import (
    BiasedGroupedTopkReference,
    TopkGatingReference,
    TopKPerRowDecodeReference,
)

n_tokens = Axis(name="n_tokens", description="tokens to route")
n_experts = Axis(name="n_experts", description="experts scored per token")
topk = Axis(name="topk", description="experts selected per token")
batch = Axis(name="batch", description="sequence length entries")
logit_rows = Axis(name="logit_rows", description="physical score rows")
width = Axis(name="width", description="scores per physical row")
rows = Axis(name="rows", description="rows in the output buffers")
decode_topk = Axis(name="topk", description="physical width of the output buffers")
packed_rows = Axis(name="packed_rows", description="row starts in a packed buffer")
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


class _TopKPerRowDecodeDefinition(Definition):
    """Give flat packed logits a two-dimensional view without changing the call's scalars."""

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        logits = call["logits"]
        if call["row_starts"] is not None and isinstance(logits, torch.Tensor) and logits.ndim == 1:
            # AKLR requires a fixed rank, so view the flat packed buffer as one row of 2D logits.
            call["logits"] = logits.unsqueeze(0)
        return call


@aiter_op(target="top_k_per_row_decode", op_version=1, version=">=0.1.30,<0.1.31", path="aiter/ops/topk.py")
class TopKPerRowDecode(Operator):
    """Select row-relative positions within each decode query's causal context."""

    name = "aiter.top_k_per_row_decode@1"
    requires = {"aiter": ">=0.1.30,<0.1.31"}
    definition = _TopKPerRowDecodeDefinition(
        description="Write top-k indices and optional scores per row, padding short rows with -1 and -inf.",
        inputs={
            "logits": Tensor(
                shape=(logit_rows, width), dtypes=(torch.float32,), description="candidate scores"
            ),
            "next_n": Scalar(type=int, description="consecutive queries per sequence"),
            "seqLens": Tensor(shape=(batch,), dtypes=(torch.int32,), description="lengths including queries"),
            "indices": Tensor(
                shape=(rows, decode_topk),
                dtypes=(torch.int32,),
                description="selected column indices",
                mutable=True,
            ),
            "numRows": Scalar(type=int, description="number of query rows to process"),
            "stride0": Scalar(type=int, description="row stride of unpacked logits"),
            "stride1": Scalar(type=int, description="column stride of unpacked logits"),
            "k": Scalar(type=int, description="positions per row", optional=True, default=2048),
            "stable": Scalar(
                type=bool,
                description="break ties by smaller index and emit in index order",
                optional=True,
                default=False,
            ),
            "values": Tensor(
                shape=(rows, decode_topk),
                dtypes=(torch.float32,),
                description="scores paired with indices",
                optional=True,
                mutable=True,
            ),
            "row_starts": Tensor(
                shape=(packed_rows,), dtypes=(torch.int32,), description="packed row offsets", optional=True
            ),
            "plane_width": Scalar(type=int, description="unpacked width of packed rows", optional=True),
        },
        outputs={},
    )
    reference = TopKPerRowDecodeReference
    baseline = TopKPerRowDecodeBaseline
    initializer = TopKPerRowDecodeInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        count, queries, k = call["numRows"], call["next_n"], call["k"]
        logits, starts = call["logits"], call["row_starts"]
        if starts is None and count <= 0:
            return True
        if queries <= 0 or count > call["seqLens"].numel() * queries:
            return False
        if k is None or k <= 0 or call["indices"].numel() < count * k:
            return False
        if starts is None:
            return count <= logits.shape[0]
        return starts.numel() == count and call["plane_width"] is not None and logits.is_contiguous()
