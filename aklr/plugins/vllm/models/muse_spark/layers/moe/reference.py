# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import DistReference
from aklr.core.operator.criteria import FP4_SNR
from aklr.core.operator.reference import Correctness
from aklr.plugins.vllm.models.muse_spark.layers.moe_experts.reference import MuseSparkExpertsReference
from aklr.plugins.vllm.models.muse_spark.layers.moe_front.reference import (
    TIE,
    expert_scores,
    ranked,
    route_weights,
)
from aklr.plugins.vllm.models.muse_spark.layers.moe_tail.reference import (
    MuseSparkMoETailReference,
    check_on_every_rank,
)


class MuseSparkMoEBlockReference(DistReference):
    """The MoE of the references of its parts: the pooler and the routing, this rank's experts, the finalize,
    the sum over the ranks and the unpooler, with vLLM's roundings.
    """

    # As the experts': a pooled value two right kernels round apart may take another fp4 code
    criteria = {"out": {torch.bfloat16: FP4_SNR}}

    def run(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        call = _by_name(args, kwargs)
        ids = ranked(_scores(call) + call["expert_bias"]).indices[:, : call["top_k"]]
        return _output(call, ids)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, but a token whose last expert and the next have biased scores within TIE is judged
        by the output of whichever of the two is nearer to the kernel's.
        """
        out, right, k = actual["out"], expected["out"], expected["top_k"]
        order = ranked(_scores(expected) + expected["expert_bias"])
        if out.shape == right.shape and k < order.values.shape[1]:
            last, following = order.values[:, k - 1], order.values[:, k]
            tied = last - following <= TIE * (1 + last.abs())
            # every rank has the same inputs, so all of them come here or none
            if bool(tied.any()):
                ids = order.indices[:, :k].clone()
                ids[tied, k - 1] = order.indices[tied, k]
                other = _output(expected, ids)
                nearer = _distance(out, other) < _distance(out, right)
                expected = expected | {"out": torch.where((tied & nearer).unsqueeze(-1), other, right)}
        return check_on_every_rank(super().check(actual, expected), actual, ("out",))


def _by_name(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    names = (
        "hidden_states router_weight expert_bias pooler_weight pre_norm_weight expert_mask w1 w1_scale w2"
        " w2_scale post_norm_weight unpooler_weight top_k division_eps route_scale pre_eps pre_gain_center"
        " post_eps post_gain_center"
    ).split()
    return dict(zip(names, args, strict=False)) | kwargs


def _scores(call: dict[str, Any]) -> torch.Tensor:
    return expert_scores(call["hidden_states"], call["router_weight"])


def _output(call: dict[str, Any], ids: torch.Tensor) -> torch.Tensor:
    """The MoE's output with the experts ids for each token."""
    hidden_states = call["hidden_states"]
    pooled = (hidden_states.float() @ call["pooler_weight"].float().T).to(hidden_states.dtype)
    weights = route_weights(_scores(call), ids, call["division_eps"], call["route_scale"])
    routed = MuseSparkExpertsReference().run(
        pooled,
        call["pre_norm_weight"],
        ids.to(torch.int32),
        call["expert_mask"],
        call["w1"],
        call["w1_scale"],
        call["w2"],
        call["w2_scale"],
        call["pre_eps"],
        call["pre_gain_center"],
    )
    return MuseSparkMoETailReference().run(
        routed,
        weights,
        call["post_norm_weight"],
        call["unpooler_weight"],
        call["post_eps"],
        call["post_gain_center"],
    )


def _distance(out: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    return (out.double() - other.double()).square().sum(-1)
