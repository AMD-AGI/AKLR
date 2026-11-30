# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's paired routes on vLLM: the pooled rows' norm left to the experts (fused_rmsnorm_expand's route), and
the experts' route that runs the norm and the experts as one op, or vLLM's own norm and then its experts where the op
declines."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark import api

DECLARED = {declared.callee: declared.route for declared in hook.routes()}
DEFER_NORM = DECLARED["vllm.models.muse_spark.amd.model.fused_rmsnorm_expand"]
EXPERTS_APPLY = DECLARED["vllm.models.muse_spark.amd.muse_moe_runner.MuseSparkAiterExperts.apply"]
# the routes remember a layer by its norm weight's id: every weight made here stays alive, so that no id comes back
WEIGHTS = []


def layer_weight():
    WEIGHTS.append(torch.ones(4, dtype=torch.bfloat16))
    return WEIGHTS[-1]


class Experts(SimpleNamespace):
    """vLLM's MuseSparkAiterExperts as the route reads it; ``parked``: the op's output it was handed to return."""

    def _park_route_output(self, output):
        self.parked = output


class Op:
    """The op as the routes see it: dispatch's question (``reason``: None when it serves), then the call."""

    def __init__(self, reason=None):
        self.reason, self.calls = reason, []

    def fallback_reason(self, *args, **kwargs):
        return self.reason

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.reason if self.reason is not None else kwargs["out"]


def experts_of():
    """MXFP4 experts the op computes."""
    return Experts(
        moe_config=SimpleNamespace(
            hidden_dim_unpadded=4,
            intermediate_size_per_partition=8,
            intermediate_size_per_partition_unpadded=8,
            intermediate_pad=None,
        ),
        quant_config=SimpleNamespace(
            use_mxfp4_w4a4=True, w1_bias=None, w2_bias=None, w1_scale=object(), w2_scale=object()
        ),
    )


def pool(hidden_states, weight, topk=2):
    """MuseSparkMoE._pool's call of fused_rmsnorm_expand."""
    return DEFER_NORM(hidden_states, weight, 1e-6, 1.0, False, topk)


def run_experts(experts, output, hidden_states, topk_ids):
    """FusedMoEKernelModularImpl._fused_experts' call of the experts' apply."""
    return EXPERTS_APPLY(
        experts,
        output,
        hidden_states,
        object(),
        object(),
        torch.ones_like(topk_ids, dtype=torch.float32),
        topk_ids,
        SimpleNamespace(name="SILU"),
        2,
        torch.arange(2),
        None,
        None,
        object(),
        object(),
        None,
        False,
    )


def test_rows_without_a_deferred_norm_run_vllm():
    topk_ids = torch.zeros(2, 2, dtype=torch.int32)
    assert run_experts(experts_of(), None, torch.zeros(2, 4), topk_ids) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize(
    ("hidden_states", "weight", "input_scale"),
    [
        (torch.zeros(2, 4, dtype=torch.bfloat16), None, False),
        (torch.zeros(2, 4, dtype=torch.bfloat16), torch.ones(4, dtype=torch.bfloat16), True),
        (torch.zeros(2, 4), torch.ones(4, dtype=torch.bfloat16), False),
        (torch.zeros(0, 4, dtype=torch.bfloat16), torch.ones(4, dtype=torch.bfloat16), False),
    ],
    ids=["no_weight", "input_scale", "fp32_rows", "no_rows"],
)
def test_a_norm_the_op_does_not_compute_stays_with_vllm(hidden_states, weight, input_scale):
    assert DEFER_NORM(hidden_states, weight, 1e-6, 1.0, input_scale, 2) is FallbackReason.OUT_OF_CONTRACT


def test_the_pooled_rows_reach_the_op_with_their_norm(monkeypatch):
    """The norm is left to the experts: the pooled rows come back as they are, and the op takes them with the norm's
    weight, epsilon and gain, writing vLLM's output."""
    op = Op()
    monkeypatch.setattr(api, "muse_spark_moe", op)
    weight, experts = layer_weight(), experts_of()
    hidden_states = torch.zeros(2, 4, dtype=torch.bfloat16)
    output = torch.empty(4, 4, dtype=torch.bfloat16)
    topk_ids = torch.zeros(2, 2, dtype=torch.int32)
    assert pool(hidden_states, weight) is hidden_states and op.calls == []
    assert run_experts(experts, output, hidden_states, topk_ids) is None
    assert experts.parked.data_ptr() == output.data_ptr()  # vLLM returns the parked output
    ((args, kwargs),) = op.calls
    assert args[0] is hidden_states and args[1] is weight and args[2] is topk_ids
    assert args[5] is experts.quant_config.w1_scale and args[7] is experts.quant_config.w2_scale
    assert kwargs == {"eps": 1e-6, "gain_center": 1.0, "out": output}
    # the norm is taken: the same rows without one are vLLM's again
    assert run_experts(experts, output, hidden_states, topk_ids) is FallbackReason.OUT_OF_CONTRACT


def test_a_deferred_norm_lost_on_the_way_ends_the_step(monkeypatch):
    """Rows other than the pooled ones reach the experts while a norm is left to them: vLLM's
    apply would run on unnormalized rows."""
    monkeypatch.setattr(api, "muse_spark_moe", Op())
    hidden_states = torch.zeros(2, 4, dtype=torch.bfloat16)
    output = torch.empty(4, 4, dtype=torch.bfloat16)
    topk_ids = torch.zeros(2, 2, dtype=torch.int32)
    pool(hidden_states, layer_weight())
    try:
        with pytest.raises(RuntimeError, match="other than the pooled"):
            run_experts(experts_of(), output, torch.zeros(2, 4), topk_ids)
    finally:
        run_experts(experts_of(), output, hidden_states, topk_ids)  # takes the norm left


@pytest.mark.parametrize(
    ("reason", "is_remembered"),
    [(FallbackReason.NOT_MEASURED, True), (FallbackReason.NOT_WARMED, False)],
    ids=["not_measured", "not_warmed"],
)
def test_a_declined_op_runs_vllms_norm_then_its_experts(monkeypatch, reason, is_remembered):
    """A declined fused op normalizes once with the function the norm's route replaced, then hands those rows to the
    experts' apply it replaced; a refusal that does not depend on the moment keeps the layer's next rows with vLLM."""
    calls = []
    weight, experts, op = layer_weight(), experts_of(), Op(reason)
    hidden_states = torch.zeros(2, 4, dtype=torch.bfloat16)
    output = torch.empty(4, 4, dtype=torch.bfloat16)
    normalized = torch.full_like(output, 2)
    topk_ids = torch.zeros(2, 2, dtype=torch.int32)
    result = object()

    def vllms_norm(x, norm_weight, eps, gain_center, input_scale, repeats):
        calls.append("norm")
        assert x is hidden_states and norm_weight is weight
        assert (eps, gain_center, input_scale, repeats) == (1e-6, 1.0, False, 2)
        return normalized

    def vllms_experts(self, output, hidden_states, *rest):
        calls.append("experts")
        assert self is experts and hidden_states is normalized
        return result

    monkeypatch.setattr(api, "muse_spark_moe", op)
    # the functions the routes replaced, as the hook hands them back
    monkeypatch.setattr(api, "original", {DEFER_NORM: vllms_norm, EXPERTS_APPLY: vllms_experts}.get)
    assert pool(hidden_states, weight) is hidden_states and calls == []
    assert run_experts(experts, output, hidden_states, topk_ids) is result
    ((args, kwargs),) = op.calls
    assert args[0] is hidden_states and kwargs["out"] is output
    assert calls == ["norm", "experts"]
    again = pool(hidden_states, weight)
    if is_remembered:
        assert again is FallbackReason.OUT_OF_CONTRACT
    else:
        assert again is hidden_states
        run_experts(experts, output, hidden_states, topk_ids)  # takes the norm left
