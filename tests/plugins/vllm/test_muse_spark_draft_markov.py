# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Markov rounds of Muse Spark's DSpark draft on vLLM to AKLR's muse_spark_draft_markov: what the route takes
and how it hands it over."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark.draft_markov import api

CALLEE = "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator._sample_markov_chain"
(MARKOV_CHAIN,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

REQS, ROUNDS, VOCAB, RANK, SLOTS = 3, 7, 32, 16, 8


class Op:
    """The op as the route sees it: dispatch's question (``reason``: None when it serves), then the call."""

    def __init__(self, reason=None):
        self.reason, self.asked, self.calls = reason, [], []

    def fallback_reason(self, *args, **kwargs):
        self.asked.append((args, kwargs))
        return self.reason

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return kwargs["out"]


@pytest.fixture
def op(monkeypatch):
    fake = Op()
    monkeypatch.setattr(api, "muse_spark_draft_markov", fake)
    return fake


def speculator():
    """vLLM's DSparkSpeculator with Muse Spark's draft, as the route reads it."""
    head = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=torch.zeros(VOCAB, RANK, dtype=torch.bfloat16)),
        markov_w2=SimpleNamespace(weight=torch.zeros(VOCAB, RANK, dtype=torch.bfloat16)),
    )
    return SimpleNamespace(
        model=SimpleNamespace(
            model=SimpleNamespace(markov_head=head), output_logit_transform_params=lambda: (0.25, 20.0)
        ),
        draft_logits=SimpleNamespace(values=torch.zeros(SLOTS, ROUNDS, VOCAB), row_mapping=None),
        temperature=torch.ones(SLOTS),
        seeds=torch.zeros(SLOTS, dtype=torch.int64),
        use_confidence_head=False,
        use_fp64_gumbel=False,
        acceptance_estimator=None,
        draft_watermarker=None,
        _d2t_scatter_index=None,
    )


def operands():
    """_sample_sequential's arguments: a request's rounds share its slot."""
    slots = torch.tensor([5, 2, -1])
    return dict(
        base_logits=torch.zeros(REQS, ROUNDS, VOCAB, dtype=torch.bfloat16),
        hidden=torch.zeros(REQS * ROUNDS, 4, dtype=torch.bfloat16),
        prev=torch.zeros(REQS, dtype=torch.int32),
        # a view of a wider buffer, as vLLM passes it
        idx_map=slots.repeat_interleave(ROUNDS).view(REQS, ROUNDS),
        sample_pos=torch.arange(REQS * ROUNDS).view(REQS, ROUNDS),
        out_tokens=torch.zeros(REQS, ROUNDS, dtype=torch.int64),
    )


def test_a_supported_call_hands_every_operand_over(op):
    spec, x = speculator(), operands()
    assert MARKOV_CHAIN(spec, **x) is None
    ((args, kwargs),) = op.calls
    head = spec.model.model.markov_head
    assert (
        args[0] is x["base_logits"] and args[1] is head.markov_w1.weight and args[2] is head.markov_w2.weight
    )
    assert args[3] is x["prev"] and args[5] is x["sample_pos"]
    assert args[4].tolist() == [5, 2, -1] and args[4].is_contiguous()
    assert args[6] is spec.temperature and args[7] is spec.seeds and args[8] is spec.draft_logits.values
    assert kwargs == dict(multiplier=0.25, soft_cap=20.0, out=x["out_tokens"])


@pytest.mark.parametrize(
    "changed",
    [
        {"use_confidence_head": True},
        {"use_fp64_gumbel": True},
        {"acceptance_estimator": object()},
        {"draft_watermarker": object()},
        {"_d2t_scatter_index": torch.zeros(VOCAB, dtype=torch.int64)},
        {"draft_logits": None},
        {
            "draft_logits": SimpleNamespace(
                values=torch.zeros(1, ROUNDS, VOCAB), row_mapping=torch.zeros(SLOTS)
            )
        },
    ],
    ids=[
        "confidence_head",
        "fp64_noise",
        "acceptance_estimator",
        "watermark",
        "reduced_draft_vocabulary",
        "greedy_drafts_keep_no_logits",
        "batch_sharded_cache",
    ],
)
def test_what_no_contract_states_goes_back_to_vllm(op, changed):
    spec = speculator()
    vars(spec).update(changed)
    assert MARKOV_CHAIN(spec, **operands()) is FallbackReason.OUT_OF_CONTRACT and op.calls == []


@pytest.mark.parametrize(
    "model",
    [
        SimpleNamespace(),
        SimpleNamespace(output_logit_transform_params=lambda: (1.0, None)),
        SimpleNamespace(output_logit_transform_params=lambda: (0.25, 20.0), has_recurrent_markov_head=True),
    ],
    ids=["a_draft_without_the_transform", "no_soft_cap", "recurrent_markov_head"],
)
def test_another_draft_model_goes_back_to_vllm(op, model):
    spec = speculator()
    spec.model = model
    assert MARKOV_CHAIN(spec, **operands()) is FallbackReason.OUT_OF_CONTRACT and op.calls == []


def test_where_the_op_declines_vllm_runs_its_loop_and_nothing_is_launched(monkeypatch):
    declined = Op(FallbackReason.NO_WORKLOAD)
    monkeypatch.setattr(api, "muse_spark_draft_markov", declined)
    x = operands()
    assert MARKOV_CHAIN(speculator(), **x) is FallbackReason.NO_WORKLOAD
    assert declined.calls == []
    # asked with the slots' shape and dtype alone: their column is not copied for a call that is not made
    ((args, _),) = declined.asked
    assert args[4].shape == (REQS,) and args[4].dtype == x["idx_map"].dtype
