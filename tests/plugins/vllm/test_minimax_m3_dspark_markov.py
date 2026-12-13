# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark draft's Markov chain route (``DSparkSpeculator._sample_markov_chain``) on a stand-in speculator: vLLM's
anchor gather and first embedding, then at each position vLLM's bias GEMM and the op, or vLLM's own statements at a
position the op does not take; vLLM's loop where the chain is not the plain one."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.minimax_m3.dspark_markov import api

N_REQS, N_SPEC, VOCAB, RANK, MAX_REQS = 3, 7, 64, 8, 5
CALLEE = "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator._sample_markov_chain"


class _Op:
    """The op's stand-in: its serving verdict, a verdict a position, and the calls it took."""

    def __init__(self, log, serving=None, declined=()):
        self.log, self.verdict, self.declined, self.calls = log, serving, declined, []

    def serving(self, **call):
        return self.verdict or SimpleNamespace(kernel="k")

    def __call__(self, **call):
        if call["step"] in self.declined:
            return FallbackReason.NOT_WARMED
        self.log.append(("op", call["step"]))
        self.calls.append(call)
        return torch.full((N_REQS, RANK), float(call["step"]), dtype=torch.bfloat16)


def _speculator(log, **changes):
    """A speculator as MiniMax-M3.1's draft makes it: the bias fused, no confidence head, a replicated cache."""
    model = SimpleNamespace(
        markov_embed=lambda prev: (
            log.append(("embed", prev.tolist())) or torch.zeros(N_REQS, RANK, dtype=torch.bfloat16)
        ),
        markov_bias=lambda embed: log.append("gemm") or torch.zeros(N_REQS, VOCAB, dtype=torch.bfloat16),
        model=SimpleNamespace(
            markov_head=SimpleNamespace(
                markov_w1=SimpleNamespace(weight=torch.zeros(VOCAB, RANK, dtype=torch.bfloat16))
            )
        ),
    )
    spec = SimpleNamespace(
        model=model,
        use_confidence_head=False,
        _fuse_markov_bias=True,
        use_fp64_gumbel=False,
        draft_logits=SimpleNamespace(
            values=torch.zeros(MAX_REQS, N_SPEC, VOCAB, dtype=torch.bfloat16), row_mapping=None
        ),
        temperature=torch.ones(MAX_REQS),
        seeds=torch.zeros(MAX_REQS, dtype=torch.int64),
        _sample_logits=lambda logits, idx, pos, i, bias: (
            log.append(("vllm_sample", i)) or torch.full((N_REQS,), 40 + i, dtype=torch.int64)
        ),
    )
    for name, value in changes.items():
        setattr(spec, name, value)
    return spec


def _chain(spec, sharded=False):
    (route,) = [r.route for r in hook.routes() if r.callee == CALLEE]
    out_tokens = torch.zeros(N_REQS, N_SPEC, dtype=torch.int64)
    result = route(
        spec,
        torch.zeros(N_REQS, N_SPEC, VOCAB, dtype=torch.bfloat16),
        torch.zeros(N_REQS * N_SPEC, 16),
        torch.arange(N_REQS * N_SPEC, dtype=torch.int32) + 100,  # the input ids: anchor r is 100 + 7 r
        torch.zeros(N_REQS, N_SPEC, dtype=torch.int64),
        torch.ones(N_REQS, N_SPEC, dtype=torch.int64),
        out_tokens,
        prev_indices=None if sharded else torch.arange(N_REQS) * N_SPEC,  # the sharded loop hands none
    )
    return result, out_tokens


@pytest.fixture
def op(monkeypatch):
    log = []
    stand_in = _Op(log)
    monkeypatch.setattr(api, "minimax_m3_dspark_markov_step", stand_in)
    return stand_in


def test_the_route_is_on_the_markov_chain_for_vllm_0_35():
    (route,) = [r for r in hook.routes() if r.callee == CALLEE]
    assert (
        route.caller == "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator._sample_sequential"
    )
    assert route.versions == ("0.35.0",)


def test_each_position_is_vllms_bias_gemm_then_the_op(op):
    spec = _speculator(op.log)
    result, _ = _chain(spec)
    # vLLM's anchor gather and first embedding once, then the GEMM and the op at each position
    assert op.log == [("embed", [100, 107, 114])] + [x for i in range(N_SPEC) for x in ("gemm", ("op", i))]
    assert result is None  # vLLM's value with no confidence head


def test_the_op_takes_the_speculators_own_buffers(op):
    spec = _speculator(op.log)
    _chain(spec)
    for call in op.calls:
        assert call["temperature"] is spec.temperature and call["seeds"] is spec.seeds
        assert call["draft_logits"] is spec.draft_logits.values
        assert call["markov_w1"] is spec.model.model.markov_head.markov_w1.weight


def test_a_position_the_op_does_not_take_runs_vllms_statements(op):
    op.declined = (3,)
    spec = _speculator(op.log)
    _, out_tokens = _chain(spec)
    assert op.log[7:10] == ["gemm", ("vllm_sample", 3), ("embed", [43, 43, 43])]
    assert out_tokens[:, 3].tolist() == [43, 43, 43]
    assert [call["step"] for call in op.calls] == [0, 1, 2, 4, 5, 6]


def test_where_the_op_does_not_serve_the_shapes_nothing_launches(op):
    op.verdict = FallbackReason.NO_WORKLOAD
    result, _ = _chain(_speculator(op.log))
    assert result is FallbackReason.NO_WORKLOAD
    assert op.log == []


@pytest.mark.parametrize(
    ("change", "sharded"),
    [
        ({}, True),
        ({"use_confidence_head": True}, False),
        ({"_fuse_markov_bias": False}, False),
        ({"use_fp64_gumbel": True}, False),
        ({"draft_logits": SimpleNamespace(values=torch.zeros(1), row_mapping=torch.zeros(1))}, False),
    ],
    ids=["sharded_loop", "confidence_head", "bias_not_fused", "fp64_noise", "sharded_cache"],
)
def test_a_chain_not_the_plain_one_is_vllms_before_anything_launches(op, change, sharded):
    result, _ = _chain(_speculator(op.log, **change), sharded)
    assert result is FallbackReason.OUT_OF_CONTRACT
    assert op.log == []


def test_a_draft_with_its_own_chain_is_vllms(op):
    spec = _speculator(op.log)
    spec.model.sample_markov_chain = lambda *args, **kwargs: None
    assert _chain(spec)[0] is FallbackReason.OUT_OF_CONTRACT


def test_the_committed_schemas_parse_at_the_drafts_graph_sizes():
    registry = ContractRegistry.default()
    schemas, errors = registry.read_schemas("aklr.plugins.vllm.models.minimax_m3.dspark_markov")
    assert errors == [] and schemas
    for _, schema in schemas:
        rows = [w.axes["n_reqs"] for w in schema.workloads]
        assert rows == [*range(1, 33), *range(34, 97, 2)]  # vLLM 0.35's draft graphs at max_num_seqs 96
