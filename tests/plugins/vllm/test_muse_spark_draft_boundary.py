# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The backbone of Muse Spark's DSpark draft on vLLM (CPU): between a sublayer's output and the next sublayer's
input vLLM's draft layer runs a post-norm, the gated residual add, a cast and the next input norm as calls of
their own. The route runs the backbone's own sequence with each of those boundaries as one
muse_spark_draft_boundary call: after a layer's attention (into its feed-forward) and after its feed-forward
(into the next layer's attention, or the draft's final norm). A boundary the op declines is vLLM's own calls; a
draft whose boundaries no contract states is vLLM's forward."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark.draft_boundary import api

CALLEE = "vllm.models.muse_spark.common.dspark.MuseSparkDSparkModel.forward"
(FORWARD,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

ROWS, HIDDEN, LAYERS = 3, 8, 2
BF16, FP32 = torch.bfloat16, torch.float32


class Op:
    """The op as the route sees it: it adds 1 to the stream in place and answers the stream's rows + 0.5 in
    bf16, or, for the calls numbered in ``declined``, a fallback reason."""

    def __init__(self):
        self.calls, self.declined = [], ()

    def __call__(self, branch, stream, alpha, beta, pre_weight, **kwargs):
        index = len(self.calls)
        self.calls.append(SimpleNamespace(branch=branch, stream=stream, alpha=alpha, beta=beta,
                                          pre_weight=pre_weight, kwargs=kwargs))  # fmt: skip
        if index in self.declined:
            return FallbackReason.NOT_MEASURED
        stream += 1
        return (stream + 0.5).to(BF16)


@pytest.fixture
def op(monkeypatch):
    fake = Op()
    monkeypatch.setattr(api, "muse_spark_draft_boundary", fake)
    return fake


class Norm:
    """vLLM's MuseSparkRMSNorm as the route reads it; called, it answers its input + ``step`` (in ``out_dtype``)
    and keeps the call."""

    def __init__(self, step, weight=True, before=False, eps=1e-5, gain=0.0):
        self.step, self.calls = step, []
        self.has_weight = weight
        self.weight = torch.full((HIDDEN,), float(step), dtype=BF16) if weight else None
        self.applies_weight_before_norm = before
        self.variance_epsilon, self.fused_gain_center = eps, gain
        self.variance_size_override, self.hidden_size = None, HIDDEN

    def __call__(self, x, out_dtype=None):
        self.calls.append((x, out_dtype))
        return (x.float() + self.step).to(out_dtype or x.dtype)


class Gate:
    """vLLM's MuseSparkNormPreservingResidualConnection, its coefficients materialized unless ``ready`` is
    False; called, it answers stream + branch in float32."""

    def __init__(self, value, ready=True):
        self.alpha = torch.full((HIDDEN,), float(value), dtype=FP32)
        self.beta = torch.full((HIDDEN,), float(value) + 0.5, dtype=FP32)
        self._coefficients_ready = ready
        self.calls = []

    def __call__(self, stream, branch):
        self.calls.append((stream, branch))
        return stream + branch.float()


class Attention:
    """A draft layer's attention: it answers its input + 16 in bf16 and keeps the call."""

    def __init__(self, step):
        self.pre_qkv_proj_norm, self.calls = Norm(step), []

    def __call__(self, positions, hidden_states):
        self.calls.append((positions, hidden_states))
        return (hidden_states.float() + 16).to(BF16)


class FeedForward:
    """A draft layer's feed-forward: it answers its input + 32 in bf16 and keeps the call."""

    def __init__(self):
        self.calls = []

    def __call__(self, x):
        self.calls.append(x)
        return (x.float() + 32).to(BF16)


def draft():
    """vLLM's MuseSparkDSparkModel as the route reads it: LAYERS layers, token i embeds to a row of i."""
    layers = [
        SimpleNamespace(
            self_attn=Attention(10 * index + 1),
            post_attn_norm=Norm(10 * index + 2, weight=False, eps=1e-8),
            add_attn=Gate(10 * index + 3),
            pre_ffn_norm=Norm(10 * index + 4),
            feed_forward=FeedForward(),
            post_ffn_norm=Norm(10 * index + 5, before=True, eps=1e-8, gain=0.25),
            add_ffn=Gate(10 * index + 6),
        )
        for index in range(LAYERS)
    ]
    return SimpleNamespace(
        specialized_draft=None,
        layers=layers,
        norm=Norm(9),
        config=SimpleNamespace(residual_dtype=FP32),
        default_dtype=BF16,
        embed_input_ids=lambda ids: ids.to(BF16)[:, None].expand(-1, HIDDEN).contiguous(),
    )


IDS = torch.arange(ROWS, dtype=torch.int32)
POSITIONS = torch.arange(ROWS)


def test_each_boundary_of_the_backbone_is_one_op_call(op):
    model = draft()

    out = FORWARD(model, IDS, POSITIONS)

    assert len(op.calls) == 2 * LAYERS
    first = model.layers[0]
    # the first layer's input norm is vLLM's: of the stream rounded to the draft's dtype
    ((normed_in, out_dtype),) = first.self_attn.pre_qkv_proj_norm.calls
    assert normed_in.dtype == BF16 and out_dtype == BF16
    assert torch.equal(normed_in.float(), IDS.float()[:, None].expand(-1, HIDDEN))
    for index, layer in enumerate(model.layers):
        after_attention, after_feed = op.calls[2 * index], op.calls[2 * index + 1]
        # after the attention: its output, the attention's gate, into the feed-forward's input norm
        assert after_attention.alpha is layer.add_attn.alpha and after_attention.beta is layer.add_attn.beta
        assert after_attention.pre_weight is layer.pre_ffn_norm.weight
        assert after_attention.kwargs == dict(
            post_weight=None, post_eps=1e-8, post_gain=0.0, pre_eps=1e-5, pre_gain=0.0
        )
        # after the feed-forward: its output scaled by the post-norm's weight, into the next layer's input norm
        following = model.layers[index + 1].self_attn.pre_qkv_proj_norm if index + 1 < LAYERS else model.norm
        assert after_feed.alpha is layer.add_ffn.alpha and after_feed.beta is layer.add_ffn.beta
        assert after_feed.pre_weight is following.weight
        assert after_feed.kwargs == dict(
            post_weight=layer.post_ffn_norm.weight, post_eps=1e-8, post_gain=0.25, pre_eps=1e-5, pre_gain=0.0
        )
        assert len(layer.self_attn.calls) == 1 and len(layer.feed_forward.calls) == 1
        # none of vLLM's own boundary modules ran
        for module in (
            layer.post_attn_norm,
            layer.add_attn,
            layer.pre_ffn_norm,
            layer.post_ffn_norm,
            layer.add_ffn,
        ):
            assert module.calls == []
    assert model.norm.calls == []
    # one stream, updated in place by every call; the result is the last call's answer
    assert all(call.stream is op.calls[0].stream for call in op.calls)
    assert op.calls[0].stream.dtype == FP32
    assert torch.equal(out.float(), op.calls[0].stream + 0.5) and out.dtype == BF16


def test_the_sublayers_run_on_the_ops_answers(op):
    model = draft()

    FORWARD(model, IDS, POSITIONS)

    first, second = model.layers
    stream0 = IDS.float()[:, None].expand(-1, HIDDEN)
    # attention of layer 0: vLLM's input norm (+1) of the stream
    positions, attn_in = first.self_attn.calls[0]
    assert positions is POSITIONS and torch.equal(attn_in.float(), stream0 + 1)
    assert torch.equal(op.calls[0].branch.float(), stream0 + 17)
    # the op's first answer (stream + 1, then + 0.5) is the feed-forward's input
    assert torch.equal(first.feed_forward.calls[0].float(), stream0 + 1.5)
    assert torch.equal(op.calls[1].branch.float(), stream0 + 33.5)
    # its second answer is the next layer's attention input
    assert torch.equal(second.self_attn.calls[0][1].float(), stream0 + 2.5)


def test_a_boundary_the_op_declines_is_vllms_own_calls(op):
    model = draft()
    op.declined = (1,)

    out = FORWARD(model, IDS, POSITIONS)

    first, second = model.layers
    assert len(op.calls) == 2 * LAYERS
    # layer 0's boundary after the feed-forward: vLLM's post-norm, gate and the next layer's input norm
    ((branch, _),) = first.post_ffn_norm.calls
    assert branch is op.calls[1].branch
    ((stream, normed),) = first.add_ffn.calls
    assert stream is op.calls[1].stream and torch.equal(normed.float(), branch.float() + 5)
    ((rounded, out_dtype),) = second.self_attn.pre_qkv_proj_norm.calls
    assert rounded.dtype == BF16 and out_dtype == BF16
    # the boundaries after it are the op's again, on vLLM's new stream
    assert op.calls[2].stream is not op.calls[1].stream and op.calls[3].stream is op.calls[2].stream
    assert first.post_attn_norm.calls == [] and second.post_ffn_norm.calls == []
    assert out.dtype == BF16


def test_the_last_boundary_declined_ends_in_vllms_final_norm(op):
    model = draft()
    op.declined = (2 * LAYERS - 1,)

    out = FORWARD(model, IDS, POSITIONS)

    ((rounded, out_dtype),) = model.norm.calls
    assert rounded.dtype == BF16 and out_dtype is None
    assert torch.equal(out.float(), rounded.float() + 9)


def test_embeddings_passed_in_the_streams_dtype_are_not_written(op):
    model = draft()
    embeds = torch.ones(ROWS, HIDDEN, dtype=FP32)

    FORWARD(model, None, POSITIONS, embeds)

    assert torch.equal(embeds, torch.ones(ROWS, HIDDEN))
    assert op.calls[0].stream is not embeds


@pytest.mark.parametrize(
    "case",
    [
        "specialized_draft",
        "plain_residual",
        "coefficients_not_ready",
        "scalar_alpha",
        "weight_after_the_post_norm",
        "input_norm_without_weight",
        "variance_of_a_part",
        "another_stream_dtype",
        "another_compute_dtype",
        "no_layers",
    ],
)
def test_a_draft_whose_boundaries_no_contract_states_is_vllms_forward(op, case):
    model = draft()
    layer = model.layers[1]
    if case == "specialized_draft":
        model.specialized_draft = object()
    elif case == "plain_residual":
        layer.add_ffn = lambda stream, branch: stream + branch
    elif case == "coefficients_not_ready":
        layer.add_attn = Gate(13, ready=False)
    elif case == "scalar_alpha":
        layer.add_attn.alpha = 1.0
    elif case == "weight_after_the_post_norm":
        layer.post_ffn_norm.applies_weight_before_norm = False
    elif case == "input_norm_without_weight":
        layer.pre_ffn_norm.has_weight, layer.pre_ffn_norm.weight = False, None
    elif case == "variance_of_a_part":
        model.norm.variance_size_override = HIDDEN // 2
    elif case == "another_stream_dtype":
        model.config.residual_dtype = BF16
    elif case == "another_compute_dtype":
        model.default_dtype = torch.float16
    else:
        model.layers = []

    assert FORWARD(model, IDS, POSITIONS) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []
