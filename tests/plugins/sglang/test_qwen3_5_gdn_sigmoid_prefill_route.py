# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Qwen3.5 GDN route's prefill of a Qwen3.8 layer (sigmoid output gate, BF16 checkpoint, three
value heads a key head), on stand-ins of sglang 1.0.0: the sigmoid-gate prefill op, handed sglang's
projections and the layer's state pools, its BF16 rows into out_proj's own forward. A sequence
whose prefix-cache snapshot is its final state has the snapshot taken as sglang takes it. An FP32
checkpoint, LoRA, a gate before the norm, another norm group or a snapshot inside a sequence stay
on sglang."""

import enum
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.qwen3_5 import api

TARGET = "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward"
(GDN_FORWARD,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

ROWS, HEADS, KEY_HEADS, DIM = 6, 6, 2, 128
CONV = 2 * KEY_HEADS * DIM + HEADS * DIM


class ForwardMode(enum.Enum):
    DECODE = 1
    EXTEND = 2
    TARGET_VERIFY = 3


class Op:
    """An op's api: takes every call, records what it was handed."""

    def __init__(self, result, ask=None):
        self.result, self.ask, self.asked, self.calls = result, ask, 0, []

    def fallback_reason(self, **kwargs):
        self.asked += 1
        return self.ask

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class Linear:
    """out_proj: Quark's per-token FP8 linear, which quantizes the BF16 rows it is handed."""

    def __init__(self):
        self.inputs = []

    def __call__(self, x):
        self.inputs.append(x)
        return "out_proj output", None


class Backend(SimpleNamespace):
    """sglang's linear attention backend, recording the prefix-cache snapshots it is told to take."""

    def _track_mamba_state_extend(self, *args):
        self.tracked.append(args)


class Layer:
    def __init__(self):
        self.out_proj = Linear()
        self.attn = SimpleNamespace(
            activation="silu", layer_id=3, head_k_dim=DIM, conv_weights=torch.zeros(CONV, 4)
        )
        self.norm = SimpleNamespace(
            activation="sigmoid", eps=1e-6, weight=torch.zeros(DIM), norm_before_gate=True, group_size=None
        )
        self.head_v_dim = DIM
        self.A_log, self.dt_bias = torch.zeros(HEADS), torch.zeros(HEADS)
        self.projections = (
            torch.randn(ROWS, CONV + HEADS * DIM).to(torch.bfloat16),
            torch.randn(ROWS, 2 * HEADS).to(torch.bfloat16),
        )

    def _forward_input_proj(self, hidden_states):
        return self.projections


@pytest.fixture
def sglang(monkeypatch):
    """sglang 1.0.0's modules the route imports, as stand-ins; returns its attention backend."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    cache = SimpleNamespace(
        conv=[torch.zeros(9, CONV, 3, dtype=torch.bfloat16)],
        temporal=torch.zeros(9, HEADS, DIM, DIM, dtype=torch.bfloat16),
    )
    backend = Backend(
        tracked=[],
        forward_metadata=SimpleNamespace(
            mamba_cache_indices=torch.tensor([4, 7], dtype=torch.int32),
            has_mamba_track_mask=False,
            query_start_loc=torch.tensor([0, 2, ROWS], dtype=torch.int32),
        ),
        state_layer_cache=lambda layer_id: cache,
        mis_metadata=None,
        cache=cache,
        lora=SimpleNamespace(enable_lora=False),
    )
    modules = {
        "sglang.srt.model_executor.forward_batch_info": {"ForwardMode": ForwardMode},
        "sglang.srt.model_executor.forward_context": {
            "get_attn_backend": lambda: SimpleNamespace(linear_attn_backend=backend)
        },
        "sglang.srt.runtime_context": {"get_lora": lambda: backend.lora},
    }
    for name, attrs in modules.items():
        stand_in = ModuleType(name)
        stand_in.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, stand_in)
    return backend


@pytest.fixture
def ops(monkeypatch):
    """The sigmoid-gate prefill op and the SiLU-gate ones, each taking every call."""
    sigmoid = Op(torch.zeros(ROWS, HEADS, DIM, dtype=torch.bfloat16))
    others = Op(None), Op(None)
    monkeypatch.setattr(api, "gdn_prefill_sigmoid_gate", sigmoid, raising=False)
    monkeypatch.setattr(api, "gdn_prefill_group_fp8_quant", others[0])
    monkeypatch.setattr(api, "gdn_prefill", others[1])
    return sigmoid, others


def prefill(layer):
    # two sequences of 2 and 4 tokens, the second continuing a cached prefix
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        logical_forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=[2, 4],
        batch_size=2,
        extend_prefix_lens=torch.tensor([0, 5], dtype=torch.int32),
    )
    return GDN_FORWARD(layer, torch.zeros(ROWS, 2560, dtype=torch.bfloat16), batch), batch


def test_a_sigmoid_gate_layer_prefills_on_the_sigmoid_gate_op(sglang, ops):
    """The sigmoid-gate op alone, handed sglang's projections, the layer's pools, the sequences'
    slots, boundaries and longest length; out_proj takes its BF16 rows, a row a token."""
    sigmoid, others = ops
    layer = Layer()
    assert prefill(layer)[0] == "out_proj output"
    assert sigmoid.asked == 1 and all(op.asked == 0 and not op.calls for op in others)
    (call,) = sigmoid.calls
    assert call["projected_qkvz"] is layer.projections[0] and call["projected_ba"] is layer.projections[1]
    assert call["delta_state"] is sglang.cache.temporal and call["conv_state"] is sglang.cache.conv[0]
    assert call["cache_indices"].tolist() == [4, 7] and call["cu_seqlens"].tolist() == [0, 2, ROWS]
    assert call["has_initial_state"].tolist() == [False, True] and call["max_seq_len"] == 4
    assert call["conv_bias"].shape == (CONV,) and not call["conv_bias"].any()
    (projected,) = layer.out_proj.inputs
    assert projected.shape == (ROWS, HEADS * DIM) and projected.dtype == torch.bfloat16
    assert not sglang.tracked


def track(sglang, inside=False, recompute=False):
    """The second sequence's snapshot into slot 8: its last three tokens' Q/K/V into the conv pool,
    its final state into the state pool (``inside``: a state inside the sequence instead)."""
    none = torch.zeros(0, dtype=torch.int64)
    vars(sglang.forward_metadata).update(
        has_mamba_track_mask=True,
        track_conv_indices=torch.tensor([[3, 4, 5]]),
        conv_states_mask_indices=torch.tensor([8]),
        track_ssm_h_src=torch.tensor([1]) if inside else none,
        track_ssm_recompute_dst=torch.tensor([8]) if recompute else None,
    )


def test_a_final_state_snapshot_is_taken_as_sglang_takes_it(sglang, ops):
    """A tracked sequence whose snapshot is its final state: the snapshot's conv history is the
    Q/K/V projections of its last three tokens, written before the op; sglang's backend then
    copies the final state, handed no per-chunk states."""
    sigmoid, _ = ops
    track(sglang)
    layer = Layer()
    out, batch = prefill(layer)
    assert out == "out_proj output" and len(sigmoid.calls) == 1
    history = layer.projections[0][3:6, :CONV].transpose(0, 1)
    assert torch.equal(sglang.cache.conv[0][8], history)
    assert not sglang.cache.conv[0][:8].any()
    ((tracked_batch, states, pool, metadata),) = sglang.tracked
    assert tracked_batch is batch and states is None
    assert pool is sglang.cache.temporal and metadata is sglang.forward_metadata


@pytest.mark.parametrize("change", ["inside", "recompute"])
def test_a_snapshot_inside_a_sequence_stays_on_sglang(sglang, ops, change):
    """A snapshot of a state inside a sequence, which the op does not hand out: sglang's own path,
    before any op, projection or snapshot."""
    sigmoid, _ = ops
    track(sglang, **{change: True})
    layer = Layer()
    assert prefill(layer)[0] is FallbackReason.OUT_OF_CONTRACT
    assert sigmoid.asked == 0 and not sglang.tracked and not sglang.cache.conv[0].any()


@pytest.mark.parametrize("change", ["fp32_checkpoint", "lora", "gate_before_norm", "norm_group", "conv"])
def test_other_sigmoid_gate_layers_stay_on_sglang(sglang, ops, change):
    """An FP32 checkpoint, LoRA, a gate before the norm, a norm over another group or another
    convolution activation: sglang's own path, before any op or projection runs."""
    sigmoid, others = ops
    layer = Layer()
    if change == "fp32_checkpoint":
        sglang.cache.temporal = sglang.cache.temporal.float()
    elif change == "lora":
        sglang.lora.enable_lora = True
    elif change == "gate_before_norm":
        layer.norm.norm_before_gate = False
    elif change == "norm_group":
        layer.norm.group_size = DIM // 2
    else:
        layer.attn.activation = "swish"
    assert prefill(layer)[0] is FallbackReason.OUT_OF_CONTRACT
    assert all(op.asked == 0 and not op.calls for op in (sigmoid, *others))
    assert not layer.out_proj.inputs
