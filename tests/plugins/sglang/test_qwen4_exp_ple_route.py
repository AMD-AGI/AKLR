# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Qwen3.8 PLE layer's forward route (sglang 1.0.0's qwen4_exp) on stand-ins: a packed prefill takes the short
convolution op on the gated value and its normalized copy, with the layer's state slots, int32 offsets and tracking
slots, and pads its rows to the physical count; the op's fallback before the lookup leaves the layer to sglang
untouched; a fallback after the gate runs sglang's own tail; verify, decode, sequence-parallel rows and CUDA stay
sglang's."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.qwen4_exp import api

TARGET = "sglang.srt.models.qwen4_exp.Qwen4ExpPLELayer.forward"
(PLE_FORWARD,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

ROWS, PHYSICAL, HC, HIDDEN, SEQS = 6, 8, 2, 4, 2
CHANNELS = HC * HIDDEN


class Mode:
    def __init__(self, verify=False):
        self.verify = verify

    def is_target_verify(self):
        return self.verify


class Op:
    """The op's api: takes every call unless told otherwise, records what it was handed."""

    def __init__(self, reason=None, result=None):
        self.reason, self.result, self.asked, self.calls = reason, result, [], []

    def fallback_reason(self, **kwargs):
        self.asked.append(kwargs)
        return self.reason

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.result is not None:
            return self.result
        return torch.full_like(kwargs["x"], 7.0)


class Projection:
    def __init__(self, width):
        self.width, self.inputs = width, []

    def __call__(self, x):
        self.inputs.append(x)
        return torch.ones(x.shape[0], self.width, dtype=torch.bfloat16), None


class Layer:
    """A Qwen4ExpPLELayer as the route reads it: its lookup counts calls, its norms are the identity."""

    def __init__(self, conv_state):
        self.layer_id, self.hc_count, self.hidden_size = 2, HC, HIDDEN
        self.ple_embedding = Embedding()
        self.key_proj, self.value_proj = Projection(CHANNELS), Projection(HIDDEN)
        self.norm_key = self.norm_query = self.norm_conv = "norm"
        self.conv1d = SimpleNamespace(weight=torch.ones(CHANNELS, 1, 4, dtype=torch.bfloat16))
        self.conv_state = conv_state
        self.native_tails = []
        self._prefetch_state = None

    def _apply_ple_norm(self, norm, x):
        return x.reshape(*x.shape[:-1], HC, HIDDEN) if x.shape[-1] != HIDDEN else x

    def _short_conv(self, x, forward_batch, batch):
        self.native_tails.append(x)
        return torch.zeros_like(x)


class Embedding:
    enable_ple_fusion = True

    def __init__(self):
        self.calls = 0

    def __call__(self, batch, forward_batch):
        self.calls += 1
        return torch.ones(ROWS, 16, dtype=torch.bfloat16)


class Router:
    def __init__(self, conv_state):
        self.conv_state, self.reads = conv_state, []

    def read(self, layer_id, part):
        self.reads.append((layer_id, part))
        view = SimpleNamespace(layer_cache=lambda view_layer_id: self.conv_state)
        return SimpleNamespace(view=view, view_layer_id=0)


def batch_of(verify=False, packed=True, fast=False):
    return SimpleNamespace(
        mode=Mode(verify),
        use_decode_fast_path=fast,
        physical_tokens=PHYSICAL,
        processed_tokens=ROWS,
        valid_tokens=torch.ones(ROWS, dtype=torch.bool),
        state_indices=torch.tensor([3, 1]),
        query_start_loc=torch.tensor([0, 4, ROWS]) if packed else None,
    )


@pytest.fixture
def sglang(monkeypatch):
    """sglang 1.0.0's qwen4_exp and its gate kernels as stand-ins; returns what they saw."""
    state = SimpleNamespace(sp=False, track=None, gates=[], fusable=True)
    conv_state = torch.zeros(9, CHANNELS, 9, dtype=torch.bfloat16)
    router = Router(conv_state)
    state.router, state.conv_state = router, conv_state

    def pad(x, total):
        out = x.new_zeros((total, *x.shape[1:]))
        out[: x.shape[0]] = x
        return out

    def fused_gate(key, query, value):
        state.gates.append(key)
        return torch.ones_like(key)

    modules = {
        "sglang.srt.models.qwen4_exp": {
            "SHORT_CONV_PART": "short_conv",
            "get_token_to_kv_pool": lambda: SimpleNamespace(layer_router=router),
            "layernorm_sp": SimpleNamespace(runs_sp=lambda mode: state.sp),
            "_get_ple_forward_mode": lambda forward_batch: "extend",
            "_ple_track_targets": lambda forward_batch, batch: state.track,
            "_pad_token_rows": pad,
        },
        "sglang.kernels.ops.elementwise.qwen4_gate": {
            "can_fuse_qwen4_gate_reduce": lambda key, query, value: state.fusable,
            "fused_qwen4_gate_reduce": fused_gate,
        },
    }
    for name, attrs in modules.items():
        stand_in = ModuleType(name)
        stand_in.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, stand_in)
    models = ModuleType("sglang.srt.models")
    models.qwen4_exp = sys.modules["sglang.srt.models.qwen4_exp"]
    monkeypatch.setitem(sys.modules, "sglang.srt.models", models)
    monkeypatch.setattr(torch.version, "hip", "7.2")
    return state


@pytest.fixture
def op(monkeypatch):
    made = Op()
    monkeypatch.setattr(api, "ple_short_conv", made)
    return made


def forward(layer, batch):
    return PLE_FORWARD(layer, torch.zeros(PHYSICAL, CHANNELS, dtype=torch.bfloat16), "forward batch", batch)


def test_the_route_takes_sglangs_parameters():
    import inspect

    assert list(inspect.signature(PLE_FORWARD).parameters) == [
        "self",
        "hidden_states",
        "forward_batch",
        "batch",
    ]


def test_a_packed_prefill_takes_the_op(sglang, op):
    layer = Layer(sglang.conv_state)
    output = forward(layer, batch_of())
    (call,) = op.calls
    assert call["x"].shape == call["residual"].shape == (ROWS, CHANNELS)
    assert call["conv_state"] is sglang.conv_state and call["weight"] is layer.conv1d.weight
    assert torch.equal(call["state_indices"], torch.tensor([3, 1]))
    assert call["query_start_loc"].dtype == torch.int32
    assert torch.equal(call["query_start_loc"], torch.tensor([0, 4, ROWS], dtype=torch.int32))
    assert call["state_storage"] == "row_major"
    # no tracking: every sequence's tracking slot is the never-written slot 0
    assert torch.equal(call["track_indices"], torch.zeros(SEQS, dtype=torch.int64))
    # the op's rows, then zeros up to the physical count
    assert output.shape == (PHYSICAL, CHANNELS)
    assert torch.equal(output[:ROWS], torch.full((ROWS, CHANNELS), 7.0, dtype=torch.bfloat16))
    assert not output[ROWS:].any()
    assert layer.ple_embedding.calls == 1 and not layer.native_tails
    assert sglang.router.reads == [(2, "short_conv")]
    assert len(sglang.gates) == 1


def test_tracking_hands_the_slots_and_boundaries_as_int64(sglang, op):
    sglang.track = (torch.tensor([0, 5], dtype=torch.int32), torch.tensor([0, 2], dtype=torch.int32))
    forward(Layer(sglang.conv_state), batch_of())
    (call,) = op.calls
    assert torch.equal(call["track_indices"], torch.tensor([0, 5]))
    assert call["track_indices"].dtype == call["track_offsets"].dtype == torch.int64
    assert torch.equal(call["track_offsets"], torch.tensor([0, 2]))


def test_a_strided_state_pool_is_named(sglang, op):
    arena = torch.zeros(9, CHANNELS * 9 + 8, dtype=torch.bfloat16)
    pool = arena[:, : CHANNELS * 9].view(9, CHANNELS, 9)
    sglang.router.conv_state = pool
    forward(Layer(pool), batch_of())
    (call,) = op.calls
    assert call["state_storage"] == "strided_rows"


def test_the_gate_runs_sglangs_torch_ops_where_its_kernel_declines(sglang, op):
    sglang.fusable = False
    forward(Layer(sglang.conv_state), batch_of())
    assert not sglang.gates
    (call,) = op.calls
    assert call["residual"].shape == (ROWS, CHANNELS)


def test_the_ops_fallback_leaves_the_layer_to_sglang(sglang, op):
    op.reason = FallbackReason.NO_SCHEMA
    layer = Layer(sglang.conv_state)
    assert forward(layer, batch_of()) is FallbackReason.NO_SCHEMA
    assert layer.ple_embedding.calls == 0 and not op.calls and not layer.key_proj.inputs


def test_a_decline_after_the_gate_runs_sglangs_tail(sglang, monkeypatch):
    monkeypatch.setattr(api, "ple_short_conv", Op(result=FallbackReason.NOT_WARMED))
    layer = Layer(sglang.conv_state)
    output = forward(layer, batch_of())
    (conv_input,) = layer.native_tails
    assert conv_input.shape == (ROWS, CHANNELS)
    # forward's tail: the gated value (the stand-in gate's ones) plus sglang's convolution (zeros), padded
    assert torch.equal(output[:ROWS], torch.ones(ROWS, CHANNELS, dtype=torch.bfloat16))
    assert not output[ROWS:].any()


@pytest.mark.parametrize("case", ["verify", "not_packed", "decode_fast_path", "sequence_parallel", "cuda"])
def test_other_rows_stay_on_sglang(sglang, op, monkeypatch, case):
    batch = batch_of(verify=case == "verify", packed=case != "not_packed", fast=case == "decode_fast_path")
    sglang.sp = case == "sequence_parallel"
    if case == "cuda":
        monkeypatch.setattr(torch.version, "hip", None)
    layer = Layer(sglang.conv_state)
    assert forward(layer, batch) is FallbackReason.OUT_OF_CONTRACT
    assert not op.asked and layer.ple_embedding.calls == 0
