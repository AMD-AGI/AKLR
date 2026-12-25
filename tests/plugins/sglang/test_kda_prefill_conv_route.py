# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which calls of sglang's KDA prefill convolution the kimi_k3_sgl_kda_prefill_conv route takes."""

from types import SimpleNamespace

import pytest
import torch
from torch.overrides import TorchFunctionMode

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.kda_prefill_conv import api
from aklr.plugins.sglang.layers.kda_prefill_conv.contract import KIMI_K3_SGL_KDA_PREFILL_CONV

BACKEND = "sglang.srt.layers.attention.linear.kda_backend.KDAAttnBackend"
(CONVOLVE,) = (
    declared.route for declared in hook.routes() if declared.target == f"{BACKEND}._convolve_prefill"
)
QDIM = 256
DIM = 3 * QDIM


def _projection(rows=16, wide=DIM + 64, dtype=torch.bfloat16, start=0):
    return torch.zeros(rows, wide, dtype=dtype)[:, start : start + DIM]


def _pool(dtype=torch.bfloat16, wide=DIM):
    """The state pool as sglang hands it over: the transposed view of its lines."""
    return torch.zeros(4, 3, wide, dtype=dtype).transpose(-1, -2)


def _call(
    *, q=QDIM, k=None, bias=None, mixed_qkv=None, weight=None, states=None, lines=..., prefix=..., offsets=2
):
    layer = SimpleNamespace(
        q_dim=q,
        k_dim=q if k is None else k,
        v_dim=q,
        bias=bias,
        conv_weights=torch.zeros(3 * q, 4) if weight is None else weight,
    )
    batch = SimpleNamespace(extend_prefix_lens=torch.zeros(1, dtype=torch.int32) if prefix is ... else prefix)
    return api.takes(
        layer,
        batch,
        _projection() if mixed_qkv is None else mixed_qkv,
        _pool() if states is None else states,
        torch.arange(1, dtype=torch.int32) if lines is ... else lines,
        torch.zeros(offsets, dtype=torch.int32),
    )


def test_the_route_takes_a_column_slice_of_the_fused_projection():
    assert _call() is None


@pytest.mark.parametrize(
    "changed, why",
    [
        ({"bias": torch.zeros(DIM)}, "bias"),
        ({"q": 128}, "plane widths"),
        ({"k": 2 * QDIM}, "plane widths"),
        ({"mixed_qkv": _projection()[..., None]}, "projection shape or dtype"),
        ({"mixed_qkv": _projection()[:, : 2 * QDIM]}, "projection shape or dtype"),
        ({"mixed_qkv": _projection(dtype=torch.float32)}, "projection shape or dtype"),
        ({"mixed_qkv": _projection(rows=0)}, "projection rows"),
        ({"mixed_qkv": torch.zeros(DIM, 16, dtype=torch.bfloat16).T}, "projection rows"),
        ({"mixed_qkv": _projection(wide=DIM + 4)}, "projection rows"),
        ({"mixed_qkv": torch.zeros(16, 2 * DIM, dtype=torch.bfloat16)[:, ::2]}, "projection rows"),
        ({"mixed_qkv": _projection(start=1)}, "projection rows"),
        ({"weight": torch.zeros(DIM, 4, dtype=torch.float64)}, "weight"),
        ({"weight": torch.zeros(DIM, 3)}, "weight"),
        ({"weight": torch.zeros(4, DIM).T}, "weight"),
        ({"lines": None}, "no state lines"),
        ({"prefix": None}, "no state lines"),
        ({"states": _pool(dtype=torch.float32)}, "state pool"),
        ({"states": _pool(wide=DIM + 8)}, "state pool"),
        ({"states": torch.zeros(4, DIM, 3, dtype=torch.bfloat16)}, "state pool"),
        ({"offsets": 3}, "sequence tables"),
        ({"prefix": torch.zeros(2, dtype=torch.int32)}, "sequence tables"),
    ],
)
def test_the_route_leaves_sglang_every_other_call(changed, why):
    assert _call(**changed) == why


def test_the_route_leaves_a_captured_step_to_sglang(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert _call() == "graph capture"


def test_a_call_that_is_not_the_routes_reaches_no_op(monkeypatch):
    op = SimpleNamespace()  # asking it anything would fail
    out, _ = _convolve(monkeypatch, op, bias=torch.zeros(DIM))
    assert out is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize("rows, sequences", [(16, 1), (32, 2), (1, 1)])
def test_the_call_the_route_forms_is_inside_the_contract(monkeypatch, rows, sequences):
    fast_key = FastKeyFnGenerator(FastKeyCodec.from_contract(KIMI_K3_SGL_KDA_PREFILL_CONV), None).generate()
    keys = []

    def ask(**call):
        keys.append(fast_key(call))
        return call["output"]

    ask.fallback_reason = lambda **call: None
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill_conv", ask)
    layer = SimpleNamespace(q_dim=QDIM, k_dim=QDIM, v_dim=QDIM, bias=None, conv_weights=torch.zeros(DIM, 4))
    per = rows // sequences
    starts = torch.tensor([i * per for i in range(sequences)] + [rows], dtype=torch.int32)
    backend = SimpleNamespace(forward_metadata=SimpleNamespace(query_start_loc=starts))
    batch = SimpleNamespace(extend_prefix_lens=torch.zeros(sequences, dtype=torch.int32))
    mixed_qkv = torch.zeros(rows, DIM + 64, dtype=torch.bfloat16)[:, :DIM]
    states = torch.zeros(4, 3, DIM, dtype=torch.bfloat16).transpose(-1, -2)

    planes = CONVOLVE(backend, layer, batch, mixed_qkv, states, torch.arange(sequences, dtype=torch.int64))

    assert keys[0] is not None
    assert [tuple(plane.shape) for plane in planes] == [(rows, QDIM)] * 3


class _Op:
    """Stands for the dispatched op: records what it is asked and what it is given."""

    def __init__(self, reason=None, at_the_call=None):
        self.reason, self.at_the_call, self.asked, self.calls = reason, at_the_call, [], []

    def fallback_reason(self, **call):
        self.asked.append(call)
        return self.reason

    def __call__(self, **call):
        self.calls.append(call)
        if self.at_the_call is not None:
            return self.at_the_call
        for i, plane in enumerate(call["output"]):
            plane.fill_(i + 1)
        return call["output"]


# the tensor methods of these routes that launch a kernel on a GPU tensor
_LAUNCHES = {"to", "contiguous", "clone", "copy_", "repeat", "gt", "__gt__"}


class _Ran(TorchFunctionMode):
    """The names of the torch functions and tensor methods that are called."""

    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.names.append(func.__name__)
        return func(*args, **(kwargs or {}))


def _convolve(monkeypatch, op, *, wide=DIM + 64, prefix_lens=(0, 7), rows=32, bias=None):
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill_conv", op)
    sequences = len(prefix_lens)
    per = rows // sequences
    layer = SimpleNamespace(q_dim=QDIM, k_dim=QDIM, v_dim=QDIM, bias=bias, conv_weights=torch.zeros(DIM, 4))
    starts = torch.tensor([i * per for i in range(sequences)] + [rows], dtype=torch.int64)
    backend = SimpleNamespace(forward_metadata=SimpleNamespace(query_start_loc=starts))
    batch = SimpleNamespace(extend_prefix_lens=torch.tensor(prefix_lens, dtype=torch.int64))
    mixed_qkv = torch.zeros(rows, wide, dtype=torch.bfloat16)[:, :DIM]
    pool = torch.zeros(4, 3, DIM, dtype=torch.bfloat16)
    lines = torch.arange(sequences, dtype=torch.int64) + 2
    out = CONVOLVE(backend, layer, batch, mixed_qkv, pool.transpose(-1, -2), lines)
    return out, SimpleNamespace(layer=layer, mixed_qkv=mixed_qkv, pool=pool, starts=starts, lines=lines)


def test_the_op_gets_sglangs_tensors_and_returns_q_then_k_then_v(monkeypatch):
    op = _Op()
    planes, held = _convolve(monkeypatch, op)
    (call,) = op.calls
    assert [int(plane[0, 0].item()) for plane in planes] == [1, 2, 3]
    assert call["mixed_qkv"] is held.mixed_qkv and call["conv_weight"] is held.layer.conv_weights
    assert call["conv_state"].shape == (4, 3, DIM) and call["conv_state"].data_ptr() == held.pool.data_ptr()
    assert call["cache_indices"].dtype == torch.int32 and call["cache_indices"].tolist() == [2, 3]
    assert call["query_start_loc"].dtype == torch.int32
    assert call["query_start_loc"].tolist() == held.starts.tolist()
    assert call["has_initial_state"].tolist() == [False, True]
    assert call["output"].shape == (3, 32, QDIM)


@pytest.mark.parametrize("wide, storage", [(DIM + 64, "strided_rows"), (DIM, "row_major")])
def test_the_storage_the_op_is_told_is_the_projections(monkeypatch, wide, storage):
    op = _Op()
    _convolve(monkeypatch, op, wide=wide)
    assert op.asked[0]["storage"] == storage and op.calls[0]["storage"] == storage


def test_a_declined_call_launches_nothing(monkeypatch):
    op = _Op(FallbackReason.NOT_MEASURED)
    with _Ran() as ran:
        out, held = _convolve(monkeypatch, op)
    assert out is FallbackReason.NOT_MEASURED and not op.calls
    # views and unfilled buffers only: nothing is converted or compared
    assert "new_empty" in ran.names and not _LAUNCHES & set(ran.names)


def test_the_op_is_asked_about_the_call_it_is_then_given(monkeypatch):
    fast_key = FastKeyFnGenerator(FastKeyCodec.from_contract(KIMI_K3_SGL_KDA_PREFILL_CONV), None).generate()
    op = _Op()
    _convolve(monkeypatch, op)
    asked, given = fast_key(op.asked[0]), fast_key(op.calls[0])
    assert asked is not None and asked == given
    assert op.asked[0]["output"] is op.calls[0]["output"]


def test_a_decline_at_the_call_itself_is_returned(monkeypatch):
    op = _Op(at_the_call=FallbackReason.NOT_WARMED)
    out, _ = _convolve(monkeypatch, op)
    assert out is FallbackReason.NOT_WARMED
