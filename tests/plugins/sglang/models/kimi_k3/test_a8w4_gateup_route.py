# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route on SGLang's _gateup: which calls it takes, what it hands the op, and that it reads no tensor's data."""

from types import SimpleNamespace

import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang.models.kimi_k3 import a8w4_gateup_route as route
from aklr.plugins.sglang.models.kimi_k3.a8w4_gateup import api as gateup_api

TOKENS, K, E, INTER, ROWS = 16384, 3584, 896, 384, 319488


def _call(device="meta", block_m=64, **changed):
    """SGLang's call of _gateup at K3's shapes, every operand bytes, as quant_mxfp8 and the sort leave them."""
    make = lambda *shape, dtype=torch.uint8: torch.empty(shape, dtype=dtype, device=device)  # noqa: E731
    tensors = dict(
        a=make(TOKENS, K),
        a_scale=make(TOKENS, K // 32),
        w13=make(E, 2 * INTER, K // 2),
        w13_scale=make(E * 2 * INTER, K // 32),
        sorted_ids=make(ROWS, dtype=torch.int32),
        expert_ids=make(ROWS // 64, dtype=torch.int32),
        num_valid=make(2, dtype=torch.int32),
    )
    tensors.update(changed)
    return tensors, dict(block_m=block_m, beta=4.0, linear_beta=25.0)


class _Op:
    """Stands for the dispatched op: records its calls, and declines with ``reason`` where one is given."""

    def __init__(self, reason=None):
        self.reason, self.calls = reason, []

    def fallback_reason(self, **call):
        return self.reason

    def __call__(self, **call):
        self.calls.append(call)


def _run(monkeypatch, op, tensors, scalars):
    seen = []
    monkeypatch.setattr(gateup_api, "kimi_k3_a8w4_gateup", op)

    def orig(*args, **kwargs):
        seen.append((args, kwargs))
        return "sglang's own"

    return route.gateup(orig, *tensors.values(), **scalars), seen


def test_a_served_call_gets_fresh_outputs_that_alias_no_input(monkeypatch):
    tensors, scalars = _call()
    op = _Op()
    out, seen = _run(monkeypatch, op, tensors, scalars)
    assert not seen and len(op.calls) == 1
    inter, inter_scale = out
    assert inter.shape == (ROWS, INTER) and inter.dtype == torch.uint8
    assert inter_scale.shape == (ROWS, INTER // 32) and inter_scale.dtype == torch.uint8
    call = op.calls[0]
    assert call["w13"].is_shuffled and call["w13"].dtype == torch.float4_e2m1fn_x2
    assert call["a"].dtype == torch.float8_e4m3fn and call["a_scale"].dtype == torch.float8_e8m0fnu
    assert call["w13_scale"].dtype == torch.float8_e8m0fnu
    assert not hasattr(tensors["w13"], "is_shuffled")  # SGLang's own tensor is left as it is


def test_on_real_memory_the_outputs_are_new_buffers(monkeypatch):
    tensors, scalars = _call(
        device="cpu",
        a=torch.zeros(64, 256, dtype=torch.uint8),
        a_scale=torch.zeros(64, 8, dtype=torch.uint8),
        w13=torch.zeros(32, 256, 128, dtype=torch.uint8),
        w13_scale=torch.zeros(32 * 256, 8, dtype=torch.uint8),
        sorted_ids=torch.zeros(64, dtype=torch.int32),
        expert_ids=torch.zeros(1, dtype=torch.int32),
        num_valid=torch.tensor([64, 64], dtype=torch.int32),
    )
    out, _ = _run(monkeypatch, _Op(), tensors, scalars)
    held = {t.untyped_storage().data_ptr() for t in tensors.values()}
    assert {t.untyped_storage().data_ptr() for t in out}.isdisjoint(held)


def test_a_call_the_op_declines_is_sglangs_as_it_came(monkeypatch):
    tensors, scalars = _call()
    out, seen = _run(monkeypatch, _Op(FallbackReason.NO_WORKLOAD), tensors, scalars)
    assert out == "sglang's own" and len(seen) == 1
    args, kwargs = seen[0]
    assert all(given is held for given, held in zip(args, tensors.values(), strict=True))
    assert kwargs == scalars


def test_other_calls_go_to_sglang_before_the_op_is_asked(monkeypatch):
    op = SimpleNamespace()  # asking it anything would fail
    base, scalars = _call()

    def strided(name):
        held = base[name]
        wide = torch.empty((*held.shape[:-1], held.shape[-1] + 16), dtype=held.dtype, device="meta")
        return _call(**{name: wide[..., : held.shape[-1]]})

    def deeper(name):
        return _call(**{name: base[name][None]})

    for tensors, other in (
        _call(block_m=32),
        *(strided(name) for name in ("a", "a_scale", "w13", "w13_scale")),
        *(deeper(name) for name in ("a", "a_scale", "w13", "w13_scale")),
        (base, dict(scalars, beta=8.0)),
        (base, dict(scalars, linear_beta=30.0)),
    ):
        out, seen = _run(monkeypatch, op, tensors, other)
        assert out == "sglang's own" and len(seen) == 1


def test_a_decline_at_the_call_itself_is_sglangs(monkeypatch):
    class Unwarmed(_Op):
        def __call__(self, **call):
            super().__call__(**call)
            return FallbackReason.NOT_WARMED

    tensors, scalars = _call()
    op = Unwarmed()
    out, seen = _run(monkeypatch, op, tensors, scalars)
    assert out == "sglang's own" and len(seen) == 1 and len(op.calls) == 1
