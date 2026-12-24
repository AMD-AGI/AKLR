# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The routes of mla_pad_fp8: pad_heads serves the op only inside sglang's fp8 MLA prefill, at the measured rows."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest
import torch
from torch.overrides import TorchFunctionMode

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.mla_pad_fp8 import api
from aklr.plugins.sglang.layers.mla_pad_fp8.contract import MLA_PAD_FP8

BACKEND = "sglang.srt.layers.attention.aiter_backend.AiterAttnBackend"
(PREFILL,) = (
    declared.route for declared in hook.routes() if declared.target == f"{BACKEND}._mla_fp8_prefill_attn_ps"
)
(PAD,) = (declared.route for declared in hook.routes() if declared.target == f"{BACKEND}.pad_heads")


def pad_heads(self, x, padded):
    """sglang 1.0.0's."""
    return x.repeat(1, -(-padded // x.shape[1]), 1)[:, :padded, :].contiguous()


@pytest.fixture
def backend(monkeypatch):
    """sglang's aiter backend module, as far as the routes read it."""
    module = None
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.layers",
        "sglang.srt.layers.attention",
        "sglang.srt.layers.attention.aiter_backend",
    ):
        parent, module = module, ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
        if parent is not None:
            setattr(parent, name.rpartition(".")[2], module)
    module.fp8_dtype = torch.float8_e4m3fn
    return module


@pytest.fixture
def served(monkeypatch):
    """The op's calls, each answered by the contract's reference."""
    calls = []

    def op(x, out=None):
        calls.append(x)
        return MLA_PAD_FP8.reference.reference(x=x)["out"]

    op.fallback_reason = lambda x, out=None: None
    monkeypatch.setattr(api, "mla_pad_fp8", op)
    return calls


def values(rows, heads=12, dim=128):
    return (
        (torch.arange(rows * heads * dim) % 65536)
        .to(torch.int16)
        .view(torch.bfloat16)
        .reshape(rows, heads, dim)
    )


def in_prefill(q, *operands):
    """What the padding of ``operands`` returns inside sglang's prefill of the query ``q``."""
    got = []

    def orig(self, q, k, v, layer, ps):
        got.extend(PAD(pad_heads, self, x, 16) for x in operands)

    PREFILL(orig, None, q, None, None, None, None)
    return got


def same_bytes(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


@pytest.mark.parametrize("rows", [8192, 16384])
def test_in_the_prefill_the_op_stands_for_the_padding_and_the_cast(backend, served, rows):
    q = values(rows)
    (out,) = in_prefill(q, q)
    assert len(served) == 1
    assert same_bytes(out, pad_heads(None, q, 16).to(torch.float8_e4m3fn))


def test_a_value_slice_of_a_wider_projection_reaches_the_op_dense(backend, served):
    v = values(8192, dim=256)[..., 128:]
    (out,) = in_prefill(v, v)
    assert served[0].is_contiguous()
    assert same_bytes(out, pad_heads(None, v, 16).to(torch.float8_e4m3fn))


def test_outside_the_prefill_pad_heads_is_sglangs(backend, served):
    x = values(8192)
    out = PAD(pad_heads, None, x, 16)
    assert not served and out.dtype == torch.bfloat16 and out.shape == (8192, 16, 128)


@pytest.mark.parametrize("rows", [1, 4096, 8193])
def test_other_row_counts_stay_with_sglang(backend, served, rows):
    q = values(rows)
    (out,) = in_prefill(q, q)
    assert not served and out.dtype == torch.bfloat16


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x.float(),
        lambda x: x.to(torch.float8_e4m3fn),
        lambda x: x[..., :120],
        lambda x: x.repeat(1, 2, 1)[:, :16],
    ],
    ids=["float32", "already-fp8", "a-head-not-of-16-values", "16-heads"],
)
def test_other_operands_stay_with_sglang(backend, served, change):
    q = values(8192)
    in_prefill(q, change(q))
    assert not served


@pytest.mark.parametrize("prefill_rows, rows", [(4096, 8192), (8192, 4096)])
def test_both_the_prefill_and_the_operand_have_to_be_of_measured_rows(backend, served, prefill_rows, rows):
    in_prefill(values(prefill_rows), values(rows))
    assert not served


def test_a_padding_to_another_head_count_or_of_another_rank_stays_with_sglang(backend, served):
    x = values(8192)

    def orig(self, q, k, v, layer, ps):
        PAD(pad_heads, self, x, 32)
        PAD(lambda self, x, padded: x, self, x[..., None], 16)

    PREFILL(orig, None, x, None, None, None, None)
    assert not served


def test_another_fp8_of_the_backend_stays_with_sglang(backend, served):
    backend.fp8_dtype = torch.float8_e4m3fnuz
    q = values(8192)
    in_prefill(q, q)
    assert not served


def test_a_declined_call_pads_as_sglang(backend, monkeypatch):
    monkeypatch.setattr(api, "mla_pad_fp8", lambda x, out=None: FallbackReason.OUT_OF_CONTRACT)
    q = values(8192)
    (out,) = in_prefill(q, q)
    assert same_bytes(out, pad_heads(None, q, 16))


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


def test_a_value_slice_is_not_copied_for_a_call_the_op_declines(backend, monkeypatch):
    asked, got = [], []

    def op(x, out=None):
        raise AssertionError("served")

    op.fallback_reason = lambda x, out=None: asked.append(x) or FallbackReason.DISABLED
    monkeypatch.setattr(api, "mla_pad_fp8", op)
    v = values(8192, dim=256)[..., 128:]

    def sglangs(self, x, padded):
        got.append((x, list(ran.names)))

    def orig(self, q, k, v, layer, ps):
        PAD(sglangs, self, v, 16)

    with _Ran() as ran:
        PREFILL(orig, None, v, None, v, None, None)

    ((x, before),) = got
    assert x is v
    assert "as_strided" in before and not _LAUNCHES & set(before)
    (standin,) = asked
    assert standin.shape == v.shape and standin.dtype == v.dtype and standin.is_contiguous()
    assert standin.data_ptr() == v.data_ptr()


def test_the_stand_in_is_keyed_as_the_copy_it_stands_for(backend, monkeypatch):
    fast_key = FastKeyFnGenerator(FastKeyCodec.from_contract(MLA_PAD_FP8), None).generate()
    keys = []

    def op(x, out=None):
        keys.append(fast_key(dict(x=x, out=None)))
        return MLA_PAD_FP8.reference.reference(x=x)["out"]

    op.fallback_reason = lambda x, out=None: keys.append(fast_key(dict(x=x, out=None)))
    monkeypatch.setattr(api, "mla_pad_fp8", op)
    v = values(8192, dim=256)[..., 128:]
    assert fast_key(dict(x=v, out=None)) is None
    in_prefill(v, v)
    assert len(keys) == 2 and keys[0] is not None and keys[0] == keys[1]


def test_the_mark_ends_with_a_prefill_that_raised(backend, served):
    def orig(self, q, k, v, layer, ps):
        raise RuntimeError("inside")

    with pytest.raises(RuntimeError, match="inside"):
        PREFILL(orig, None, values(8192), None, None, None, None)
    PAD(pad_heads, None, values(8192), 16)
    assert not served
