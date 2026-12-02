# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""An open top on a size axis (``open_above``, ``open_top``): a call whose size lies in (open_above, open_top]
matches the open_top Point, the sizes up to open_above and past open_top stay exact; a schema claiming the open
range carries workloads at open_above and open_top."""

from pathlib import Path

import pytest

from aklr.core.contract.fastkey import FastKeyCodec
from aklr.core.contract.op import OpContract
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import axis
from tests.op_case import GEMM_KERNEL_SOURCE, OpCase

ANCHOR, TOP = 16, 64


def open_gemm(anchor=ANCHOR, top=TOP):
    """gemm@1.0 with its m axis open above ``anchor`` up to ``top``."""
    contract = ContractRegistry.default().get("gemm@1.0")
    m = contract.axes["m"].model_copy(update={"open_above": anchor, "open_top": top})
    fields = {name: getattr(contract, name) for name in OpContract.model_fields}
    return OpContract(**(fields | {"axes": {**contract.axes, "m": m}}))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(is_var=False, open_above=256, open_top=512), "var axis"),
        (dict(is_var=True, any_size=True, open_above=256, open_top=512), "any_size"),
        (dict(is_var=True, open_above=256), "both"),
        (dict(is_var=True, open_top=512), "both"),
        (dict(is_var=True, open_above=512, open_top=256), "open_above < open_top"),
        (dict(is_var=True, open_above=0, open_top=512), "within"),
        (dict(is_var=True, open_above=256, open_top=70000), "within"),
    ],
    ids=[
        "const",
        "any_size",
        "anchor_alone",
        "top_alone",
        "top_below_anchor",
        "anchor_below_lo",
        "top_past_hi",
    ],
)
def test_an_open_top_is_declared_on_a_var_size_axis_within_its_bounds(kwargs, message):
    with pytest.raises(ValueError, match=message):
        axis("Tokens.", 1, 65536, **kwargs)


def test_a_declared_open_top_keeps_its_values():
    a = axis("Tokens.", 1, 65536, is_var=True, open_above=256, open_top=512)
    assert (a.open_above, a.open_top) == (256, 512)
    assert axis("Tokens.", 1, 65536, is_var=True).open_above is None


def key_at(codec, m):
    case = OpCase.of("gemm@1.0")
    point = case.point.model_copy(update={"axes": {**case.point.axes, "m": m}})
    return codec.to_fast_key(point)


@pytest.mark.parametrize("m, matched", [(8, 8), (16, 16), (17, 64), (32, 64), (64, 64), (65, 65), (128, 128)])
def test_sizes_in_the_open_range_match_its_top(m, matched):
    codec = FastKeyCodec.from_contract(open_gemm())
    i = codec.key_names.index("m")
    key = key_at(codec, m)
    assert key[i] == m  # the call's own size, as traces and export read it
    assert codec.match_key(key)[i] == matched


def test_a_contract_without_an_open_top_matches_exactly():
    codec = FastKeyCodec.from_contract(ContractRegistry.default().get("gemm@1.0"))
    i = codec.key_names.index("m")
    assert codec.match_key(key_at(codec, 32))[i] == 32


def schema_at(contract, *ms):
    schema = OpCase.of("gemm@1.0").schema(GEMM_KERNEL_SOURCE)
    w = schema.workloads[0]
    workloads = tuple(w.model_copy(update={"axes": {**w.axes, "m": m}}) for m in ms)
    return schema.model_copy(update={"workloads": workloads})


@pytest.mark.parametrize(
    "ms, error",
    [
        ((8, 16), False),
        ((16, 64), False),
        ((16, 32, 64), False),
        ((32,), True),
        ((16, 32), True),
        ((32, 64), True),
        ((128,), False),
    ],
    ids=[
        "below_the_anchor",
        "anchor_and_top",
        "anchor_between_top",
        "between_alone",
        "no_top",
        "no_anchor",
        "past_top",
    ],
)
def test_a_schema_in_the_open_range_carries_its_anchor_and_top(ms, error):
    contract = open_gemm()
    errors = [
        e for e in contract.schema_errors(Path("x.json"), schema_at(contract, *ms)) if "open range" in e
    ]
    assert bool(errors) is error, errors
