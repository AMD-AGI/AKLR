# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``OpReference.check``: every bounded tensor judged, its measures read to the host once."""

import math
from types import SimpleNamespace

import torch
from torch.overrides import TorchFunctionMode

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import SqnrBound, ToleranceBound

# the calls that wait for a device's values on the host
_HOST_READS = {
    torch.Tensor.item,
    torch.Tensor.tolist,
    torch.Tensor.__bool__,
    torch.Tensor.__int__,
    torch.Tensor.__float__,
    torch.Tensor.__index__,
    torch.Tensor.nonzero,
    torch.nonzero,
}


class _CountHostReads(TorchFunctionMode):
    """Counts the host reads of tensor values, boolean-mask indexing included."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        index = args[1] if func is torch.Tensor.__getitem__ else None
        indices = index if isinstance(index, tuple) else (index,)
        is_mask = any(torch.is_tensor(i) and i.dtype == torch.bool for i in indices)
        self.count += func in _HOST_READS or is_mask
        return func(*args, **(kwargs or {}))


class _Reference(OpReference):
    def reference(self, **call):
        return {}


def _schema(**bounds):
    """A schema at one scenario whose tensors carry ``bounds``, by name."""
    tensors = {name: SimpleNamespace(error_bounds=((None, bound),)) for name, bound in bounds.items()}
    return SimpleNamespace(tensors=lambda: tensors)


def test_check_reads_every_measure_to_the_host_once() -> None:
    """Three outputs, one past its bound: check reports it as compare does, after one host read."""
    y = torch.randn(64, 128, generator=torch.manual_seed(0))
    ids = torch.full((16,), 2**30 + 1, dtype=torch.int32)
    wrong_ids = ids.clone()
    wrong_ids[0] -= 1
    exact = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
    sqnr = SqnrBound(min_sqnr_db=13.0)
    schema = _schema(y=sqnr, ids=exact, scores=exact)
    outputs = {"y": y.bfloat16(), "ids": wrong_ids, "scores": y}
    expected = {"y": y, "ids": ids, "scores": y}
    with _CountHostReads() as reads:
        failures = _Reference().check(outputs, expected, schema)
    assert reads.count == 1
    assert failures == {"ids": exact.compare(wrong_ids, ids)[1]}
    assert failures["ids"].startswith("violation_fraction 0.0625,")


def test_sqnr_skips_matching_non_finite_values() -> None:
    """An infinity both sides hold is left out of the SQNR, which the finite elements decide."""
    y = torch.tensor([math.inf, 1.0, 1.0, 1.0], dtype=torch.float64)
    actual = torch.tensor([math.inf, 1.1, 1.0, 1.0], dtype=torch.float64)
    failures = _Reference().check({"y": actual}, {"y": y}, _schema(y=SqnrBound(min_sqnr_db=30.0)))
    assert failures == {"y": "sqnr 24.8 dB (min 30 dB), 0 non-finite mismatches"}


def test_counts_past_float32_stay_exact() -> None:
    """2**24 + 1 NaNs against zeros: the count of non-finite mismatches, odd and past float32's
    exact integers, is reported exactly."""
    nans = torch.full((2**24 + 1,), math.nan)
    exact = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
    failures = _Reference().check({"y": nans}, {"y": torch.zeros_like(nans)}, _schema(y=exact))
    assert failures["y"].endswith(" 16777217 non-finite mismatches")
