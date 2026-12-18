# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from types import SimpleNamespace

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import SqnrBound, ToleranceBound


class _Reference(OpReference):
    def reference(self, **call):
        return {}


def _schema(**bounds):
    """A schema at one scenario whose tensors carry ``bounds``, by name."""
    tensors = {name: SimpleNamespace(error_bounds=((None, bound),)) for name, bound in bounds.items()}
    return SimpleNamespace(tensors=lambda: tensors)


def test_check_reports_each_failed_bound() -> None:
    y = torch.randn(64, 128, generator=torch.manual_seed(0))
    ids = torch.full((16,), 2**30 + 1, dtype=torch.int32)
    wrong_ids = ids.clone()
    wrong_ids[0] -= 1
    exact = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
    sqnr = SqnrBound(min_sqnr_db=13.0)
    schema = _schema(y=sqnr, ids=exact, scores=exact)
    outputs = {"y": y.bfloat16(), "ids": wrong_ids, "scores": y}
    expected = {"y": y, "ids": ids, "scores": y}
    failures = _Reference().check(outputs, expected, schema)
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
