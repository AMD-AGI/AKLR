# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""How a tensor the kernel writes is compared with the reference: its error bound, and the common
bounds contracts choose from."""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field

from ._dtypes import DType
from ._frozen_model import FrozenModel

if TYPE_CHECKING:
    from torch import Tensor


class ErrorBound(FrozenModel):
    """One ``error_bounds`` item: how a tensor the kernel writes is compared with the reference."""

    kind: str

    def compare(self, actual: Tensor, expected: Tensor) -> tuple[bool, str]:
        """Whether ``actual`` is within the bound of ``expected``, the reference's, both in the
        tensor's dtype, and the measures that decide it, in one line."""
        (measures,) = read_measures([self.measure(actual, expected)])
        return self.judge(measures, actual, expected)

    @abstractmethod
    def measure(self, actual: Tensor, expected: Tensor) -> Tensor:
        """The measures that decide ``compare``, a 1-D float64 tensor on the tensors' device (a
        count, at most a tensor's size, is exact in it): ``read_measures`` reads them."""

    @abstractmethod
    def judge(self, measures: list[float], actual: Tensor, expected: Tensor) -> tuple[bool, str]:
        """``compare``'s result from the values of ``measure(actual, expected)``."""


def read_measures(measures: Sequence[Tensor]) -> list[list[float]]:
    """The values of each of ``measures``, 1-D float64 tensors, read to the host once per device."""
    import torch

    by_device: dict[torch.device, list[int]] = {}
    for position, tensor in enumerate(measures):
        by_device.setdefault(tensor.device, []).append(position)
    values: list[list[float]] = [[] for _ in measures]
    for positions in by_device.values():
        flat = torch.cat([measures[p] for p in positions]).tolist()
        for p in positions:
            values[p], flat = flat[: len(measures[p])], flat[len(measures[p]) :]
    return values


class ToleranceBound(ErrorBound):
    """Every element within B = absolute_tolerance + relative_tolerance * |y| of y, the reference
    (both 0: equal); where y is not finite, the same non-finite value: torch's ``isclose`` with
    ``equal_nan``."""

    kind: Literal["tolerance"] = "tolerance"
    absolute_tolerance: Annotated[float, Field(ge=0.0)]
    relative_tolerance: Annotated[float, Field(ge=0.0)]

    def measure(self, actual, expected):
        import torch

        # integers as integers: float32 holds an int exactly only up to 2**24
        a, y = (t.float() if t.is_floating_point() else t.long() for t in (actual, expected))
        atol, rtol = self.absolute_tolerance, self.relative_tolerance
        is_close = torch.isclose(a, y, rtol=rtol, atol=atol, equal_nan=True)
        finite = a.isfinite() & y.isfinite()
        error = (a - y).abs()
        multiples = (error / (atol + rtol * y.abs())).masked_fill(error == 0, 0.0)
        # a multiple is at least 0, so the non-finite elements, at 0, leave the finite ones' peak
        peak = multiples.masked_fill(~finite, 0.0).amax() if multiples.numel() else multiples.new_zeros(())
        # each to float64 first: stacked with the float32 peak, a count would round past 2**24
        return torch.stack([m.double() for m in ((~is_close).sum(), (~is_close & ~finite).sum(), peak)])

    def judge(self, measures, actual, expected):
        import torch

        n_violations, n_nonfinite_mismatches, peak = int(measures[0]), int(measures[1]), measures[2]
        size = torch.broadcast_shapes(actual.shape, expected.shape).numel()
        # a count over the size: a float32 mean misses the exact fraction
        violation_fraction = n_violations / size if size else 0.0
        return not n_violations, (
            f"violation_fraction {violation_fraction:.3g}, peak_bound_multiple "
            f"{peak:.3g}, {n_nonfinite_mismatches} non-finite mismatches"
        )


class SqnrBound(ErrorBound):
    """The whole tensor at an SQNR of at least min_sqnr_db: 20 * log10(||y|| / ||actual - y||), y
    the reference, over the elements where both are finite (equal: inf; an all-zero y allows no
    noise); where y is not finite, the same non-finite value."""

    kind: Literal["sqnr"] = "sqnr"
    min_sqnr_db: float

    def measure(self, actual, expected):
        import torch

        # float64: a difference or a square of float32 values can pass float32's range
        a, y = actual.double().contiguous(), expected.double().contiguous()
        kept = a.isfinite() & y.isfinite()
        # elsewhere both must hold the same value, NaN matching NaN
        mismatches = (~kept & (a != y) & ~(a.isnan() & y.isnan())).sum()
        # where every element is kept, these row-major tensors hold what masking would select, in
        # its order, so their norms are the masked ones bit for bit; an expected that must
        # broadcast is masked, which raises
        signal = y if y.shape == kept.shape else y[kept]
        return torch.stack((mismatches.double(), kept.all().double(), (a - y).norm(), signal.norm()))

    def judge(self, measures, actual, expected):
        import torch

        mismatches, is_all_kept, noise, signal = int(measures[0]), bool(measures[1]), measures[2], measures[3]
        if not is_all_kept:
            a, y = actual.double(), expected.double()
            kept = a.isfinite() & y.isfinite()
            noise, signal = torch.stack(((a - y)[kept].norm(), y[kept].norm())).tolist()
        is_within = noise <= signal * 10 ** (-self.min_sqnr_db / 20) and not mismatches
        if not noise:
            sqnr_db = math.inf
        elif not signal:
            sqnr_db = -math.inf
        else:
            sqnr_db = 20 * math.log10(signal / noise)
        return (
            is_within,
            f"sqnr {sqnr_db:.3g} dB (min {self.min_sqnr_db:g} dB), {mismatches} non-finite mismatches",
        )


ErrorBoundUnion = Annotated[ToleranceBound | SqnrBound, Field(discriminator="kind")]


# The common bounds, Primus-Turbo's (tests/pytorch): an output that needs others writes its own.
# get_tolerances (test_utils.py): atol = rtol, by the output's dtype
_TOLERANCES = {
    DType.FLOAT32: 1e-4,
    DType.BFLOAT16: 1e-2,
    DType.FLOAT16: 1e-2,
    DType.FLOAT8_E4M3FN: 1e-1,
    DType.FLOAT8_E5M2: 1e-1,
}


def tolerance(*dtypes: DType) -> ToleranceBound:
    """The common atol and rtol of an output of any of ``dtypes``, which must share them."""
    values = {_TOLERANCES[DType(d)] for d in dtypes}
    if len(values) != 1:
        raise ValueError(f"{dtypes} have no common tolerance")
    (value,) = values
    return ToleranceBound(absolute_tolerance=value, relative_tolerance=value)


# the SNR floors of its op tests: test_grouped_gemm, test_gemm_fp8, test_gemm_fp4, test_attention,
# test_fused_mega_moe_fp8 and test_grouped_mlp_fp4
GEMM_BF16_SNR = SqnrBound(min_sqnr_db=45.0)
GEMM_FP16_SNR = SqnrBound(min_sqnr_db=50.0)
GEMM_FP8_E4M3_SNR = SqnrBound(min_sqnr_db=25.0)
GEMM_FP8_E5M2_SNR = SqnrBound(min_sqnr_db=20.0)
GEMM_FP4_SNR = SqnrBound(min_sqnr_db=10.0)
ATTENTION_FP8_SNR = SqnrBound(min_sqnr_db=20.0)
MOE_MXFP8_SNR = SqnrBound(min_sqnr_db=20.0)
MOE_MXFP4_SNR = SqnrBound(min_sqnr_db=10.0)
