# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.tuned_gemm.baseline import GemmA16W16Baseline
from aklr.plugins.aiter.tuned_gemm.initializer import GemmA16W16Initializer
from aklr.plugins.aiter.tuned_gemm.reference import GemmA16W16Reference

F16 = (torch.bfloat16, torch.float16)  # of the 16-bit GEMM's operands
OUT = (*F16, torch.float32)  # of the 16-bit GEMM's out: float32 too, an MoE router's logits
SCALED = ("scale_a", "scale_b", "scale_c")  # the 16-bit GEMM's inputs that only a scaled GEMM passes

m = Axis(name="m", description="tokens")
n = Axis(name="n", description="output columns")
k = Axis(name="k", description="reduction length")


class _GemmDefinition(Definition):
    """An otype of A's dtype, which sglang writes, is the default."""

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        if call["otype"] == call["A"].dtype:
            call["otype"] = None
        return call


@aiter_op(target="gemm_a16w16", op_version=1, version=">=0.1.30", path="aiter/tuned_gemm.py")
class GemmA16W16(Operator):
    """aiter's 16-bit GEMM, the one tgemm.mm calls, on operands of one dtype, out of theirs or float32."""

    name = "aiter.gemm_a16w16@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _GemmDefinition(
        description=(
            "out = A @ B.T + bias, A, B and bias of one 16-bit dtype, out of theirs or float32, every tensor"
            " contiguous. aiter's function takes more, which is left to aiter (supports): A of more than two"
            " dimensions, a B aiter marks as shuffled, scales, and a 16-bit otype other than the operands'"
            " dtype"
        ),
        inputs={
            "A": Tensor(shape=(m, k), dtypes=F16, description="activations"),
            "B": Tensor(shape=(n, k), dtypes=F16, description="weights, row-major"),
            "bias": Tensor(shape=(n,), dtypes=F16, description="added to every row", optional=True),
            "otype": Scalar(
                type=torch.dtype,
                values=OUT,
                description="dtype of out; None is A's dtype",
                optional=True,
                default=None,
            ),
            **{
                name: Tensor(
                    shape=(),
                    dtypes=(torch.float32,),
                    description="a scale of a whole tensor, of aiter's scaled GEMM; not taken here",
                    optional=True,
                )
                for name in SCALED
            },
            "out": Tensor(
                shape=(m, n),
                dtypes=OUT,
                description="where the result is written; None for a new tensor",
                optional=True,
                mutable=True,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, n),
                dtypes=OUT,
                description="A @ B.T + bias: the out given, where one is",
                mutable=True,
            )
        },
    )

    reference = GemmA16W16Reference
    baseline = GemmA16W16Baseline
    initializer = GemmA16W16Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: no scale, a B that aiter has not marked as shuffled, every
        tensor contiguous, A, B and bias of A's dtype, and otype, where it is given, A's dtype or float32,
        as is out, of otype's dtype.
        """
        if not super().supports(call):
            return False
        if any(call[name] is not None for name in SCALED) or getattr(call["B"], "is_shuffled", False):
            return False
        dtype = call["A"].dtype
        if call["otype"] not in (None, dtype, torch.float32):
            return False
        operands = [call[name] for name in ("A", "B", "bias") if call[name] is not None]
        out = call["out"]
        if out is not None and not (out.dtype == _out_dtype(call) and out.is_contiguous()):
            return False
        return all(t.dtype == dtype and t.is_contiguous() for t in operands)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """out on the meta device: A's rows by B's, in otype, None being A's dtype."""
        a, b = call["A"], call["B"]
        return {"out": torch.empty(a.shape[0], b.shape[0], dtype=_out_dtype(call), device="meta")}


def _out_dtype(call: dict[str, Any]) -> torch.dtype:
    """The dtype of the 16-bit GEMM's out: otype, None being A's dtype."""
    return call["A"].dtype if call["otype"] is None else call["otype"]
