# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.gemm.baseline import (
    GemmA8W8BlockscaleBaseline,
    GemmA8W8BlockscaleBpreshuffleBaseline,
    GemmA16W16Baseline,
)
from aklr.plugins.aiter.gemm.initializer import (
    GemmA8W8BlockscaleBpreshuffleInitializer,
    GemmA8W8BlockscaleInitializer,
    GemmA16W16Initializer,
)
from aklr.plugins.aiter.gemm.reference import (
    GemmA8W8BlockscaleBpreshuffleReference,
    GemmA8W8BlockscaleReference,
    GemmA16W16Reference,
)

FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
SCALE = (torch.float32, torch.float8_e8m0fnu)
F16 = (torch.bfloat16, torch.float16)  # of the fp8 GEMMs' out, and of the 16-bit GEMM's operands
OUT = (*F16, torch.float32)  # of the 16-bit GEMM's out: float32 too, an MoE router's logits
SCALED = ("scale_a", "scale_b", "scale_c")  # the 16-bit GEMM's inputs that only a scaled GEMM passes

m = Axis(name="m", description="tokens")
n = Axis(name="n", description="output columns")
k = Axis(name="k", description="reduction length")
n_blocks = Axis(name="n_blocks", description="ceil(n / 128): one scale per 128 rows of WQ")
k_blocks = Axis(name="k_blocks", description="ceil(k / 128): one scale per 128 values along k")


@aiter_op(target="gemm_a8w8_blockscale_bpreshuffle", op_version=2, version=">=0.1.30")
class GemmA8W8BlockscaleBpreshuffle(Operator):
    """aiter's fp8 GEMM with block scales, on a weight shuffled beforehand."""

    name = "aiter.gemm_a8w8_blockscale_bpreshuffle@2"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(
        description=(
            "out = (XQ * x_scale) @ (WQ * w_scale).T, a scale per 1 x 128 block of XQ and per"
            " 128 x 128 block of WQ; WQ is preshuffled"
        ),
        inputs={
            "XQ": Tensor(shape=(m, k), dtypes=FP8, description="activations"),
            "WQ": Tensor(
                shape=(n, k),
                dtypes=FP8,
                description="weights, shuffled by shuffle_weight(w, layout=(16, 16))",
            ),
            "x_scale": Tensor(
                shape=(m, k_blocks),
                dtypes=SCALE,
                description=(
                    "scale per 1 x 128 block of XQ, the dtype of w_scale. Its bytes are column-major,"
                    " whatever its strides: sglang passes fp32 ones as a column-major view, vLLM as a"
                    " contiguous tensor; e8m0 ones are always contiguous"
                ),
            ),
            "w_scale": Tensor(
                shape=(n_blocks, k_blocks),
                dtypes=SCALE,
                description=(
                    "scale per 128 x 128 block of WQ, the dtype of x_scale; e8m0 ones need n % 128 == 0"
                ),
            ),
            "dtype": Scalar(
                type=torch.dtype,
                values=F16,
                description="dtype of out",
                optional=True,
                default=torch.bfloat16,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, n), dtypes=F16, description="(XQ * x_scale) @ (WQ * w_scale).T", mutable=True
            )
        },
    )

    reference = GemmA8W8BlockscaleBpreshuffleReference
    baseline = GemmA8W8BlockscaleBpreshuffleBaseline
    initializer = GemmA8W8BlockscaleBpreshuffleInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _out(call)


@aiter_op(target="gemm_a8w8_blockscale", op_version=1, version=">=0.1.30")
class GemmA8W8Blockscale(Operator):
    """aiter's fp8 GEMM with block scales."""

    name = "aiter.gemm_a8w8_blockscale@1"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(
        description=(
            "out = (XQ * x_scale) @ (WQ * w_scale).T, a scale per 1 x 128 block of XQ and per"
            " 128 x 128 block of WQ; WQ as it is, row-major"
        ),
        inputs={
            "XQ": Tensor(shape=(m, k), dtypes=FP8, description="activations"),
            "WQ": Tensor(
                shape=(n, k),
                dtypes=FP8,
                description=(
                    "weights, read through their strides: vLLM pads each row by 256 bytes, so a row is"
                    " k + 256 from the last"
                ),
            ),
            "x_scale": Tensor(
                shape=(m, k_blocks),
                dtypes=(torch.float32,),
                description="scale per 1 x 128 block of XQ, row-major: vLLM passes a contiguous tensor",
            ),
            "w_scale": Tensor(
                shape=(n_blocks, k_blocks),
                dtypes=(torch.float32,),
                description="scale per 128 x 128 block of WQ",
            ),
            "dtype": Scalar(
                type=torch.dtype,
                values=F16,
                description="dtype of out",
                optional=True,
                default=torch.bfloat16,
            ),
            "isBpreshuffled": Scalar(
                type=bool,
                values=(False,),
                description="WQ shuffled, which aiter runs its asm kernel on; not taken here",
                optional=True,
                default=False,
            ),
            "split_k": Scalar(
                type=int,
                description="how many parts aiter splits k into; None with fp32 scales, which aiter asserts",
                optional=True,
                default=None,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, n), dtypes=F16, description="(XQ * x_scale) @ (WQ * w_scale).T", mutable=True
            )
        },
    )

    reference = GemmA8W8BlockscaleReference
    baseline = GemmA8W8BlockscaleBaseline
    initializer = GemmA8W8BlockscaleInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _out(call)


@aiter_op(target="gemm_a16w16", op_version=1, version=">=0.1.30")
class GemmA16W16(Operator):
    """aiter's 16-bit GEMM, the one tgemm.mm calls, on operands of one dtype, out of theirs or float32."""

    name = "aiter.gemm_a16w16@1"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(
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


def _out(call: dict[str, Any]) -> dict[str, torch.Tensor]:
    """out of either fp8 gemm, on the meta device: XQ's rows by WQ's, in dtype."""
    return {"out": torch.empty(call["XQ"].shape[0], call["WQ"].shape[0], dtype=call["dtype"], device="meta")}
