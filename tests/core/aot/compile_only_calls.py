# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Calls a CPU replay makes under ``Compiler.compile_context``: a Triton launch and two FlyDSL stages, the
second compiled only if the first's ``flyc.compile`` hands back something to call. Imported by the
replay's worker only: it needs triton, flydsl and aiter's dry run."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import triton
import triton.language as tl

DEFAULT_STREAM = fx.Stream(None)


@triton.jit
def zero(out, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    tl.store(out + offsets, 0.0, mask=offsets < n)


@flyc.kernel
def first_kernel(n: fx.Int32):
    pass


@flyc.kernel
def second_kernel(n: fx.Int32):
    pass


@flyc.jit
def first(n: fx.Int32, stream: fx.Stream = DEFAULT_STREAM):
    first_kernel(n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


@flyc.jit
def second(n: fx.Int32, stream: fx.Stream = DEFAULT_STREAM):
    second_kernel(n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def triton_and_two_flydsl_stages(compiler):
    """The Triton launch, then each stage as a multi-stage kernel calls it: compiled, then called."""
    with compiler.compile_context():
        out = torch.empty(64, device="cuda")
        zero[(1,)](out, out.numel(), BLOCK=64)
        flyc.compile(first, 8)(8)
        flyc.compile(second, 8)(8)
        deferred = flyc.compile(first)
    return {"calls": 3 if deferred is first else 2, "fallbacks": []}
