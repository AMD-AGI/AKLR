# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Calls a CPU worker runs under ``Compiler.compile_context`` to test official FlyDSL dry-run behavior
without monkey-patching FlyDSL or Triton drivers."""

import time

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import triton
import triton.language as tl

from aklr.core.aot import CompileResult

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


def flydsl_direct_launch(compiler):
    """Direct @flyc.jit launch under unmodified official aiter dry_run: compiles to disk."""
    started_ns = time.time_ns()
    with compiler.compile_context() as kernels:
        first(8)
        second(8)
    written, reused = compiler.verify_flydsl_artifacts(kernels, started_ns)
    status = "compiled" if written else ("cached" if reused else "fallback")
    return CompileResult("direct", "flydsl", status, written=written, reused=reused, calls=2)


def flydsl_compile_then_call_fallback(compiler):
    """flyc.compile(...) returns None under official COMPILE_ONLY=1: stage 1 compiles to disk, calling None
    explicitly falls back without monkey-patching FlyDSL."""
    started_ns = time.time_ns()
    fallbacks = []
    with compiler.compile_context() as kernels:
        try:
            flyc.compile(first, 8)(8)
            flyc.compile(second, 8)(8)
        except TypeError as error:
            fallbacks.append(f"TypeError: {error}")
    written, reused = compiler.verify_flydsl_artifacts(kernels, started_ns)
    status = "compiled" if written else ("cached" if reused else "fallback")
    return CompileResult(
        "staged",
        "flydsl",
        status,
        reason="; ".join(fallbacks),
        written=written,
        reused=reused,
        calls=1,
        fallbacks=tuple(fallbacks),
    )


def triton_in_flydsl_dry_run(compiler):
    """A Triton launch inside aiter's FlyDSL dry_run hits aiter's official _TritonDriver boundary and falls
    back cleanly to GPU JIT."""
    fallbacks = []
    with compiler.compile_context():
        out = torch.empty(64, device="cuda")
        try:
            zero[(1,)](out, out.numel(), BLOCK=64)
        except RuntimeError as error:
            fallbacks.append(str(error))
    return CompileResult(
        "triton_dry_run",
        "triton",
        "fallback",
        reason="; ".join(fallbacks),
        fallbacks=tuple(fallbacks),
    )
