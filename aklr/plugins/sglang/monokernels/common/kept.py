# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's, not sgl-amd-mono's (VENDORED.md): a FlyDSL launch that is traced once."""

import inspect
from importlib.metadata import version

import flydsl.compiler as flyc
from flydsl._mlir import ir
from packaging.version import Version


def kept(launch):
    """``launch``, a ``@flyc.jit`` host function whose arguments are all runtime values, as a callable that
    traces it at its first call only.

    FlyDSL 0.5 traces a jit function at every call to look its artifact up, where 0.4 kept each
    specialization. A layer launch traces in seconds, so a CUDA graph's capture, which calls every layer's,
    took minutes a batch size. ``flyc.compile`` runs that first call and returns its specialization, which
    the later calls give their runtime values. Before 0.5 the launch is returned as it is."""
    if Version(version("flydsl")).release < (0, 5):
        return launch
    signature = inspect.signature(launch.func)
    compiled = []

    def call(*args, **kwargs):
        if ir.Context.current is not None:  # inside another function's trace: inlined, as a jit function is
            return launch(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = tuple(bound.arguments.values())
        if compiled:
            return compiled[0](*values)
        specialization = flyc.compile(launch, *values)
        if specialization is not None:  # None under FlyDSL's COMPILE_ONLY, which runs nothing
            compiled.append(specialization)

    call.func = launch.func
    return call
