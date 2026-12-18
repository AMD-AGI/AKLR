# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR plugin for sglang, loaded through the ``sglang.srt.plugins`` entry point."""

from __future__ import annotations

import importlib

from aklr.core.contract.locate import op_packages
from aklr.core.platform import env
from aklr.core.runtime.dispatch import register_sglang_plugin
from aklr.plugins import compat
from aklr.plugins.sglang import hook, monokernels, prewarm

__all__ = ["register"]


def register() -> None:
    """Entry point sglang calls once per process; a plugin that cannot start ends the process,
    which sglang would only log."""
    try:
        _register()
    except Exception as e:
        raise SystemExit(f"aklr: the sglang plugin cannot start: {e!r}") from e


def _register() -> None:
    aiter_plugin, all_disabled = env.AKLR_AITER_PLUGIN, env.all_disabled()
    # fixes of the code sglang serves on, with AKLR on or off: AKLR_COMPAT_PATCHES=none runs it as installed
    compat.apply("sglang")
    register_sglang_plugin()
    capture_only = aiter_plugin == "capture" and not all_disabled
    if capture_only:
        from aklr.plugins.aiter.provider import disable

        # aiter asks AKLR only in the decode graph captures the route this module declares wraps
        disable(importlib.import_module(f"{__name__}.aiter_capture").SOURCE)
    elif aiter_plugin == "1" and not all_disabled:
        from aklr.plugins.aiter.provider import enable

        enable("AKLR sglang plugin, AKLR_AITER_PLUGIN=1")
    layer_routes = env.AKLR_SGLANG_PLUGIN and not all_disabled
    if layer_routes:
        # inert unless a server runs with --enable-amd-monokernel
        monokernels.register_specs()
        # imports this package's api modules, which declare its routes, and its other routes
        for package in op_packages():
            if package.startswith(f"{__name__}."):
                importlib.import_module(f"{package}.api")
        # sglang's own call site of aiter's per-token fp8 GEMM, which an aiter without a plugin interface cannot
        # hand to AKLR
        importlib.import_module(f"{__name__}.aiter_gemm")
        # declares its steps around SGLang's speculative decoding, which capture-only mode leaves to SGLang
        from aklr.plugins.sglang.speculative import (  # noqa: F401
            dsa_replay_width,
            dspark_verify_logits,
            dsv41_glue,
        )
    if layer_routes or capture_only:
        hook.install()
    # an eager call reaches AKLR through a route or through aiter: its Points compile before serving
    if (layer_routes or (aiter_plugin == "1" and not all_disabled)) and env.AKLR_PREWARM_SECONDS > 0:
        prewarm.install()
