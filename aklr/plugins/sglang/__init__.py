# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR plugin for sglang, loaded through the ``sglang.srt.plugins`` entry point."""

from __future__ import annotations

import importlib
import logging
import os

from aklr.core.contract.locate import op_packages
from aklr.core.platform import env
from aklr.core.runtime.dispatch import SGLANG_HOOKED_METHOD, register_sglang_plugin
from aklr.plugins import compat
from aklr.plugins.sglang import hook, monokernels

__all__ = ["register"]

_LOGGER = logging.getLogger(__name__)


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
    if aiter_plugin != "0" and not all_disabled:
        _log_aiter_provider()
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
        # moves the weight epoch where sglang ends an online weight update, for the copies routes derive from the weights
        importlib.import_module(f"{__name__}.weight_epoch")
        # declares its steps around SGLang's speculative decoding, which capture-only mode leaves to SGLang
        from aklr.plugins.sglang.speculative import (  # noqa: F401
            dspark_verify_logits,
            dsv41_glue,
        )
    if layer_routes or capture_only:
        # with the hook AKLR starts from: where sglang did not apply it, the routes would all fall back
        hook.install((SGLANG_HOOKED_METHOD,))


def _log_aiter_provider() -> None:
    """One line of what aiter says of its providers once this process configured them, with the start
    (``AKLR_BOOT_ID``), the process it is of and the ``AKLR_AITER_PLUGIN`` it was started under (``1``: AKLR is meant
    to be asked; ``capture``: only in decode graph captures). ``asks_aklr`` is whether aiter will ask AKLR for the ops it routes:
    AKLR among its enabled providers and its kill switch off. A launcher that needs AKLR behind aiter reads the
    line of each server's scheduler, the process that runs the model: one that never got ``AKLR_AITER_PLUGIN``
    logs none, and aiter's kill switch is its operator's to turn, so the process starts either way."""
    from aklr.plugins.aiter import provider

    status = provider.status()
    if status is None:
        enabled, kill_switch, source, eligible = (), "-", "absent", []
    else:
        enabled = tuple(status["enabled"])
        kill_switch = str(bool(status["kill_switch"])).lower()
        source = "_".join(str(status["config_source"]).split())
        eligible = sorted(
            f"{op}:{routed['version']}"
            for op, routed in status["routed_ops"].items()
            if provider.NAME in routed["eligible"]
        )
    # a warning, so that the line shows at any sglang log level
    _LOGGER.warning(
        "aklr aiter_provider status; boot_id=%s role=%s pid=%d aiter_plugin=%s enabled=%s asks_aklr=%s kill_switch=%s "
        "config_source=%s eligible_ops=%s",
        env.AKLR_BOOT_ID,
        hook.process_role(),
        os.getpid(),
        env.AKLR_AITER_PLUGIN,
        ",".join(enabled) or "none",
        str(provider.NAME in enabled and kill_switch == "false").lower(),
        kill_switch,
        source,
        ",".join(eligible),
    )
