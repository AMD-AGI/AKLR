# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR plugin for vLLM, loaded through the ``vllm.general_plugins`` entry point."""

from __future__ import annotations

import importlib
import logging
import pkgutil
from collections.abc import Callable
from typing import Any

from aklr.core.contract.locate import op_packages
from aklr.core.platform import env
from aklr.core.runtime import _vllm_hook_registry as _hooks
from aklr.core.runtime.dispatch._vllm import _register_runtime_hook
from aklr.plugins import compat
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.stack import roomy

__all__ = ["AFTER_STEP", "register"]

# Called after each step a worker executes (execute_model: its forward is launched), on every rank alike: an op's
# watch over state its kernels keep between steps (the latent-MoE tail's fail-stop), registered when the op sets that
# state up. A watch may return a check of the step, which runs before the step's output leaves the worker: as an
# async output is read (after vLLM's own wait for it), or before a synchronous one is returned; raising there keeps
# the output from the scheduler.
AFTER_STEP: list[Callable[[], Callable[[], None] | None]] = []
# the checks of the step last executed, until its output is sampled
_STEP_CHECKS: list[Callable[[], None]] = []
_SAMPLE_TOKENS = "vllm.v1.worker.gpu_worker.Worker.sample_tokens"
# vLLM's models whose steps past the captured CUDA graphs (prefill) are bound by the host: once the graphs of such a
# model are captured, AKLR leaves aiter's providers (``_leave_aiter``)
_HOST_BOUND_EAGER_STEPS = ("vllm.models.kimi_k3.",)
_LOGGER = logging.getLogger(__name__)


def register() -> None:
    """Entry point vLLM calls in each of its processes; a plugin that cannot start ends the
    process."""
    try:
        _register()
    except Exception as e:
        raise SystemExit(f"aklr: the vllm plugin cannot start: {e!r}") from e


def _register() -> None:
    # Validate switches before changing any framework bindings.
    aiter_plugin, all_disabled = env.AKLR_AITER_PLUGIN, env.all_disabled()
    if aiter_plugin == "capture":
        # the sglang plugin's: it enables AKLR around sglang's decode CUDA graph captures
        raise ValueError("AKLR_AITER_PLUGIN=capture: the vllm plugin has no capture-only mode; use 1 or 0")
    if not all_disabled and (env.AKLR_VLLM_PLUGIN or aiter_plugin == "1"):
        # fixes of the code vLLM serves on, only where AKLR serves in it: with AKLR off vLLM runs as installed
        compat.apply("vllm")
    else:
        # as installed, a stack that needs the fixes is no baseline
        compat.reject_unpatched("vllm")
    if aiter_plugin == "1" and not all_disabled:
        from aklr.plugins.aiter.provider import enable

        enable("AKLR vllm plugin, AKLR_AITER_PLUGIN=1")
    enabled = env.AKLR_VLLM_PLUGIN and not all_disabled
    _register_runtime_hook()
    registry = _hooks.HookRegistry.default()
    if enabled:
        hooks = [
            ("routes", "init_device", _install_routes, _hooks.HookType.AFTER, 10),
            ("execute", "execute_model", _execute, _hooks.HookType.AROUND, 0),
        ]
        if _exists(_SAMPLE_TOKENS):  # a vLLM that samples apart from execute_model
            hooks.append(("sample", "sample_tokens", _sample, _hooks.HookType.AROUND, 0))
        for name, method, callback, hook_type, order in hooks:
            registry.register(
                _hooks.HookSpec(
                    hook_id=f"vllm.plugin.{name}",
                    target=f"vllm.v1.worker.gpu_worker.Worker.{method}",
                    hook=callback,
                    hook_type=hook_type,
                    phase="bootstrap",
                    order=order,
                    source=__name__,
                )
            )
    if aiter_plugin == "1" and not all_disabled:
        registry.register(
            _hooks.HookSpec(
                hook_id="vllm.plugin.captured",
                target="vllm.v1.worker.gpu_worker.Worker.compile_or_warm_up_model",
                hook=_leave_aiter,
                hook_type=_hooks.HookType.AFTER,
                phase="bootstrap",
                order=0,
                source=__name__,
            )
        )
    registry.apply("bootstrap")


def _exists(path: str) -> bool:
    try:
        pkgutil.resolve_name(path)
    except (ImportError, AttributeError):
        return False
    return True


def _install_routes(result, *args, **kwargs):
    # The runtime AFTER hook is inside this one, so initialization has completed.
    _install_once()
    return _hooks.KEEP_RESULT


def _leave_aiter(result, *args, **kwargs):
    """Once a worker's CUDA graphs are captured (vLLM's warm-up has returned): for a model whose eager steps are
    bound by the host, AKLR leaves aiter's providers. The graphs keep the AKLR kernels they captured and vLLM's
    routes stay; the steps vLLM runs eagerly then make aiter's calls without its ask of a provider and its record of
    a decision at each. Kimi-K3 (vLLM 0.34.0, TP8): an eager step is some 1,300 aiter calls and takes 190 to 260 ms
    of the host whatever its tokens; with AKLR among the providers it took 30 to 40 ms more, its kernels served or
    not. A worker that captured no graph serves every step eagerly, and AKLR stays. So it does where vLLM runs the
    model's large prefill batches sequence-parallel (Kimi-K3.1's image, ``VLLM_K3_SP_PREFILL``): those eager steps
    are bound by the GPU, 435 against 492 ms with AKLR's kernels under aiter's calls."""
    runner = getattr(args[0], "model_runner", None) if args else None
    manager = getattr(runner, "cudagraph_manager", None)
    model = type(getattr(runner, "model", None)).__module__
    if (
        manager is not None
        and manager.captured_token_counts()
        and model.startswith(_HOST_BOUND_EAGER_STEPS)
        and not _sequence_parallel_prefill()
    ):
        from aklr.plugins.aiter.provider import disable

        if disable("AKLR vllm plugin: the CUDA graphs are captured"):
            # a warning, so that the line shows at any vLLM log level
            _LOGGER.warning(
                "aklr leaves aiter's providers: the CUDA graphs are captured, eager steps run aiter's own"
            )
    return _hooks.KEEP_RESULT


def _sequence_parallel_prefill() -> bool:
    """Whether this vLLM runs Kimi-K3's prefill batches of 4096 tokens and more sequence-parallel."""
    try:
        from vllm import envs

        return bool(envs.VLLM_K3_SP_PREFILL)
    except (ImportError, AttributeError):  # a vLLM without it: Kimi-K3's 0.34.0
        return False


def _execute(next_fn, *args, **kwargs):
    # Keep AITER's hot launches away from CPython's frame-chunk boundary.
    result = roomy(next_fn, *args, **kwargs)
    checks = [check for check in (after_step() for after_step in AFTER_STEP) if check is not None]
    # None: the step's output comes from sample_tokens
    _STEP_CHECKS[:] = checks if result is None else []
    return _checked(result, checks)


def _sample(next_fn, *args, **kwargs):
    checks, _STEP_CHECKS[:] = list(_STEP_CHECKS), []
    return _checked(next_fn(*args, **kwargs), checks)


def _checked(output: Any, checks: list[Callable[[], None]]) -> Any:
    """``output`` (vLLM's model runner output, None, or an async one to read later) leaving the worker only through
    ``checks``: an async one runs them as it is read, before its own read; any other runs them now."""
    if output is None or not checks:
        return output
    read = getattr(output, "get_output", None)
    if read is None:
        for check in checks:
            check()
        return output

    def get_output():
        for check in checks:
            check()
        return read()

    output.get_output = get_output
    return output


def _install_once() -> list[str]:
    """Import route declarations and let the registry install them idempotently."""
    # The registry owns installation state, including restore/retry. Do not cache
    # an installed target list here: restore invalidates it. Python caches imports.
    importlib.import_module(f"{__name__}.layers")
    importlib.import_module(f"{__name__}.models")
    for package in op_packages():
        if package.startswith(f"{__name__}."):
            importlib.import_module(f"{package}.api")
    return hook.install()
