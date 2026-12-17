# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``@vllm_route``: the public API for declaring how a vLLM call reaches AKLR ops.

Installation, native-callable lookup and the hook registry are plugin internals.

vLLM compiles most models' forward with torch.compile, so Python there runs once, while
tracing. A route therefore replaces no traced function: it replaces a function a vLLM function
looks up when it runs, either a vLLM function inside one of vLLM's opaque custom ops
(``vllm::moe_forward``, ``vllm::rocm_unquantized_gemm``'s ``wvSplitKrc``) or a function of a model
vLLM runs uncompiled (``@ignore_torch_compile``). Those run at every eager call and at every CUDA
graph capture, where the route's choice is recorded. A route never replaces an aiter function, nor
a vLLM function that only calls one: aiter's ops reach AKLR through the aiter provider
(``aklr.plugins.aiter.provider``). The exceptions are an op that fuses vLLM's own work into the same
launch (Muse Spark's experts take the pre-expert RMSNorm ``_defer_norm`` leaves them) and a call vLLM
cannot tell aiter all of (the padding of MXFP4 experts, ``layers/fused_moe_experts``)."""

from __future__ import annotations

import functools
import inspect
import logging
import pkgutil
import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from typing import NamedTuple

import torch
from packaging.version import Version

from aklr.core.runtime import _vllm_hook_registry as _hooks
from aklr.core.runtime.dispatch import FallbackReason, trace
from aklr.plugins.vllm.aside import is_standing_aside

__all__ = ["Route", "install", "original", "routes", "uninstall", "vllm_route", "vllm_version"]

_LOGGER = logging.getLogger(__name__)


class Route(NamedTuple):
    """A declared route: vLLM's ``caller`` reaches AKLR ops through ``route`` where it calls
    ``callee``, on ``versions``, selected with the other routes of its ``group``."""

    callee: str
    caller: str
    versions: tuple[str, ...]
    group: str | None
    route: Callable


@dataclass(frozen=True)
class _Route:
    caller: str
    versions: tuple[str, ...]
    group: str | None


# Index declarations by callable and callee so fallback never scans the route set.
_ROUTES: dict[Callable, dict[str, _Route]] = {}


def vllm_route(
    caller: str, *callees: str, versions: tuple[str, ...], group: str | None = None
) -> Callable[[Callable], Callable]:
    """Declare that vLLM's ``caller`` reaches AKLR ops through this function where it calls
    ``callees`` (each as the dotted name ``caller`` looks up at run time), on the vLLM releases
    ``versions`` it was tested on (a build of no release by its whole version, ``vllm_version``);
    on any other, vLLM runs its own code.

    Routes in a ``group`` are selected together: if one is untested on the installed
    version, none is installed. The registry checks and installs the selected batch
    atomically. Only the declared callee bindings change; aliases are not propagated.
    """

    def declare(route: Callable) -> Callable:
        declaration = _Route(caller, versions, group)
        targets = _ROUTES.get(route, {})
        for callee in callees:
            if callee in targets and targets[callee] != declaration:
                raise ValueError(f"{callee}: conflicting declaration for route {route.__qualname__}")
        _ROUTES.setdefault(route, {}).update(dict.fromkeys(callees, declaration))
        return route

    return declare


def routes() -> tuple[Route, ...]:
    """Every route declared so far, one for each of its callees, in declaration order."""
    return tuple(
        Route(callee, declaration.caller, declaration.versions, declaration.group, route)
        for route, targets in _ROUTES.items()
        for callee, declaration in targets.items()
    )


def vllm_version() -> str:
    """The installed vLLM's release, without a local label (0.33.0rc1.dev910+g4fab5a074 is
    0.33.0rc1.dev910). A build of no release (a fork's, 0.0.0) keeps its label, which names the
    commit it was built from: vLLM's Kimi-K3.1-Pro image is 0.0.0+kk31.020490a.rocm100.rocm100, and a
    route tested on it is not hooked on another fork."""
    installed = Version(version("vllm"))
    return installed.public if any(installed.release) else str(installed)


def install() -> list[str]:
    """Validate the selected routes, then install them in one device-ready batch; the callees hooked."""
    installed = vllm_version()
    blocked_groups = {
        declaration.group
        for targets in _ROUTES.values()
        for declaration in targets.values()
        if declaration.group is not None and installed not in declaration.versions
    }
    hooked, untested, blocked, specs = [], [], [], []
    sources: dict[str, str] = {}
    for route, targets in _ROUTES.items():
        for callee, declaration in targets.items():
            if installed not in declaration.versions:
                untested.append(declaration.caller)
                continue
            if declaration.group in blocked_groups:
                blocked.append(f"{declaration.caller} (group={declaration.group})")
                continue
            caller = declaration.caller
            if caller not in sources:
                sources[caller] = inspect.getsource(pkgutil.resolve_name(caller))
            if not _calls(sources[caller], callee.rsplit(".", 1)[-1]):
                raise RuntimeError(f"{caller} does not call {callee}")
            specs.append(
                _hooks.HookSpec(
                    hook_id=_hook_id(route, callee),
                    target=callee,
                    hook=_around(route),
                    hook_type=_hooks.HookType.AROUND,
                    phase="device_ready",
                    group=declaration.group,
                    source=f"{route.__module__}.{route.__qualname__}",
                    exclusive=True,
                    validate=_signature_validator(route, callee),
                )
            )
            hooked.append(callee)
    registry = _hooks.HookRegistry.default()
    for spec in specs:
        registry.register(spec)
    registry.apply(phase="device_ready")
    skipped = []
    if untested:
        skipped.append(f"untested callers: {', '.join(dict.fromkeys(untested))}")
    if blocked:
        skipped.append(f"blocked by untested group members: {', '.join(dict.fromkeys(blocked))}")
    # a warning, so that the line shows at any vLLM log level
    _LOGGER.warning(
        "aklr hooks %d calls of vLLM %s%s",
        len(hooked),
        installed,
        f"; {'; '.join(skipped)}" if skipped else "",
    )
    return hooked


def _calls(source: str, name: str) -> bool:
    """Whether a caller's ``source`` calls the function ``name`` by that name: ``name(...)``, or handed on bound
    by ``functools.partial`` as its first argument (vLLM 0.35.0's ``ReplicatedLinear.forward`` hands
    ``partial(self.quant_method.apply, ...)`` to ``apply_flattened``)."""
    return (
        f"{name}(" in source
        or re.search(rf"partial\(\s*[\w.]*\b{re.escape(name)}\s*[,)]", source) is not None
    )


def _parameters(fn: Callable) -> list[tuple[str, inspect._ParameterKind]]:
    # Defaults can contain framework enums unavailable when routes are declared.
    return [(p.name, p.kind) for p in inspect.signature(fn).parameters.values()]


def _hook_id(route: Callable, callee: str) -> str:
    return f"vllm.route:{route.__module__}.{route.__qualname__}:{callee}"


@functools.cache
def _signature_validator(route: Callable, callee: str) -> Callable:
    def validate(orig: Callable) -> None:
        # The Registry supplies the exact callable that its wrapper will invoke,
        # including cls for classmethods and the bound receiver for singletons.
        if _parameters(route) != _parameters(orig):
            raise RuntimeError(f"{callee}: route {route.__qualname__} has incompatible parameters")

    return validate


def original(route: Callable, callee: str | None = None) -> Callable:
    """The installed route's saved callable, independent of the current wrapper chain.

    Specify ``callee`` for routes with multiple targets. Unlike ``next_fn`` in an
    AROUND callback, this is the implementation saved before any hooks in the batch.
    """
    try:
        targets = _ROUTES[route]
    except KeyError:
        raise ValueError(f"{route.__qualname__}: route is not declared") from None
    if callee is None:
        if len(targets) != 1:
            raise ValueError(f"{route.__qualname__}: select one of its declared callees")
        callee = next(iter(targets))
    elif callee not in targets:
        raise ValueError(f"{route.__qualname__}: undeclared callee {callee}")
    # Keep the Registry lookup: restore invalidates handles there, and a later
    # installation may legitimately save a different native implementation.
    return _hooks.HookRegistry.default().original(_hook_id(route, callee))


def uninstall() -> None:
    """Put back every binding AKLR's hooks replaced in this process, the worker's as well as the routes',
    and forget the hooks: the next start registers and installs them anew. For a start that failed and
    for tests, never under a running model."""
    _hooks.HookRegistry.default().restore()
    _hooks.HookRegistry.default.cache_clear()


@functools.cache
def _around(route: Callable) -> Callable:
    # one hook per route: aliased callees of one native must share it
    route_name = f"{route.__module__}.{route.__qualname__}"

    def around(orig, *args, **kwargs):
        # Dynamo would trace AKLR's table lookup and recompile for every new shape; a stretch vLLM runs on
        # its own (``aside.standing_aside``) asks no route
        if not torch.compiler.is_compiling() and not is_standing_aside():
            result = route(*args, **kwargs)
            fallback = result if isinstance(result, FallbackReason) else None
            if (tracer := trace()) is not None and tracer.is_plugin:
                tracer.plugin("vllm", ",".join(_ROUTES.get(route, ())), route_name, fallback)
            if fallback is None:
                return result
        return orig(*args, **kwargs)

    return around
