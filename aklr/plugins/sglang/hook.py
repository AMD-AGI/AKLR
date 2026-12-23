# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``@sglang_route``: how a sglang function reaches AKLR ops, declared beside them."""

from __future__ import annotations

import importlib.util
import logging
import os
import pkgutil
from collections.abc import Callable, Mapping
from importlib.metadata import version
from typing import Any, NamedTuple

import torch
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from aklr.core.runtime.dispatch import SGLANG_HOOKED_METHOD, FallbackReason, trace

__all__ = [
    "MILES_BY_RELEASE",
    "Route",
    "install",
    "routes",
    "sglang_route",
    "sglang_version",
    "sglang_version_matches",
]

_LOGGER = logging.getLogger(__name__)

# The development builds after a sglang release that the Miles RL images serve rollouts on, from the first build a
# route was run on. A route lists MILES_BY_RELEASE[release] beside that release once its target, and what it reads
# of sglang, are the same code there.
MILES_BY_RELEASE = {
    "1.0.0": ">=1.0.1.dev99,<1.0.1a0",  # rocm/sgl-dev:miles-rocm10-mi35x-20261214
}


class Route(NamedTuple):
    """A declared route: sglang's ``target`` reaches AKLR ops through ``route`` on ``versions``;
    an ``around`` route takes sglang's own call as its first argument."""

    target: str
    versions: tuple[str, ...]
    route: Callable
    around: bool = False


_ROUTES: list[Route] = []
# routes that run even where Dynamo compiles their caller, outside its graph
_EAGER: set[Callable] = set()


def sglang_route(
    target: str, *, versions: tuple[str, ...], eager: bool = False, around: bool = False
) -> Callable[[Callable], Callable]:
    """Declare that sglang's ``target`` reaches AKLR ops through this function, on the sglang
    versions matching ``versions`` (exact releases or PEP 440 ranges). Outside that policy,
    sglang runs its own code. A range admits future versions without claiming they were tested. Where Dynamo
    compiles the caller, a route hands the call to sglang, unless ``eager``: one whose target's own
    code cannot run what another route set up then runs outside the compiled graph.

    With ``around``, the route is a step around sglang's own call rather than an op asked for in its
    place: it takes that call as its first argument, owns whether to run it, and returns the target's
    result. Nothing is traced as a dispatch, because none is made. This is for a route that has to see
    what sglang's own code produces -- one that compares the two at its first call before taking over."""

    def declare(route: Callable) -> Callable:
        _ROUTES.append(Route(target, versions, route, around))
        if eager:
            _EAGER.add(route)
        return route

    return declare


def routes() -> tuple[Route, ...]:
    """Every route declared so far, in declaration order."""
    return tuple(_ROUTES)


def sglang_version() -> str:
    """The installed sglang's release, without a local label (0.5.22+rocm is 0.5.22)."""
    return Version(version("sglang")).public


def sglang_version_matches(installed: str, versions: tuple[str, ...]) -> bool:
    """Match an exact release or any declared PEP 440 range, including daily builds."""
    return any(
        SpecifierSet(v if v.startswith(("<", ">", "=", "!", "~")) else f"=={v}").contains(
            installed, prereleases=True
        )
        for v in versions
    )


def install() -> None:
    """Wrap targets whose declared version policy admits the installed sglang, and have the process that runs the
    model confirm them once sglang applied its hooks."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    installed = sglang_version()
    untested, absent = [], []
    held: dict[str, Any] = {}  # what a hooked target names until sglang applies the hooks
    for declared in _ROUTES:
        target, versions, route = declared.target, declared.versions, declared.route
        if not sglang_version_matches(installed, versions):
            untested.append(target)
            continue
        try:
            # sglang only logs a target it cannot resolve
            held[target] = pkgutil.resolve_name(target)
        except ModuleNotFoundError as e:
            # a target that needs a package this environment does not have (aiter off ROCm) is never called;
            # one missing from a package it has is a renamed target, which ends the start
            package = (e.name or "").partition(".")[0]
            if not package or importlib.util.find_spec(package) is not None:
                raise
            absent.append(f"{target} ({package} is not installed)")
            continue
        step = _step(route) if declared.around else _around(route, target)
        HookRegistry.register(target, step, HookType.AROUND)
    # a warning, so that the line shows at any sglang log level
    _LOGGER.warning(
        "aklr hooks %d sglang functions on sglang %s%s%s",
        len(held),
        installed,
        f"; not {', '.join(untested)}, outside their version policy" if untested else "",
        f"; not {', '.join(absent)}" if absent else "",
    )
    # the method AKLR starts after: without it sglang would log one error, and every route would fall back
    pkgutil.resolve_name(SGLANG_HOOKED_METHOD)
    HookRegistry.register(
        SGLANG_HOOKED_METHOD, lambda *args, **kwargs: _confirm_applied(installed, held), HookType.AFTER
    )


def _confirm_applied(installed: str, held: Mapping[str, Any]) -> None:
    """End the server where a hooked target still names what sglang ``held`` there: sglang only logs a hook it
    cannot apply. The line tells a launcher that this process, which runs the model, serves through these routes,
    and whether aiter asks AKLR in it."""
    from aklr.plugins.aiter import provider

    missing = sorted(target for target, sglangs in held.items() if pkgutil.resolve_name(target) == sglangs)
    if missing:
        # no SystemExit: sglang tells the server's other processes of an Exception alone
        raise RuntimeError(f"aklr: sglang did not apply the hooks of {', '.join(missing)}: its log says why")
    # shown at any sglang log level, which is set by now
    _LOGGER.log(
        max(logging.WARNING, _LOGGER.getEffectiveLevel()),
        "aklr applied %d sglang hooks on sglang %s; pid=%d aiter_asks_aklr=%s targets=%s",
        len(held),
        installed,
        os.getpid(),
        str(provider.is_enabled()).lower(),
        ",".join(sorted(held)),
    )


def _step(route: Callable) -> Callable:
    """An ``around`` route: sglang's own call is the route's first argument. Where Dynamo compiles
    the caller, sglang's own code runs, as for every other route."""

    def around(orig, *args, **kwargs):
        if torch.compiler.is_compiling():
            return orig(*args, **kwargs)
        return route(orig, *args, **kwargs)

    return around


def _around(route: Callable, target: str) -> Callable:
    route_name = f"{route.__module__}.{route.__qualname__}"

    def serve(orig, args, kwargs):
        result = route(*args, **kwargs)
        fallback = result if isinstance(result, FallbackReason) else None
        if (tracer := trace()) is not None and tracer.is_plugin:
            tracer.plugin("sglang", target, route_name, fallback)
        return orig(*args, **kwargs) if fallback is not None else result

    serve_eagerly = torch.compiler.disable(serve) if route in _EAGER else None

    def around(orig, *args, **kwargs):
        # Dynamo would trace AKLR's table lookup and recompile for every new shape
        if not torch.compiler.is_compiling():
            return serve(orig, args, kwargs)
        if serve_eagerly is not None:
            return serve_eagerly(orig, args, kwargs)
        return orig(*args, **kwargs)

    return around
