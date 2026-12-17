# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``@sglang_route``: how a sglang function reaches AKLR ops, declared beside them."""

from __future__ import annotations

import importlib.util
import inspect
import logging
import os
import pkgutil
import re
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from importlib.metadata import version
from typing import Any, NamedTuple

import torch
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason, trace

__all__ = [
    "MILES_BY_RELEASE",
    "Route",
    "install",
    "process_role",
    "routes",
    "sglang_route",
    "sglang_version",
    "sglang_version_matches",
]

_LOGGER = logging.getLogger(__name__)
_UNKEYED_LOGGER = logging.getLogger("aklr.trace.unkeyed")
# the functions sglang starts a server's other processes in, each of which loads the plugins
_PROCESS_ENTRY = re.compile(r"run_(\w+)_process")
# AKLR_TRACE_UNKEYED: how many distinct calls a target logs at most
_UNKEYED_LOCK = threading.Lock()
_UNKEYED_PER_TARGET = 16

# sglang-miles: per sglang release, the development builds after it that the Miles RL images serve rollouts on,
# from the one a route was first run on there up to the next release. A route lists MILES_BY_RELEASE[release]
# beside that release once its target and what it reads of sglang are the same code there. An exact release does
# not match a development build, so a route without it runs sglang's own code on that image. Retiring a release's
# builds removes its entry, and a route still naming it fails at import.
MILES_BY_RELEASE = {
    # rocm/sgl-dev:miles-rocm10-mi35x-20261214, 1.0.1.dev99+gafce681fd
    "1.0.0": ">=1.0.1.dev99,<1.0.1a0",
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


def process_role() -> str:
    """Which of a server's processes this is, by the sglang function it loads its plugins in: ``scheduler``
    (``run_scheduler_process``, the process that runs the model), ``detokenizer``, and so on; ``engine`` for the
    process that starts them. sglang names a process after it loaded the plugins, so its title does not say yet."""
    frame = sys._getframe(1)
    while frame is not None:
        entry = _PROCESS_ENTRY.fullmatch(frame.f_code.co_name)
        if entry is not None and str(frame.f_globals.get("__name__", "")).startswith("sglang."):
            return entry[1]
        frame = frame.f_back
    return "engine"


def _function(named: Any) -> Any:
    """What a target names, the same object at each lookup: a classmethod's function, not the method bound anew."""
    return getattr(named, "__func__", named)


def _confirm_applied(installed: str, role: str, held: Mapping[str, Any]) -> None:
    """Once sglang applied its hooks: every target AKLR registered now names a wrapper, or the process ends, since
    sglang only logs a hook it cannot apply. The line is what a launcher reads to know that this process of this
    start (``AKLR_BOOT_ID``) serves through AKLR's routes: a server's scheduler runs the model, and its other
    processes log the same line without running one."""
    applied = sorted(t for t, sglangs in held.items() if _function(pkgutil.resolve_name(t)) is not sglangs)
    if len(applied) < len(held):
        raise SystemExit(
            f"aklr: sglang applied {len(applied)} of the {len(held)} hooks AKLR registered, not "
            f"{', '.join(sorted(held.keys() - set(applied)))}: its log has each one's error"
        )
    # a warning, so that the line shows at any sglang log level
    _LOGGER.warning(
        "aklr applied %d/%d sglang hooks on sglang %s; boot_id=%s role=%s pid=%d targets=%s",
        len(applied),
        len(held),
        installed,
        env.AKLR_BOOT_ID,
        role,
        os.getpid(),
        ",".join(applied),
    )


def install(also: Sequence[str] = ()) -> None:
    """Wrap targets whose declared version policy admits the installed sglang, and confirm them once sglang
    applied its hooks, together with the targets in ``also``: those AKLR hooked apart from its routes, such as
    the one it starts from, without which every route would find its dispatcher closed."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    installed = sglang_version()
    untested, absent = [], []
    # each hooked target as sglang holds it before it applies the hooks
    held: dict[str, Any] = {}
    for declared in _ROUTES:
        target, versions, route = declared.target, declared.versions, declared.route
        if not sglang_version_matches(installed, versions):
            untested.append(target)
            continue
        try:
            # sglang only logs a target it cannot resolve
            held[target] = _function(pkgutil.resolve_name(target))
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
        len(_ROUTES) - len(untested) - len(absent),
        installed,
        f"; not {', '.join(untested)}, outside their version policy" if untested else "",
        f"; not {', '.join(absent)}" if absent else "",
    )
    for target in also:
        held[target] = _function(pkgutil.resolve_name(target))
    role, applies = process_role(), HookRegistry.apply_hooks

    def apply_hooks() -> None:
        applies()
        _confirm_applied(installed, role, held)

    # sglang applies the hooks after every plugin registered its own, and reports nothing of them to a plugin
    HookRegistry.apply_hooks = staticmethod(apply_hooks)


def _step(route: Callable) -> Callable:
    """An ``around`` route: sglang's own call is the route's first argument. Where Dynamo compiles
    the caller, sglang's own code runs, as for every other route."""

    def around(orig, *args, **kwargs):
        if torch.compiler.is_compiling():
            return orig(*args, **kwargs)
        return route(orig, *args, **kwargs)

    return around


def _described(value: Any, depth: int = 1) -> str:
    """A tensor's dtype and shape, a scalar as written, the items of a sequence, and of any other object its type
    with the tensors and scalars it holds under public names (a module's own parameters and buffers first); no
    whitespace."""
    if torch.is_tensor(value):
        return f"{str(value.dtype).removeprefix('torch.')}[{','.join(map(str, value.shape))}]"
    if value is None or isinstance(value, (bool, int, float, str, Enum)):
        return "_".join(str(value).split())[:48]
    if isinstance(value, (tuple, list)):
        items = [_described(item, depth) for item in value[:8]]
        return f"({','.join(items)}{',...' if len(value) > 8 else ''})"
    if depth == 0:
        return type(value).__name__
    attributes = dict(getattr(value, "__dict__", {}))
    if isinstance(value, torch.nn.Module):
        # a module keeps its own parameters and buffers apart from its attributes
        registered = {
            **dict(value.named_parameters(recurse=False)),
            **dict(value.named_buffers(recurse=False)),
        }
        attributes = {**registered, **attributes}
    held = [
        f"{name}={_described(item, 0)}"
        for name, item in attributes.items()
        if not name.startswith("_")
        and (torch.is_tensor(item) or isinstance(item, (bool, int, float, str, Enum)))
    ]
    return f"{type(value).__name__}({','.join(held[:16])})"


def _trace_unkeyed(
    target: str, route_name: str, parameters: inspect.Signature, seen: set[str], args: tuple, kwargs: dict
) -> None:
    """``AKLR_TRACE_UNKEYED``: the arguments of a call that fell back out of contract, once per distinct text
    (``seen``, the target's so far)."""
    if len(seen) >= _UNKEYED_PER_TARGET:
        return
    try:
        arguments: Mapping[str, Any] = parameters.bind_partial(*args, **kwargs).arguments
    except TypeError:  # not the route's parameters: by position
        arguments = {**{str(i): arg for i, arg in enumerate(args)}, **kwargs}
    try:
        text = ";".join(f"{name}={_described(value)}" for name, value in arguments.items())
    except Exception as e:  # noqa: BLE001 -- describing a call never fails it
        text = f"undescribed:{type(e).__name__}"
    with _UNKEYED_LOCK:
        if text in seen or len(seen) >= _UNKEYED_PER_TARGET:
            return
        seen.add(text)
    # a warning, so that the line shows at any sglang log level
    _UNKEYED_LOGGER.warning(
        "[aklr unkeyed] pid=%d framework=sglang target=%s route=%s reason=%s args=%s",
        os.getpid(),
        target,
        route_name,
        FallbackReason.OUT_OF_CONTRACT.value,
        text,
    )


def _around(route: Callable, target: str) -> Callable:
    route_name = f"{route.__module__}.{route.__qualname__}"
    # read once, at start-up: a call pays nothing for the switch while it is off
    parameters = inspect.signature(route) if env.AKLR_TRACE_UNKEYED else None
    unkeyed: set[str] = set()

    def serve(orig, args, kwargs):
        result = route(*args, **kwargs)
        fallback = result if isinstance(result, FallbackReason) else None
        if (tracer := trace()) is not None and tracer.is_plugin:
            tracer.plugin("sglang", target, route_name, fallback)
        if parameters is not None and fallback is FallbackReason.OUT_OF_CONTRACT:
            _trace_unkeyed(target, route_name, parameters, unkeyed, args, kwargs)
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
