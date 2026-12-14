# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Every AKLR route a tree declares for the installed framework, checked against the framework's own function as
the hook checks it when a server starts, on the CPU: no server, no card.

validate tests an op and installs no route: a route whose parameters differ from the function it replaces (a
name, a kind, the order, a method's first parameter `self`) passes validate everywhere and ends the server's start.
On 12-13 a vLLM route whose first parameter was `spec`, where vLLM's method takes `self`, cost a K3.1 milestone's
on arm its whole slot (rc 1). Run this in the framework's image, from the tree, before an arm is served.

vLLM: the hook's own check (`aklr.plugins.vllm.hook`, a route's parameter names and kinds in order equal to its
callee's) and that the caller calls the callee by name. SGLang: its hook checks nothing at start, so a mismatch
shows at the route's first call; the same names, kinds and order are held here (an `around` route's first
parameter is SGLang's own call)."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from dataclasses import dataclass


@dataclass
class Checked:
    route: str  # the route's module.qualname
    target: str  # the framework function it replaces
    problem: str  # "" where it matches


def _parameters(fn) -> list[tuple[str, object]]:
    return [(p.name, p.kind) for p in inspect.signature(fn).parameters.values()]


def _declared(framework: str) -> None:
    """Import every route declaration of `framework`'s plugin, as its install does."""
    from aklr.core.contract.locate import op_packages

    plugin = f"aklr.plugins.{framework}"
    importlib.import_module(plugin)
    for name in ("layers", "models"):
        try:
            importlib.import_module(f"{plugin}.{name}")
        except ModuleNotFoundError as e:
            if e.name != f"{plugin}.{name}":
                raise
    for package in op_packages():
        if package.startswith(f"{plugin}."):
            try:
                importlib.import_module(f"{package}.api")
            except ModuleNotFoundError as e:
                if e.name != f"{package}.api":
                    raise


def _name(route) -> str:
    return f"{route.__module__}.{route.__qualname__}"


def check_vllm() -> tuple[str, list[Checked], int]:
    """(vLLM's version, each route declared for it checked, routes declared for other versions)."""
    from aklr.plugins.vllm import hook

    _declared("vllm")
    installed = hook.vllm_version()
    checked, other = [], 0
    for r in hook.routes():
        if installed not in r.versions:
            other += 1
            continue
        try:
            try:
                callee = pkgutil.resolve_name(r.callee)
            except Exception as e:  # noqa: BLE001
                # an import the environment fails (vLLM 0.35's model modules ask rocminfo for the arch on import:
                # a box with its cards hidden finds none), not the route: said apart
                checked.append(
                    Checked(_name(r.route), r.callee, f"cannot import it here: {type(e).__name__}: {e}")
                )
                continue
            try:
                hook._signature_validator(r.route, r.callee)(callee)
                problem = ""
            except RuntimeError:
                problem = f"parameters {_parameters(r.route)}, vLLM's {_parameters(callee)}"
            if not problem:
                source = inspect.getsource(pkgutil.resolve_name(r.caller))
                if not hook._calls(source, r.callee.rsplit(".", 1)[-1]):
                    problem = f"{r.caller} does not call it"
        except Exception as e:  # noqa: BLE001 (each route's own failure is the finding)
            problem = f"{type(e).__name__}: {e}"
        checked.append(Checked(_name(r.route), r.callee, problem))
    return installed, checked, other


def check_sglang() -> tuple[str, list[Checked], int]:
    """(SGLang's version, each route its policy admits checked, routes outside it)."""
    from aklr.plugins.sglang import hook

    _declared("sglang")
    installed = hook.sglang_version()
    checked, other = [], 0
    for r in hook.routes():
        if not hook.sglang_version_matches(installed, r.versions):
            other += 1
            continue
        try:
            target = pkgutil.resolve_name(r.target)
            mine, theirs = _parameters(r.route), _parameters(target)
            if r.around:
                mine = mine[1:]
            problem = "" if mine == theirs else f"parameters {mine}, SGLang's {theirs}"
        except Exception as e:  # noqa: BLE001
            problem = f"{type(e).__name__}: {e}"
        checked.append(Checked(_name(r.route), r.target, problem))
    return installed, checked, other


def main(framework: str) -> int:
    installed, checked, other = (check_vllm if framework == "vllm" else check_sglang)()
    bad = [c for c in checked if c.problem]
    for c in checked:
        print(
            f"{'FAIL' if c.problem else 'ok  '} {c.target} <- {c.route}{': ' + c.problem if c.problem else ''}"
        )
    print(
        f"{framework} {installed}: {len(checked)} routes declared for it, {len(bad)} failing; "
        f"{other} declared for other versions only"
    )
    return 1 if bad else 0
