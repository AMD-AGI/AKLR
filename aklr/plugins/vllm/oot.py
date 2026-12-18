# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The registration custom_ops/ and pluggable_layers/ share.

vLLM keeps one table of out-of-tree (OOT) classes for its CustomOps and its PluggableLayers
(vllm/model_executor/custom_op.py): wherever it creates a class named there, the object is of the class
registered. This module checks the subclasses the two declare, and registers them. A subclass that is not
what its declaration says raises, and vLLM does not start.
"""

from collections.abc import Sequence
from typing import Protocol

from aklr.plugins import declare


class OotDeclaration(Protocol):
    """What the two declare: a subclass to take the place of one of vLLM's classes."""

    @property
    def target(self) -> str: ...

    @property
    def cls(self) -> type: ...

    @property
    def version(self) -> str: ...


def register_declared(declared: Sequence[OotDeclaration], base: type, method: str) -> None:
    """Registers with vLLM the subclasses declared. base is CustomOp or PluggableLayer. method is the
    method of vLLM's class whose parameters a subclass's forward is to take. A subclass for another vLLM
    than the one installed is left out.

    Raises, and nothing is registered, for: a subclass that fails _original's check, a class's name two
    subclasses are for, a class another plugin has registered. Registering again changes nothing.
    """
    from vllm.model_executor.custom_op import op_registry_oot  # on use: AKLR also loads without vLLM

    # by the name of vLLM's class, which vLLM's table goes by: the declaration, and vLLM's class
    served: dict[str, tuple[OotDeclaration, type]] = {}
    for oot in declared:
        path = declare.path(oot.cls)
        if not declare.is_for_installed(path, {"vllm": oot.version}):
            continue
        original = _original(oot, base, method)
        name = original.__name__
        if name in served:
            raise ValueError(f"{name} is named by {declare.path(served[name][0].cls)} and {path}")
        registered = op_registry_oot.get(name)
        if registered not in (None, oot.cls):
            raise ValueError(
                f"another plugin has a class for {name} too, {declare.path(registered)}: choose one with"
                " VLLM_PLUGINS, the plugins vLLM loads; AKLR's is aklr"
            )
        served[name] = (oot, original)
    for name, (oot, original) in served.items():
        if name not in op_registry_oot:
            base.register_oot(oot.cls, name=name)  # type: ignore[attr-defined]  # vLLM's base class
            # register_oot names the subclass by name. vLLM's custom_ops setting ("+silu_and_mul") goes
            # by the name the original is registered under, so the subclass keeps that one.
            if hasattr(original, "name"):
                oot.cls.name = original.name  # type: ignore[attr-defined]  # vLLM's name of a class
        declare.log_served(declare.path(oot.cls), oot.target)


def _original(oot: OotDeclaration, base: type, method: str) -> type:
    """vLLM's class that the declared subclass takes the place of. Raises ValueError unless:
    - the target is a class of vLLM's that is a base, named by the module that defines it;
    - the subclass inherits it, and nothing else;
    - each method the subclass defines, but __init__, is a method of the target, with its parameters. It
      defines one at the least. Which method to override is the subclass's own choice. Its forward is to
      take the parameters of the target's method: a CustomOp's own forward takes any.
    """
    if not oot.target.startswith("vllm."):
        raise ValueError(f"{declare.path(oot.cls)}: {oot.target} is not a class of vLLM's, by its full name")
    original = declare.engine_class(oot.cls, oot.target)
    if not issubclass(original, base):
        raise ValueError(f"{declare.path(oot.cls)}: {oot.target} is no {base.__name__}")
    declare.check_overrides(oot.cls, original, oot.target, forward_as=method)
    return original
