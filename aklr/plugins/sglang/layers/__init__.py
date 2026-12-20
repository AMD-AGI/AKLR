# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's layers that AKLR serves: the classes its models share, under sglang.srt.layers, such as
SiluAndMul. A directory here is a file of sglang's, which its classes share: activation/ for
sglang/srt/layers/activation.py, attention/qsa/qsa_indexer/ for the qsa_indexer.py of
sglang/srt/layers/attention/qsa/. Lint holds the directories to that
(scripts/lint/check_plugin_layout.py), by the targets as they are written; that a target is written as
sglang defines the class, register checks.
- operator.py holds the Operators, which know nothing of sglang;
- layer.py holds a subclass of each of sglang's classes served, declared with sgl_layer. It overrides the
  methods of sglang's class that its Operator serves, and nothing else of it.

sglang puts the subclass in the place of its class (HookType.REPLACE): whatever builds the class
afterwards builds the subclass. A class sglang derived from it before is another class, and stays
sglang's.
"""

from collections.abc import Callable
from dataclasses import dataclass
from types import FunctionType
from typing import TypeVar

from aklr.core.platform.env import env_flag
from aklr.plugins import declare

NAMESPACE = "sglang.srt.layers."  # where sglang keeps the layers its models share


@dataclass(frozen=True, kw_only=True)
class SglLayer:
    """A subclass declared to take the place of one of sglang's layer classes."""

    target: str  # sglang's class, by its full name: the module that defines it, and its name
    cls: type  # the subclass
    version: str  # the sglang versions the subclass is written for, as a requires has them: "==1.0.0"


T = TypeVar("T", bound=type)
_declared: list[SglLayer] = []


def sgl_layer(*, target: str, version: str) -> Callable[[T], T]:
    """A class decorator for layer.py: declares that the class takes the place of sglang's class target,
    in these versions of sglang.
    """

    def decorate(cls: T) -> T:
        _declared.append(SglLayer(target=target, cls=cls, version=version))
        return cls

    return decorate


def declared() -> list[SglLayer]:
    """The layers declared in the layer.py of each directory here, at whatever depth. One declared
    elsewhere is not among them.
    """
    return declare.gather(
        __name__, "layer", "sglang", _declared, lambda layer: layer.cls.__module__, nested=True
    )


def register() -> None:
    """Has sglang put each subclass declared in the place of its target, by its HookRegistry. A subclass
    for another sglang than the one installed is left out. Nothing with AKLR_PLUGIN=0 or
    AKLR_PLUGIN_SGLANG=0. sglang applies the hooks once its plugins are loaded.

    Raises, and no class is replaced, for: a layer.py that does not import, a target two subclasses name,
    a subclass that fails _check.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_SGLANG")):
        return
    from sglang.srt.plugins.hook_registry import (  # on use: AKLR also loads without sglang
        HookRegistry,
        HookType,
    )

    served: dict[str, SglLayer] = {}  # by the target
    for layer in declared():
        name = declare.path(layer.cls)
        if not declare.is_for_installed(name, {"sglang": layer.version}):
            continue
        if layer.target in served:
            raise ValueError(
                f"{layer.target} is named by {declare.path(served[layer.target].cls)} and {name}"
            )
        _check(layer)
        served[layer.target] = layer
    for target, layer in served.items():
        HookRegistry.register(target, layer.cls, HookType.REPLACE)
        declare.log_served(declare.path(layer.cls), target)


def _check(layer: SglLayer) -> None:
    """Raises ValueError unless the subclass may take the place of its target:
    - the target is a public class under sglang.srt.layers, named by the module that defines it;
    - the subclass inherits it, and nothing else;
    - each method the subclass defines, but __init__, is a method of the target, with its parameters. It
      defines one at the least. Which method to override is the layer's own choice;
    - it sets no attribute the target has, such as a BaseFusedOp's priority, which orders the backends its
      forward picks from. A name of its own, such as a constant, it may set.
    """
    name = declare.path(layer.cls)
    if not layer.target.startswith(NAMESPACE) or layer.target.rpartition(".")[2].startswith("_"):
        raise ValueError(f"{name}: {layer.target} is not a public class under {NAMESPACE}")
    original = declare.engine_class(layer.cls, layer.target)
    declare.check_overrides(layer.cls, original, layer.target)
    for attribute, value in vars(layer.cls).items():
        # not what Python itself puts in a class: its __doc__ and the like, and an abstract base class's data
        own = attribute.startswith("__") or attribute == "_abc_impl"
        method = isinstance(value, (FunctionType, staticmethod, classmethod))
        if not (own or method) and hasattr(original, attribute):
            raise ValueError(
                f"{name} sets {attribute}, which is {layer.target}'s: only its methods may be overridden"
            )
