# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's PluggableLayers that AKLR serves, such as GateLinear. A file of vLLM's has a directory here, of
its name, which its classes share: gate_linear/ for vLLM's layers/fused_moe/router/gate_linear.py.
- operator.py holds the Operators, which know nothing of vLLM;
- pluggable_layer.py holds a subclass of each of vLLM's classes served, declared with vllm_pluggable_layer.
  It overrides the methods of vLLM's class that its Operator serves, and nothing else of it.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from aklr.core.platform.env import env_flag
from aklr.plugins import declare
from aklr.plugins.vllm.oot import register_declared


@dataclass(frozen=True, kw_only=True)
class VllmPluggableLayer:
    """A subclass declared to take the place of one of vLLM's PluggableLayers."""

    target: str  # vLLM's class, by its full name: the module that defines it, and its name
    cls: type  # the subclass
    version: str  # the vLLM versions the subclass is written for, as a requires has them: "==0.35.0"


T = TypeVar("T", bound=type)
_declared: list[VllmPluggableLayer] = []


def vllm_pluggable_layer(*, target: str, version: str) -> Callable[[T], T]:
    """A class decorator for pluggable_layer.py: declares that the class takes the place of vLLM's class
    target, in these versions of vLLM.
    """

    def decorate(cls: T) -> T:
        _declared.append(VllmPluggableLayer(target=target, cls=cls, version=version))
        return cls

    return decorate


def declared() -> list[VllmPluggableLayer]:
    """The subclasses declared in the pluggable_layer.py of each directory here. One declared elsewhere is not
    among them.
    """
    return declare.gather(__name__, "pluggable_layer", "vllm", _declared, lambda oot: oot.cls.__module__)


def register() -> None:
    """Registers the subclasses declared with vLLM (PluggableLayer.register_oot). Nothing with
    AKLR_PLUGIN=0 or AKLR_PLUGIN_VLLM=0.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_VLLM")):
        return
    from vllm.model_executor.custom_op import PluggableLayer  # on use: AKLR also loads without vLLM

    register_declared(declared(), PluggableLayer, "forward")
