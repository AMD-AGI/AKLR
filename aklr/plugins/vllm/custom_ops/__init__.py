# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's CustomOps that AKLR serves, such as SiluAndMul. A file of vLLM's has a directory here, of its
name, which its classes share: activation/ for vllm/model_executor/layers/activation.py.
- operator.py holds the Operators, which know nothing of vLLM;
- custom_op.py holds a subclass of each of vLLM's classes served, declared with vllm_custom_op. It overrides
  the methods of vLLM's class that its Operator serves, and nothing else of it.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from aklr.core.platform.env import env_flag
from aklr.plugins import declare
from aklr.plugins.vllm.oot import register_declared


@dataclass(frozen=True, kw_only=True)
class VllmCustomOp:
    """A subclass declared to take the place of one of vLLM's CustomOps."""

    target: str  # vLLM's class, by its full name: the module that defines it, and its name
    cls: type  # the subclass
    version: str  # the vLLM versions the subclass is written for, as a requires has them: "==0.35.0"


T = TypeVar("T", bound=type)
_declared: list[VllmCustomOp] = []


def vllm_custom_op(*, target: str, version: str) -> Callable[[T], T]:
    """A class decorator for custom_op.py: declares that the class takes the place of vLLM's class target,
    in these versions of vLLM.
    """

    def decorate(cls: T) -> T:
        _declared.append(VllmCustomOp(target=target, cls=cls, version=version))
        return cls

    return decorate


def declared() -> list[VllmCustomOp]:
    """The subclasses declared in the custom_op.py of each directory here. One declared elsewhere is not
    among them.
    """
    return declare.gather(__name__, "custom_op", "vllm", _declared, lambda oot: oot.cls.__module__)


def register() -> None:
    """Registers the subclasses declared with vLLM (CustomOp.register_oot). Nothing with AKLR_PLUGIN=0 or
    AKLR_PLUGIN_VLLM=0.

    A CustomOp's own forward takes any arguments, so a subclass's forward is checked against vLLM's
    forward_native; any other method it overrides against vLLM's of that name.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_VLLM")):
        return
    from vllm.model_executor.custom_op import CustomOp  # on use: AKLR also loads without vLLM

    register_declared(declared(), CustomOp, "forward_native")
