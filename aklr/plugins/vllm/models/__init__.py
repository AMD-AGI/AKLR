# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The models AKLR has a class of its own for, which vLLM builds in place of its own for the model's
architecture (ModelRegistry.register_model). Each model has a directory here. Its model.py holds the
class, a subclass of vLLM's, declared with vllm_model.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from aklr.core.platform.env import env_flag
from aklr.plugins import declare


@dataclass(frozen=True, kw_only=True)
class VllmModel:
    """A model class declared to take the place of vLLM's for an architecture."""

    architecture: str  # the model's HF architecture, which vLLM finds its class by
    cls: type  # the class
    version: str  # the vLLM versions the class is written for, as a requires has them: "==0.35.0"


T = TypeVar("T", bound=type)
_declared: list[VllmModel] = []


def vllm_model(*, architecture: str, version: str) -> Callable[[T], T]:
    """A class decorator for model.py: declares that the class takes the place of vLLM's for the
    architecture, in these versions of vLLM.
    """

    def decorate(cls: T) -> T:
        _declared.append(VllmModel(architecture=architecture, cls=cls, version=version))
        return cls

    return decorate


def declared() -> list[VllmModel]:
    """The models declared in the model.py of each directory here. One declared elsewhere is not among
    them.
    """
    return declare.gather(__name__, "model", "vllm", _declared, lambda model: model.cls.__module__)


def register() -> None:
    """Registers with vLLM the class of each model declared. A class for another vLLM than the one
    installed is left out. Nothing with AKLR_PLUGIN=0 or AKLR_PLUGIN_VLLM=0.

    Raises, and nothing is registered, for: a model.py that does not import, an architecture two classes
    name, an architecture vLLM has no model of, an architecture another plugin has registered. Registering
    again changes nothing.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_VLLM")):
        return
    from vllm import ModelRegistry  # on use: AKLR also loads without vLLM

    served: dict[str, VllmModel] = {}  # by the architecture
    for model in declared():
        name, architecture = declare.path(model.cls), model.architecture
        if not declare.is_for_installed(name, {"vllm": model.version}):
            continue
        if architecture in served:
            raise ValueError(
                f"{architecture} is named by {declare.path(served[architecture].cls)} and {name}"
            )
        if architecture not in ModelRegistry.get_supported_archs():
            raise ValueError(f"{name}: vLLM has no model of architecture {architecture}")
        registered = ModelRegistry.models[architecture]
        # vLLM's own class is registered by its module's name, as AKLR's is. A plugin's may be a class.
        module = getattr(registered, "module_name", "")
        if not (module.startswith("vllm.") or module == model.cls.__module__):
            raise ValueError(
                f"another plugin has a class for {architecture} too, {registered}: choose one with"
                " VLLM_PLUGINS, the plugins vLLM loads; AKLR's is aklr"
            )
        served[architecture] = model
    for architecture, model in served.items():
        # as "module:name", which vLLM imports the class by when it builds a model of the architecture
        ModelRegistry.register_model(architecture, declare.path(model.cls))
        declare.log_served(declare.path(model.cls), architecture)
