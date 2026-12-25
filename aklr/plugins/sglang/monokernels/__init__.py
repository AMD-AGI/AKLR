# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Models AKLR serves a whole step of, through sglang's mono-kernel entry
(sglang.kernels.plugin_kernels.amd), which a server started with --enable-amd-monokernel uses. Each model
has a directory here: its __init__.py declares it with sgl_monokernel, and its spec.py holds SPEC, the
MonoSpec sglang imports when a server of the model starts. A directory may declare its model's draft model
too, which sglang loads as a model of its own: its SPEC is in another module of the directory. A spec
picks the kernels of its model's parts with choose.py's choose_kernels.
"""

from dataclasses import dataclass
from typing import Any

from aklr.core.platform.env import env_flag
from aklr.plugins import declare

BACKEND = "amd"  # the backend --enable-amd-monokernel serves


@dataclass(frozen=True, kw_only=True)
class SglMonokernel:
    """A model AKLR has a mono kernel for."""

    package: str  # the model's directory here, as a module
    architecture: str  # the model's HF architecture
    # its HF model type: sglang finds a spec registered with one before a spec for the architecture alone
    model_type: str
    # the sglang versions the spec is written for, as a requires has them: "==1.0.0" or ">=1.0.0,<=1.0.1"
    version: str
    spec: str = "spec"  # the module of the directory that holds its spec: <package>.<spec>:SPEC

    @property
    def path(self) -> str:
        """Its spec, as sglang imports it."""
        return f"{self.package}.{self.spec}:SPEC"


_declared: list[SglMonokernel] = []


def sgl_monokernel(
    *, package: str, architecture: str, model_type: str, version: str, spec: str = "spec"
) -> None:
    """In a model's __init__.py, package its __name__: declares the model, or its draft model, whose spec
    is in another module than spec.py. No decorator: a spec is an object sglang imports when it needs it,
    not a class this could stand above.
    """
    _declared.append(
        SglMonokernel(
            package=package, architecture=architecture, model_type=model_type, version=version, spec=spec
        )
    )


def declared() -> list[SglMonokernel]:
    """The models declared in the __init__.py of each directory here. One declared elsewhere is not among
    them.
    """
    return declare.gather(__name__, None, "sglang", _declared, lambda model: model.package)


def register() -> None:
    """Registers with sglang the spec of each model declared, for the sglang installed. Nothing with
    AKLR_PLUGIN=0 or AKLR_PLUGIN_SGLANG=0.
    """
    if not (env_flag("AKLR_PLUGIN") and env_flag("AKLR_PLUGIN_SGLANG")):
        return
    from sglang.kernels.plugin_kernels.amd.spec import register as register_spec

    for model in declared():
        if not declare.is_for_installed(model.path, {"sglang": model.version}):
            continue
        register_spec(
            backend=BACKEND, architecture=model.architecture, path=model.path, model_type=model.model_type
        )
        declare.log_served(model.path, f"the steps of {model.architecture}")


def conflict_reasons(hf_config: Any) -> list[str]:
    """Why a server of the model cannot start, as a spec's config_disable_reasons gives it: another plugin
    has a mono kernel for the model too, and the user is to choose one. Nothing where AKLR's is the only.
    """
    from sglang.kernels.plugin_kernels.amd.spec import spec_registered

    # AKLR registers with a model type, so a spec for the architecture alone is another plugin's
    if not spec_registered(backend=BACKEND, architectures=hf_config.architectures, model_type=None):
        return []
    return [
        f"another plugin has a mono kernel for {hf_config.architectures} too: choose one with"
        " SGLANG_PLUGINS, the plugins sglang loads; AKLR's is aklr"
    ]
