# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's monokernels for SGLang's --enable-amd-monokernel, in place of sgl-amd-mono's: one package
per model, its spec (``spec.py``) running each decoder layer as one call of a layer op (``glm53``), as a
call or two of its layer ops (``kimik3``), as the launches vendored from sgl-amd-mono (``deepseek_v41``,
``VENDORED.md``), or as SGLang's forward with its small kernels fused by glue pieces (``deepseek_v4_pro``). A
spec is registered only on the SGLang releases it was tested on, as a route is hooked."""

from __future__ import annotations

import inspect
import logging
import os
from importlib.metadata import entry_points

from aklr.plugins.sglang import hook

__all__ = ["BACKEND", "FLAG_STEPS", "register_specs"]

_LOGGER = logging.getLogger(__name__)

# the backend SGLang's --enable-amd-monokernel looks specs up under
BACKEND = "amd"
# SGLang's resolution step that reads --enable-amd-monokernel: its name from 0.5.24, and in 0.5.23
FLAG_STEPS = ("handle_monokernel", "handle_amd_monokernel")
# each spec by HF architecture, and the SGLang releases it was tested on; an architecture several models share
# maps each model's config model_type to its spec: registered under its model_type where SGLang's register takes
# one (1.0.0), else behind their family (family.py)
SPECS = {
    "GlmMoeDsaForCausalLM": ("aklr.plugins.sglang.monokernels.glm53.spec:SPEC", ("0.5.23", "1.0.0")),
    "GlmMoeDsaForCausalLMNextN": ("aklr.plugins.sglang.monokernels.glm53.draft:SPEC", ("0.5.23", "1.0.0")),
    # not on 1.0.0: its gfx950 aiter path feeds the routed experts from an fp32 fused front (KimiK3MoE._front_fp32),
    # which kimik3_post_attn's bf16 front does not compute; every MoE layer would refuse it at start-up
    "KimiK3ForConditionalGeneration": ("aklr.plugins.sglang.monokernels.kimik3.spec:SPEC", ("0.5.23",)),
    "DeepseekV4ForCausalLM": {
        "deepseek_v41": ("aklr.plugins.sglang.monokernels.deepseek_v41.spec:SPEC", ("0.5.23", "1.0.0")),
        "deepseek_v4": ("aklr.plugins.sglang.monokernels.deepseek_v4_pro.spec:SPEC", ("0.5.23", "1.0.0")),
    },
    "DeepseekV4ForCausalLMDSpark": {
        "deepseek_v41": ("aklr.plugins.sglang.monokernels.deepseek_v41.draft:SPEC", ("0.5.23", "1.0.0")),
        "deepseek_v4": ("aklr.plugins.sglang.monokernels.deepseek_v4_pro.draft:SPEC", ("0.5.23", "1.0.0")),
    },
}


def register_specs() -> None:
    """Register with SGLang every spec tested on the installed release; on another, none, and no spec module
    is imported (a release before the monokernel interface lacks it). Beside sgl-amd-mono, none either: SGLang
    takes one spec an architecture (``_ask_for_one_plugin``)."""
    installed = hook.sglang_version()
    tested = {}
    for arch, entry in SPECS.items():
        if isinstance(entry, dict):
            # models sharing the architecture, by model_type: SGLang gets their family (family.py)
            if any(installed in versions for _, versions in entry.values()):
                tested[arch] = f"{__name__}.family:{arch}"
        elif installed in entry[1]:
            tested[arch] = entry[0]
    if untested := [arch for arch in SPECS if arch not in tested]:
        # a warning, as hook.install's: the line shows at any sglang log level
        _LOGGER.warning(
            "aklr registers no monokernel spec for %s on sglang %s, untested on it",
            ", ".join(untested),
            installed,
        )
    if not tested:
        return
    if _loads_sgl_amd_mono():
        _ask_for_one_plugin(tested)
        return
    from sglang.kernels.plugin_kernels.amd.spec import register

    by_model_type = "model_type" in inspect.signature(register).parameters
    for architecture, path in tested.items():
        members = SPECS[architecture]
        if not (by_model_type and isinstance(members, dict)):
            register(backend=BACKEND, architecture=architecture, path=path)
            continue
        # SGLang from 1.0.0 looks a spec up by (architecture, model_type): each member stands on its own
        for model_type, (member, versions) in members.items():
            if installed in versions:
                register(backend=BACKEND, architecture=architecture, path=member, model_type=model_type)


def _ask_for_one_plugin(tested: dict) -> None:
    """Beside sgl-amd-mono: --enable-amd-monokernel on a model aklr has a spec for stops start-up and asks for
    one plugin. SGLang's step that reads the flag is wrapped by the name the release gives it."""
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook

    def one_plugin(server_args, previous):
        # as SGLang's own step reads them
        from sglang.srt.arg_groups.overrides import model_config_of, resolving_view

        if resolving_view(server_args).enable_amd_monokernel:
            architectures = model_config_of(server_args).hf_config.architectures or ()
            if served := [arch for arch in architectures if arch in tested]:
                raise ValueError(
                    f"--enable-amd-monokernel: aklr (AKLR_SGLANG_PLUGIN=1, a spec for {', '.join(served)}) and "
                    "sgl_amd_mono are both loaded, and SGLang takes one. Choose with SGLANG_PLUGINS=aklr or "
                    "SGLANG_PLUGINS=sgl_amd_mono (or AKLR_SGLANG_PLUGIN=0)"
                )
        previous(server_args)

    for name in FLAG_STEPS:
        try:
            wrap = register_resolution_hook(name)
        except ValueError:  # this release names the step the other way
            continue
        wrap(one_plugin)
        return
    raise ValueError(f"sglang {hook.sglang_version()} has no --enable-amd-monokernel step among {FLAG_STEPS}")


def _loads_sgl_amd_mono() -> bool:
    """Whether SGLang's load_plugins runs sgl-amd-mono's entry point: installed and not left out
    by SGLANG_PLUGINS."""
    allowed = {n.strip() for n in os.environ.get("SGLANG_PLUGINS", "").split(",") if n.strip()}
    if allowed and "sgl_amd_mono" not in allowed:
        return False
    return any(ep.name == "sgl_amd_mono" for ep in entry_points(group="sglang.srt.plugins"))
