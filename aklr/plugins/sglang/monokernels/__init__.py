# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's monokernels for SGLang's --enable-amd-monokernel, in place of sgl-amd-mono's: one package
per model, its spec (``spec.py``) running each decoder layer as one call of a layer op (``glm53``), as a
call or two of its layer ops (``kimik3``), as the launches vendored from sgl-amd-mono (``deepseek_v41``,
``kimi_k31``; ``VENDORED.md``), or as SGLang's forward with its small kernels fused by glue pieces
(``deepseek_v4_pro``). A spec is registered only on the SGLang releases it was tested on, as a route is hooked."""

from __future__ import annotations

import logging
import os
from importlib.metadata import entry_points

from aklr.plugins.sglang import hook
from aklr.plugins.sglang.monokernels import flag
from aklr.plugins.sglang.monokernels.flag import BACKEND, FLAG_STEPS

__all__ = ["BACKEND", "FLAG_STEPS", "register_specs"]

_LOGGER = logging.getLogger(__name__)

# each spec by HF architecture, and the SGLang releases it was tested on; an architecture several models share
# maps each model's config model_type to its spec (family.py)
SPECS = {
    "GlmMoeDsaForCausalLM": ("aklr.plugins.sglang.monokernels.glm53.spec:SPEC", ("0.5.23",)),
    "GlmMoeDsaForCausalLMNextN": ("aklr.plugins.sglang.monokernels.glm53.draft:SPEC", ("0.5.23",)),
    "KimiK3ForConditionalGeneration": ("aklr.plugins.sglang.monokernels.kimik3.spec:SPEC", ("0.5.23",)),
    "DeepseekV4ForCausalLM": {
        "deepseek_v41": ("aklr.plugins.sglang.monokernels.deepseek_v41.spec:SPEC", ("0.5.23",)),
        "deepseek_v4": ("aklr.plugins.sglang.monokernels.deepseek_v4_pro.spec:SPEC", ("0.5.23",)),
    },
    "DeepseekV4ForCausalLMDSpark": {
        "deepseek_v41": ("aklr.plugins.sglang.monokernels.deepseek_v41.draft:SPEC", ("0.5.23",)),
        "deepseek_v4": ("aklr.plugins.sglang.monokernels.deepseek_v4_pro.draft:SPEC", ("0.5.23",)),
    },
    "KimiK31ForConditionalGeneration": (
        "aklr.plugins.sglang.monokernels.kimi_k31.spec:SPEC",
        ("0.5.24.dev809",),
    ),
}


def register_specs() -> None:
    """Register with SGLang every spec tested on the installed release; on another, none, and no spec module
    is imported (a release before the monokernel interface lacks it). Beside sgl-amd-mono, of which SGLang takes
    one spec an architecture, none either, but a spec whose package declares it on without the flag
    (``flag.register``)."""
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
    flag.register(tested, is_beside=_loads_sgl_amd_mono())


def _loads_sgl_amd_mono() -> bool:
    """Whether SGLang's load_plugins runs sgl-amd-mono's entry point: installed and not left out
    by SGLANG_PLUGINS."""
    allowed = {n.strip() for n in os.environ.get("SGLANG_PLUGINS", "").split(",") if n.strip()}
    if allowed and "sgl_amd_mono" not in allowed:
        return False
    return any(ep.name == "sgl_amd_mono" for ep in entry_points(group="sglang.srt.plugins"))
