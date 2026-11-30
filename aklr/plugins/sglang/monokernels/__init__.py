# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's monokernels for SGLang's --enable-amd-monokernel, in place of sgl-amd-mono's: one package
per model, its spec (``spec.py``) running each decoder layer as one call of a layer op (``glm53``) or as
the launches vendored from sgl-amd-mono (``deepseek_v41``, ``VENDORED.md``). A spec is registered only on
the SGLang releases it was tested on, as a route is hooked."""

from __future__ import annotations

import logging
import os
from importlib.metadata import entry_points

from aklr.plugins.sglang import hook

__all__ = ["register_specs"]

_LOGGER = logging.getLogger(__name__)

# the backend SGLang's --enable-amd-monokernel looks specs up under
BACKEND = "amd"
# each spec by HF architecture, and the SGLang releases it was tested on
SPECS = {
    "GlmMoeDsaForCausalLM": ("aklr.plugins.sglang.monokernels.glm53.spec:SPEC", ("0.5.23",)),
    "GlmMoeDsaForCausalLMNextN": ("aklr.plugins.sglang.monokernels.glm53.draft:SPEC", ("0.5.23",)),
    "DeepseekV4ForCausalLM": ("aklr.plugins.sglang.monokernels.deepseek_v41.spec:SPEC", ("0.5.23",)),
    "DeepseekV4ForCausalLMDSpark": ("aklr.plugins.sglang.monokernels.deepseek_v41.draft:SPEC", ("0.5.23",)),
}
# the models whose servers AKLR passes the flag for, by architecture: their hf_config.model_type (DeepSeek-V4
# is served by DeepSeek-V4.1's class, and has no spec). An e2e recipe is one command for AKLR on and off, and
# the flag without a spec stops start-up: the recipe cannot pass it
FLAGGED = {"DeepseekV4ForCausalLM": "deepseek_v41"}
# "0": aklr passes no flag, so a flagged model's server runs SGLang's own forward unless its command line
# passes --enable-amd-monokernel (an e2e recipe's AKLR-on run without the monokernel)
ENV_PASS_FLAG = "AKLR_SGLANG_MONOKERNEL"


def register_specs() -> None:
    """Register with SGLang every spec tested on the installed release; on another, none, and no spec module
    is imported (a release before the monokernel interface lacks it). Beside sgl-amd-mono, none either: SGLang
    takes one spec an architecture (``_ask_for_one_plugin``)."""
    installed = hook.sglang_version()
    tested = {arch: path for arch, (path, versions) in SPECS.items() if installed in versions}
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

    for architecture, path in tested.items():
        register(backend=BACKEND, architecture=architecture, path=path)
    if flagged := {arch: FLAGGED[arch] for arch in tested if arch in FLAGGED}:
        _pass_the_flag(flagged)


def _pass_the_flag(flagged: dict) -> None:
    """--enable-amd-monokernel for a server of ``flagged`` whose command line does not pass it, where the
    spec's start-up checks accept its setup; one they refuse keeps SGLang's forward, the reasons logged."""
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook

    @register_resolution_hook("handle_amd_monokernel")
    def flag(server_args, previous):
        # as SGLang's own step reads them, and checks them
        from sglang.srt.arg_groups.overrides import declare_resolution, model_config_of, resolving_view
        from sglang.srt.kernel_plugins.amd.binding import device_isa, monokernel_disable_reasons

        cfg, model_config = resolving_view(server_args), model_config_of(server_args)
        if not cfg.enable_amd_monokernel and (served := _flagged(model_config.hf_config, flagged)):
            if not _passes_the_flag():
                _LOGGER.warning("aklr's monokernel for %s is off: %s=0", served, ENV_PASS_FLAG)
                return previous(server_args)
            try:
                _, reasons = monokernel_disable_reasons(cfg=cfg, model_config=model_config, isa=device_isa())
            except Exception as e:  # noqa: BLE001 - a check that cannot run is a refusal, not a failed start
                reasons = [f"checking the setup: {type(e).__name__}: {e}"]
            if reasons:
                _LOGGER.warning(
                    "aklr leaves %s on sglang's own forward; its monokernel spec refuses this setup:\n  - %s",
                    served,
                    "\n  - ".join(reasons),
                )
            else:
                declare_resolution(server_args, __name__, enable_amd_monokernel=True)
                _LOGGER.warning("aklr passes --enable-amd-monokernel for %s", served)
        previous(server_args)


def _passes_the_flag() -> bool:
    value = os.environ.get(ENV_PASS_FLAG) or "1"
    if value not in ("0", "1"):
        raise ValueError(ENV_PASS_FLAG + "=" + repr(value) + ": expected '1' or '0'")
    return value == "1"


def _flagged(hf_config, flagged: dict) -> str:
    """The architectures of ``flagged`` this model is, comma-separated."""
    model_type = getattr(hf_config, "model_type", None)
    return ", ".join(
        arch for arch in hf_config.architectures or () if arch in flagged and flagged[arch] == model_type
    )


def _ask_for_one_plugin(tested: dict) -> None:
    """Beside sgl-amd-mono: --enable-amd-monokernel on a model aklr has a spec for stops start-up and asks for
    one plugin."""
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook

    @register_resolution_hook("handle_amd_monokernel")
    def one_plugin(server_args, previous):
        # as SGLang's own step reads them
        from sglang.srt.arg_groups.overrides import model_config_of, resolving_view

        hf_config = model_config_of(server_args).hf_config
        if resolving_view(server_args).enable_amd_monokernel:
            if served := [arch for arch in hf_config.architectures or () if arch in tested]:
                raise ValueError(
                    f"--enable-amd-monokernel: aklr (AKLR_SGLANG_PLUGIN=1, a spec for {', '.join(served)}) and "
                    "sgl_amd_mono are both loaded, and SGLang takes one. Choose with SGLANG_PLUGINS=aklr or "
                    "SGLANG_PLUGINS=sgl_amd_mono (or AKLR_SGLANG_PLUGIN=0)"
                )
        elif served := _flagged(hf_config, {arch: FLAGGED[arch] for arch in tested if arch in FLAGGED}):
            # the flag aklr would pass (_pass_the_flag): the server runs, without the monokernel
            _LOGGER.warning(
                "aklr's monokernel for %s is off: sglang loads sgl_amd_mono too. SGLANG_PLUGINS=aklr leaves it out",
                served,
            )
        previous(server_args)


def _loads_sgl_amd_mono() -> bool:
    """Whether SGLang's load_plugins runs sgl-amd-mono's entry point: installed and not left out
    by SGLANG_PLUGINS."""
    allowed = {n.strip() for n in os.environ.get("SGLANG_PLUGINS", "").split(",") if n.strip()}
    if allowed and "sgl_amd_mono" not in allowed:
        return False
    return any(ep.name == "sgl_amd_mono" for ep in entry_points(group="sglang.srt.plugins"))
