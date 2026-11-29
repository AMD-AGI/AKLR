# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's monokernels for SGLang's --enable-amd-monokernel (RFC sgl-project/sglang#43949), in place of
sgl-amd-mono's: one package per model, its spec (``spec.py``) and the kernels it launches.

Two things happen under ``AKLR_SGLANG_PLUGIN=1`` on an SGLang release a spec was tested on:

- AKLR's spec stands in for sgl-amd-mono's of the same architecture (``stand_in``): SGLang takes one spec
  an architecture, and its ROCm images load sgl-amd-mono;
- a server of ``SELECTED`` whose setup the spec's own start-up checks accept gets --enable-amd-monokernel
  without its command line passing it (``register``); a setup they refuse keeps SGLang's standard forward.

``AKLR_SGLANG_MONOKERNEL=0`` turns both off."""

from __future__ import annotations

import logging
import os

from aklr.plugins.sglang import hook
from aklr.plugins.sglang.hook import sglang_route

__all__ = ["BACKEND", "ENV_MONOKERNEL", "SELECTED", "SPECS", "register", "stand_in"]

_LOGGER = logging.getLogger(__name__)

# "0": the monokernel is the server's own flag's and sgl-amd-mono's
ENV_MONOKERNEL = "AKLR_SGLANG_MONOKERNEL"
# the backend SGLang's --enable-amd-monokernel looks specs up under
BACKEND = "amd"
# each spec by HF architecture, and the SGLang releases it was tested on
SPECS = {
    "DeepseekV4ForCausalLM": ("aklr.plugins.sglang.monokernels.deepseek_v41.spec:SPEC", ("0.5.23",)),
    "DeepseekV4ForCausalLMDSpark": ("aklr.plugins.sglang.monokernels.deepseek_v41.draft:SPEC", ("0.5.23",)),
}
# the servers AKLR turns the flag on for, by architecture: their hf_config.model_type (DeepSeek-V4 is
# served by DeepSeek-V4.1's class, and has no spec)
SELECTED = {"DeepseekV4ForCausalLM": "deepseek_v41"}


def _enabled() -> bool:
    value = os.environ.get(ENV_MONOKERNEL) or "1"
    if value not in ("0", "1"):
        raise ValueError(f"{ENV_MONOKERNEL}={value!r}: expected '1' or '0'")
    return value == "1"


def _tested() -> dict[str, str]:
    """``architecture -> spec path`` of the specs tested on the installed SGLang."""
    installed = hook.sglang_version()
    return {
        architecture: path
        for architecture, (path, versions) in SPECS.items()
        if hook.sglang_version_matches(installed, versions)
    }


def register() -> None:
    """Wrap SGLang's ``handle_amd_monokernel`` resolution step, on a release a spec was tested on; on
    another, nothing is wrapped and no SGLang module is imported (a release before the monokernel
    interface lacks them)."""
    if not _enabled() or not _tested():
        return
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook

    register_resolution_hook("handle_amd_monokernel")(_select)


def stand_in() -> None:
    """Put AKLR's tested specs in place of the ones registered for their architectures. SGLang's
    ``register`` refuses a second spec for an architecture, and sgl-amd-mono registers its own in every
    process, before or after AKLR's plugin runs: so this runs once every plugin has, in the launcher's
    resolution (``_select``) and in each scheduler before it loads its model (``_load_model``)."""
    if not _enabled():
        return
    tested = _tested()
    if not tested:
        return
    # SGLang's registry itself: its register() is the only public way in, and it refuses a replacement
    from sglang.kernels.plugin_kernels.amd.spec import _REGISTRY

    _REGISTRY.setdefault(BACKEND, {}).update(tested)


def _select(server_args, previous) -> None:
    """SGLang's ``handle_amd_monokernel`` step: before it, AKLR's specs stand in on a server of an
    architecture they cover, and a server of ``SELECTED`` that does not pass the flag gets it when the
    spec accepts its setup."""
    from sglang.srt.arg_groups.overrides import declare_resolution, model_config_of, resolving_view

    cfg = resolving_view(server_args)
    model_config = model_config_of(server_args)
    hf_config = model_config.hf_config
    architectures = [a for a in hf_config.architectures or () if a in _tested()]
    if architectures:
        stand_in()
        selected = [a for a in architectures if SELECTED.get(a) == getattr(hf_config, "model_type", None)]
        if selected and not cfg.enable_amd_monokernel:
            reasons = _refusals(cfg, model_config)
            if reasons:
                _LOGGER.warning(
                    "aklr leaves %s on sglang's standard forward; its monokernel spec refuses this setup:"
                    "\n  - %s",
                    selected[0],
                    "\n  - ".join(reasons),
                )
            else:
                declare_resolution(server_args, __name__, enable_amd_monokernel=True)
                # a warning, as hook.install's: the line shows at any sglang log level
                _LOGGER.warning("aklr turns --enable-amd-monokernel on for %s", selected[0])
    previous(server_args)


def _refusals(cfg, model_config) -> list[str]:
    """The reasons the spec SGLang looks up for this server refuses its setup; none when it accepts."""
    from sglang.srt.kernel_plugins.amd.binding import device_isa, monokernel_disable_reasons

    try:
        _, reasons = monokernel_disable_reasons(cfg=cfg, model_config=model_config, isa=device_isa())
    except Exception as e:  # noqa: BLE001 - a check that cannot run is a refusal, not a failed start
        reasons = [f"checking the setup: {type(e).__name__}: {e}"]
    return reasons


@sglang_route(
    "sglang.srt.model_executor.model_runner.ModelRunner.load_model", versions=("0.5.23",), around=True
)
def _load_model(orig, self):
    """A scheduler loading its model looks the monokernel spec up (the loader's weight observer, then
    ``install_monokernel_forward``): AKLR's stand in first. Inert on a server without the flag."""
    stand_in()
    return orig(self)
