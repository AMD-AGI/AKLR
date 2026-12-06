# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SGLang's --enable-amd-monokernel as AKLR's specs meet it: how they are registered with SGLang, and when a
server started without the flag gets a monokernel all the same.

The flag is the operator's, and a spec stays behind it unless its package says otherwise. A package declares its
spec on without the flag in its ``__init__`` (which imports nothing, so reading it runs no spec's code):

    ON_WITHOUT_FLAG = {
        # config.model_type: what SGLang keys the spec by beside another plugin's spec of the architecture
        "model_type": "<model type>",
        # "module:function", called with (cfg, hf_config) as a spec's config_disable_reasons is: why this server
        # could not run the monokernel, for every reason the spec or its build would only give later
        "reasons": "<module>:<function>",
    }

A server of a declared spec that is started without the flag has it resolved on in SGLang's argument resolution,
before SGLang's own step for the flag runs (``_resolve_flag``): that step, and whatever reads the flag
afterwards, see it as passed. With the flag passed a refusal stops start-up, before the load or after it. A
server that starts without the monokernel must still start, so the flag is resolved on only where nothing would
refuse the server later (``_why_off``): SGLang's start-up check of the spec has no reason, what SGLang checks
after the load holds as far as it can be told before (``_after_load``), and the spec's own ``reasons`` gives
none. Otherwise the flag stays off, the server runs as it was started, and one line says why.

Beside sgl-amd-mono SGLang takes one spec an architecture: AKLR registers none there, and the flag passed on a
model it has a spec for asks for one plugin. A declared spec is registered beside it where SGLang's registry can
hold both (``_register_beside``).

No variable switches this alone. A declared spec is off where AKLR's sglang plugin is (``AKLR_SGLANG_PLUGIN``
unset or 0, ``AKLR_DISABLE=1``: nothing here runs), and where its ``reasons`` says so: for a spec built on AKLR's
ops ``AKLR_DISABLE=<the op's contract id>`` is such a reason, the dispatcher's own, and the routes stay on. A
vendored spec has no contract: a server with AKLR's routes on and its monokernel off cannot be started."""

from __future__ import annotations

import importlib
import inspect
import logging

from aklr.plugins.sglang import hook

__all__ = ["BACKEND", "DECLARATION", "FLAG", "FLAG_STEPS", "register"]

_LOGGER = logging.getLogger(__name__)

# the backend SGLang's --enable-amd-monokernel looks specs up under
BACKEND = "amd"
FLAG = "--enable-amd-monokernel"
# SGLang's resolution step that reads the flag: its name from 0.5.24, and in 0.5.23
FLAG_STEPS = ("handle_monokernel", "handle_amd_monokernel")
# the name a spec's package declares itself on without the flag by
DECLARATION = "ON_WITHOUT_FLAG"


def register(tested: dict, is_beside: bool) -> None:
    """Register the specs of ``tested`` (architecture: spec path) with SGLang; ``is_beside`` where SGLang loads
    sgl-amd-mono too, which registers the same backend: then only the declared ones, as ``_register_beside``
    has it. SGLang's step for the flag is wrapped where AKLR decides something before it."""
    declared = _declared(tested)
    if (is_beside or declared) and not _wrap_flag_step(tested, declared, is_beside):
        if is_beside:  # the flag could not ask for one plugin
            raise ValueError(f"sglang {hook.sglang_version()} has no {FLAG} step among {FLAG_STEPS}")
        _LOGGER.warning(
            "aklr: sglang %s has no %s step among %s: %s stays behind the flag",
            hook.sglang_version(),
            FLAG,
            FLAG_STEPS,
            ", ".join(declared),
        )
    if is_beside and not declared:
        return
    from sglang.kernels.plugin_kernels.amd.spec import register as sglang_register

    for architecture, path in tested.items():
        if not is_beside:
            sglang_register(backend=BACKEND, architecture=architecture, path=path)
        elif architecture in declared:
            _register_beside(sglang_register, architecture, path, declared[architecture])


def _declared(tested: dict) -> dict:
    """The declaration of each ``tested`` architecture whose spec's package has one. A package that does not
    import declares nothing; its spec then fails where it did."""
    found = {}
    for architecture, path in tested.items():
        package = path.partition(":")[0].rpartition(".")[0]
        try:
            declaration = getattr(importlib.import_module(package), DECLARATION, None)
        except Exception:  # noqa: BLE001 -- the plugin starts as it did without a declaration
            declaration = None
        if declaration is not None:
            found[architecture] = declaration
    return found


def _register_beside(sglang_register, architecture: str, path: str, declaration: dict) -> None:
    """Beside sgl-amd-mono, a declared spec is registered where SGLang can hold it and sgl-amd-mono's own:

    - a registry that keys specs by model type too (from 0.5.24) takes it under the declared model type. SGLang
      looks a model type's spec up before the architecture's, which is how sgl-amd-mono registers its own: both
      stay registered in either load order, and a server of that model type takes aklr's;
    - a registry by architecture alone (0.5.23) takes one spec an architecture, and a second one raises: the
      spec is registered only where sgl-amd-mono's own table has no spec for the architecture, as sgl-amd-mono
      may load after aklr and must find its architectures free.

    Where it is not registered nothing is raised: the flag's step then finds another spec for the model, or
    none, and leaves the flag off (``_why_off``)."""
    try:
        if "model_type" in inspect.signature(sglang_register).parameters:
            sglang_register(
                backend=BACKEND, architecture=architecture, path=path, model_type=declaration["model_type"]
            )
        elif not _sgl_amd_mono_has(architecture):
            sglang_register(backend=BACKEND, architecture=architecture, path=path)
    except (KeyError, TypeError, ValueError):  # no model type declared; SGLang already has a spec there
        return


def _sgl_amd_mono_has(architecture: str) -> bool:
    """Whether sgl-amd-mono registers a spec for ``architecture``, by its own table (``SPECS``, keyed by the
    architecture or by an (architecture, model type) pair); True where the table cannot be read."""
    try:
        table = importlib.import_module("sgl_amd_mono").SPECS
        return any((key if isinstance(key, str) else key[0]) == architecture for key in table)
    except Exception:  # noqa: BLE001 -- unknown counts as taken
        return True


def _wrap_flag_step(tested: dict, declared: dict, is_beside: bool) -> bool:
    """Wrap SGLang's resolution step that reads the flag, for the two things aklr decides before it runs; False
    where the release has no step by a name of ``FLAG_STEPS``:

    - beside sgl-amd-mono, the flag passed on a model aklr has a spec for stops start-up and asks for one plugin
      (``_ask_for_one_plugin``): the operator asked for a monokernel and named neither;
    - a server of a ``declared`` architecture started without the flag has it resolved on, or left off
      (``_resolve_flag``)."""
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook

    def flag_step(server_args, previous):
        # as SGLang's own step reads them
        from sglang.srt.arg_groups.overrides import model_config_of, resolving_view

        cfg = resolving_view(server_args)
        if cfg.enable_amd_monokernel:
            if is_beside:
                architectures = model_config_of(server_args).hf_config.architectures or ()
                _ask_for_one_plugin([arch for arch in architectures if arch in tested], declared)
        elif declared:
            architectures = model_config_of(server_args).hf_config.architectures or ()
            if architecture := next((arch for arch in architectures if arch in declared), None):
                _resolve_flag(server_args, cfg, architecture, tested[architecture], declared[architecture])
        previous(server_args)

    for name in FLAG_STEPS:
        try:
            wrap = register_resolution_hook(name)
        except ValueError:  # this release names the step the other way
            continue
        wrap(flag_step)
        return True
    return False


def _ask_for_one_plugin(served: list, declared: dict) -> None:
    """Beside sgl-amd-mono, the flag passed on a model of the ``served`` architectures, which aklr has a spec
    for: start-up stops and asks for one plugin."""
    if not served:
        return
    own = [arch for arch in served if arch in declared]
    raise ValueError(
        f"{FLAG}: aklr (AKLR_SGLANG_PLUGIN=1, a spec for {', '.join(served)}) and "
        "sgl_amd_mono are both loaded, and SGLang takes one. Choose with SGLANG_PLUGINS=aklr or "
        "SGLANG_PLUGINS=sgl_amd_mono (or AKLR_SGLANG_PLUGIN=0)"
        + (f"; without the flag aklr turns its own on for {', '.join(own)}" if own else "")
    )


def _resolve_flag(server_args, cfg, architecture: str, path: str, declaration: dict) -> None:
    """A server of ``architecture`` started without the flag: declared on through SGLang's own resolution where
    nothing would refuse it, so that SGLang's step, which runs next, and whatever reads the flag after it see it
    as passed; else left as it is. One line either way, a warning (it shows at any SGLang log level);
    resolution runs once, in the process that launches the server."""
    why_off = _why_off(server_args, cfg, path, declaration)
    if why_off is None:
        try:
            from sglang.srt.arg_groups.overrides import declare_resolution

            name = _at(path).name
            declare_resolution(server_args, __name__, enable_amd_monokernel=True)
        except Exception as error:  # noqa: BLE001 -- as in _why_off: the server starts as it was started
            why_off = f"declaring it raised {type(error).__name__}: {error}"
    if why_off is not None:
        _LOGGER.warning("aklr: %s stays off for %s: %s", FLAG, architecture, why_off)
        return
    _LOGGER.warning(
        "aklr: %s is on for %s though it was not passed: aklr's spec %s takes this server",
        FLAG,
        architecture,
        name,
    )


def _why_off(server_args, cfg, path: str, declaration: dict) -> str | None:
    """Why a server started without the flag keeps it off, or None where aklr's spec at ``path`` takes it and
    nothing would refuse the server later. With the flag passed each of these stops start-up; here each, and
    anything raised while finding out, leaves the server as it was started."""
    if getattr(cfg, "enable_nvidia_megakernel", False):
        return "--enable-nvidia-megakernel is passed"
    try:
        from sglang.srt.arg_groups.overrides import model_config_of
        from sglang.srt.kernel_plugins.amd.binding import device_isa, monokernel_disable_reasons

        model_config, isa = model_config_of(server_args), device_isa()
        check = {"cfg": cfg, "model_config": model_config, "isa": isa}
        if "backend" in inspect.signature(monokernel_disable_reasons).parameters:  # from 0.5.24
            check["backend"] = BACKEND
        spec, reasons = monokernel_disable_reasons(**check)
        if spec is None:
            return f"SGLang finds no spec for it ({'; '.join(reasons)})"
        if spec is not _at(path):
            return f"SGLang looks up another spec for it ({spec.name})"
        if reasons:
            return f"aklr's spec {spec.name} does not take this server: {'; '.join(reasons)}"
        later = _after_load(cfg, spec, isa) + list(_at(declaration["reasons"])(cfg, model_config.hf_config))
        if later:
            return f"aklr's spec {spec.name} would refuse this server after the load: {'; '.join(later)}"
    except Exception as error:  # noqa: BLE001 -- a server that starts without this must start with it
        return f"the check of the spec raised {type(error).__name__}: {error}"
    return None


def _after_load(cfg, spec, isa: str) -> list[str]:
    """What SGLang's install of a spec refuses after the load, as far as the launching process can tell it: a
    width that is whole requests of the server's tokens a request, and a GPU's compute units against the
    launch grid (a partitioned GPU)."""
    import torch

    reasons = []
    tokens = int(cfg.speculative_num_draft_tokens or 1) if cfg.speculative_algorithm else 1
    widths = spec.widths(isa)
    if spec.tokens_per_request is None and not any(width % tokens == 0 for width in widths):
        reasons.append(f"no width of {list(widths)} is whole requests of {tokens} tokens")
    blocks = spec.devices[isa].resident_blocks
    units = [
        torch.cuda.get_device_properties(device).multi_processor_count
        for device in range(torch.cuda.device_count())
    ]
    if units and min(units) < blocks:
        reasons.append(f"a GPU has {min(units)} compute units, the launch grid needs {blocks}")
    return reasons


def _at(path: str):
    """What a ``module:attribute`` path names, as SGLang's registry imports a spec."""
    module, _, attribute = path.partition(":")
    return getattr(importlib.import_module(module), attribute)
