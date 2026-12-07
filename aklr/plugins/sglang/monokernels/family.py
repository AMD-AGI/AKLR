# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Specs of models that share an HF architecture. SGLang takes one spec an architecture
(``register``), so the models' specs, each named by its config's ``model_type``, stand behind one: SGLang
checks what every member states alike, and the family checks the rest for the model's own member, which
then checks, builds and runs it. The family's device limits (widths, TP sizes) are any member's until the
config check, and the model's member's from then on, when SGLang reads them to route steps.

``monokernels.SPECS`` lists such an architecture as ``{model_type: (path, releases)}``; ``register_specs``
registers ``family:<architecture>``, which composes the members tested on the installed release."""

from __future__ import annotations

import functools
import importlib
from collections.abc import Mapping
from typing import Any

__all__ = ["compose"]


def __getattr__(architecture: str):
    """``family:<architecture>``: the spec of its members tested on the installed release."""
    from aklr.plugins.sglang import monokernels

    members = monokernels.SPECS.get(architecture)
    if not isinstance(members, Mapping):
        raise AttributeError(architecture)
    return _family(architecture)


def _family(architecture: str):
    from aklr.plugins.sglang import hook, monokernels

    installed = hook.sglang_version()
    members = {}
    for model_type, (path, releases) in monokernels.SPECS[architecture].items():
        if hook.sglang_version_matches(installed, releases):
            module, _, attr = path.partition(":")
            members[model_type] = getattr(importlib.import_module(module), attr)
    return compose(architecture, members)


def _api():
    """SGLang's monokernel spec types."""
    try:
        return importlib.import_module("sglang.kernels.plugin_kernels.amd.spec")
    except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
        return importlib.import_module("sglang.srt.monokernels.spec")


def compose(name: str, members: Mapping[str, Any]):
    """One spec for ``members`` (``model_type`` -> its spec): what SGLang checks for any model is what any
    member accepts (widths and TP sizes, features, the requirements they share); the family's config check
    checks the model's own member's statement, narrows the device limits to that member's, and runs its config
    check; that member then checks, builds and runs the model."""
    api = _api()
    specs = list(members.values())
    if not specs:
        raise ValueError(f"{name}: a family needs a member")
    if len({s.api_version for s in specs}) > 1:
        raise ValueError(f"{name}: the members are written against different monokernel API versions")
    if len({s.requires.dtypes for s in specs}) > 1:
        raise ValueError(f"{name}: the members' dtypes differ, which no config check can tell apart")
    if len({s.tokens_per_request is None for s in specs}) > 1:
        raise ValueError(f"{name}: one member sets tokens_per_request and another leaves it to SGLang")
    if len({s.numerics.kind for s in specs}) > 1:
        raise ValueError(f"{name}: the members' numerics are of different kinds")
    isas = set(specs[0].devices)
    if any(set(s.devices) != isas for s in specs):
        raise ValueError(f"{name}: the members support different ISAs")
    devices = {}
    for isa in sorted(isas):
        limits = [s.devices[isa] for s in specs]
        devices[isa] = api.DeviceLimits(
            widths=tuple(sorted(set().union(*(lim.widths for lim in limits)))),
            tp_sizes=tuple(sorted(set().union(*(lim.tp_sizes for lim in limits)))),
            resident_blocks=max(lim.resident_blocks for lim in limits),
        )
    bounds = {}
    for s in specs:
        for key, value in s.numerics.bounds.items():
            bounds[key] = max(value, bounds.get(key, value))
    member_of = functools.partial(_member, name, members)
    return api.MonoSpec(
        name="|".join(s.name for s in specs),
        devices=devices,
        features=frozenset().union(*(s.features for s in specs)),
        requires=_shared_requirements(api, [s.requires for s in specs]),
        numerics=api.Numerics(specs[0].numerics.kind, bounds),
        model_disable_reasons=functools.partial(_model_disable_reasons, name, members, devices),
        build=lambda model, hf_config, context: member_of(hf_config.model_type).build(
            model, hf_config, context
        ),
        api_version=specs[0].api_version,
        # the spec holds this dict: the config and model checks narrow it to the model's member's limits
        config_disable_reasons=functools.partial(_config_disable_reasons, name, members, devices),
        load_tensor=(
            functools.partial(_load_tensor, members)
            if any(s.load_tensor is not None for s in specs)
            else None
        ),
        tokens_per_request=(
            None
            if specs[0].tokens_per_request is None
            else lambda model: member_of(model.config.model_type).tokens_per_request(model)
        ),
        unread_metadata=frozenset.intersection(*(frozenset(s.unread_metadata) for s in specs)),
    )


def _member(name: str, members: Mapping[str, Any], model_type: str):
    return members.get(model_type)


def _no_member(name: str, members: Mapping[str, Any], model_type: str) -> str:
    return f"no aklr monokernel spec for model_type {model_type!r} ({', '.join(members)} has one)"


def _model_disable_reasons(name: str, members: Mapping[str, Any], devices: dict, model, hf_config, copies):
    """The model's member's check; the family's device limits become the member's (each rank's process imports
    the spec anew, and SGLang reads the widths after this check)."""
    member = members.get(hf_config.model_type)
    if member is None:
        return [_no_member(name, members, hf_config.model_type)]
    devices.update(member.devices)
    return member.model_disable_reasons(model, hf_config, copies)


def _shared_requirements(api, requirements: list):
    """What every member requires alike: SGLang checks it for any model of the architecture."""
    first = requirements[0]
    server_args = {}
    for arg in set(first.server_args).intersection(*(r.server_args for r in requirements[1:])):
        allowed = [frozenset(r.server_args[arg]) for r in requirements]
        # an empty set accepts any value
        server_args[arg] = frozenset() if any(not a for a in allowed) else frozenset().union(*allowed)

    def alike(field: str) -> dict:
        maps = [getattr(r, field) for r in requirements]
        return {k: v for k, v in maps[0].items() if all(k in m and m[k] == v for m in maps[1:])}

    backends = [r.attention_backends for r in requirements]
    return api.Requirements(
        dtypes=first.dtypes,
        attention_backends=frozenset() if any(not b for b in backends) else frozenset().union(*backends),
        server_args=server_args,
        hf_config=alike("hf_config"),
        env=alike("env"),
    )


def _config_disable_reasons(
    name: str, members: Mapping[str, Any], devices: dict, cfg, hf_config
) -> list[str]:
    """The model's member's TP sizes, features and requirements, as SGLang checks a spec's, then its own check;
    the family's device limits become the member's (SGLang reads the widths after this check)."""
    member = members.get(hf_config.model_type)
    if member is None:
        return [_no_member(name, members, hf_config.model_type)]
    devices.update(member.devices)
    from sglang.srt.arg_groups.overrides import attention_backends_of
    from sglang.srt.environ import envs
    from sglang.srt.kernel_plugins.amd.binding import features_in_use

    reasons = [
        f"{member.name}: {f.value} is in use and the spec does not accept it"
        for f in sorted(features_in_use(cfg) - member.features, key=lambda f: f.name)
    ]
    req = member.requires
    tp_sizes = set().union(*(lim.tp_sizes for lim in member.devices.values()))
    _, decode_backend = attention_backends_of(cfg)
    one_of = [
        ("tp_size", cfg.tp_size, tp_sizes),
        ("decode attention backend", decode_backend, req.attention_backends),
    ] + [(arg, getattr(cfg, arg), allowed) for arg, allowed in req.server_args.items()]
    exactly = [
        (f"config.{key}", getattr(hf_config, key, None), want) for key, want in req.hf_config.items()
    ] + [(env, getattr(envs, env).get(), want) for env, want in req.env.items()]
    reasons += [
        f"{member.name}: {what} {value!r} is not one of {sorted(map(str, allowed))}"
        for what, value, allowed in one_of
        if allowed and value not in allowed
    ]
    reasons += [
        f"{member.name}: {what} {value!r} is not {want!r}" for what, value, want in exactly if value != want
    ]
    if member.config_disable_reasons is not None:
        reasons += member.config_disable_reasons(cfg, hf_config)
    return reasons


def _load_tensor(members: Mapping[str, Any], copies: dict, model, tensor_name: str, tensor) -> None:
    member = members.get(model.config.model_type)
    if member is not None and member.load_tensor is not None:
        member.load_tensor(copies, model, tensor_name, tensor)
