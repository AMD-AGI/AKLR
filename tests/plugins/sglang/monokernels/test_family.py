# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""family.compose(): models that share an HF architecture, each with its own spec, behind the one spec SGLang
takes an architecture, the member chosen by the model's ``model_type``."""

import enum
import sys
from collections.abc import Mapping
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Optional

import msgspec
import pytest

from aklr.plugins.sglang import hook, monokernels
from aklr.plugins.sglang.monokernels import family

_SPEC_MODULE = "sglang.kernels.plugin_kernels.amd.spec"
_BINDING_MODULE = "sglang.srt.kernel_plugins.amd.binding"
_ENVIRON_MODULE = "sglang.srt.environ"
_OVERRIDES_MODULE = "sglang.srt.arg_groups.overrides"


class Feature(enum.Enum):
    SPECULATIVE_DECODING = "speculative decoding"
    CONTEXT_PARALLEL = "context parallelism"
    PD_DISAGGREGATION = "PD disaggregation"


class StepMetadata(enum.Enum):
    LOW_RATIO_DECODE_SCHEDULE = "the aiter decode schedule of each low-ratio indexer"
    OTHER = "another schedule"


class NumericsKind(enum.Enum):
    BITWISE = "bitwise"
    TOLERANCE = "tolerance"


class DeviceLimits(msgspec.Struct, frozen=True):
    widths: tuple[int, ...]
    tp_sizes: tuple[int, ...]
    resident_blocks: int


class Requirements(msgspec.Struct, frozen=True):
    dtypes: frozenset[str] = frozenset()
    attention_backends: frozenset[str] = frozenset()
    server_args: Mapping[str, frozenset] = {}
    hf_config: Mapping[str, Any] = {}
    env: Mapping[str, Any] = {}


class Numerics(msgspec.Struct, frozen=True):
    kind: NumericsKind
    bounds: Mapping[str, float] = {}


class MonoSpec(msgspec.Struct, frozen=True):
    name: str
    devices: Mapping[str, DeviceLimits]
    features: frozenset
    requires: Requirements
    numerics: Numerics
    model_disable_reasons: Callable
    build: Callable
    api_version: int
    config_disable_reasons: Optional[Callable] = None
    load_tensor: Optional[Callable] = None
    tokens_per_request: Optional[Callable] = None
    unread_metadata: frozenset = frozenset()


class _Env:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


@pytest.fixture
def sglang(monkeypatch):
    """SGLang's monokernel API as the plugin imports it: the spec types, the features a server uses
    (``cfg.features``), its environment (``env`` here) and the decode attention backend
    (``cfg.decode_backend``)."""
    spec_module = ModuleType(_SPEC_MODULE)
    for kind in (Feature, StepMetadata, NumericsKind, DeviceLimits, Requirements, Numerics, MonoSpec):
        setattr(spec_module, kind.__name__, kind)
    binding = ModuleType(_BINDING_MODULE)
    binding.features_in_use = lambda cfg: set(cfg.features)
    environ = ModuleType(_ENVIRON_MODULE)
    env = {}
    environ.envs = SimpleNamespace()
    overrides = ModuleType(_OVERRIDES_MODULE)
    overrides.attention_backends_of = lambda cfg: ("prefill", cfg.decode_backend)
    for name, module in (
        (_SPEC_MODULE, spec_module),
        (_BINDING_MODULE, binding),
        (_ENVIRON_MODULE, environ),
        (_OVERRIDES_MODULE, overrides),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    def set_env(name, value):
        env[name] = value
        setattr(environ.envs, name, _Env(value))

    return SimpleNamespace(set_env=set_env)


def _spec(name, **kwargs):
    """A member spec: its build and model_disable_reasons say which member ran."""
    fields = dict(
        name=name,
        devices={"gfx950": DeviceLimits(widths=tuple(range(1, 49)), tp_sizes=(2, 4), resident_blocks=256)},
        features=frozenset({Feature.SPECULATIVE_DECODING}),
        requires=Requirements(
            dtypes=frozenset({"bfloat16"}),
            attention_backends=frozenset({"dsv4"}),
            server_args={"kv_cache_dtype": frozenset({"fp8_e4m3"})},
            hf_config={"hidden_size": 5120, "model_type": name},
        ),
        numerics=Numerics(NumericsKind.TOLERANCE, {"k2.out.rel": 0.1}),
        model_disable_reasons=lambda model, hf_config, copies: [f"{name} checked"],
        build=lambda model, hf_config, context: f"{name} built",
        api_version=1,
        unread_metadata=frozenset({StepMetadata.LOW_RATIO_DECODE_SCHEDULE}),
    )
    fields.update(kwargs)
    return MonoSpec(**fields)


def _flash():
    return _spec("deepseek_v41")


def _pro(**kwargs):
    fields = dict(
        devices={"gfx950": DeviceLimits(widths=tuple(range(1, 57)), tp_sizes=(8,), resident_blocks=256)},
        features=frozenset({Feature.SPECULATIVE_DECODING, Feature.CONTEXT_PARALLEL}),
        requires=Requirements(
            dtypes=frozenset({"bfloat16"}),
            attention_backends=frozenset({"dsv4"}),
            server_args={"kv_cache_dtype": frozenset({"fp8_e4m3"}), "page_size": frozenset({256})},
            hf_config={"hidden_size": 7168, "model_type": "deepseek_v4"},
        ),
    )
    fields.update(kwargs)
    return _spec("deepseek_v4", **fields)


def _cfg(**kwargs):
    fields = dict(tp_size=8, features=(), kv_cache_dtype="fp8_e4m3", page_size=256, decode_backend="dsv4")
    fields.update(kwargs)
    return SimpleNamespace(**fields)


def _model(model_type):
    return SimpleNamespace(config=SimpleNamespace(model_type=model_type))


def test_states_the_widths_any_member_serves(sglang):
    """Before the config is known, the family serves what any member does."""
    spec = family.compose("deepseek_v4", {"deepseek_v41": _flash(), "deepseek_v4": _pro()})
    assert spec.devices["gfx950"].widths == tuple(range(1, 57))


@pytest.mark.parametrize(
    "model_type, cfg, widths, tp_sizes",
    [
        ("deepseek_v4", _cfg(), range(1, 57), (8,)),
        ("deepseek_v41", _cfg(tp_size=4, page_size=64), range(1, 49), (2, 4)),
    ],
    ids=["pro", "flash"],
)
@pytest.mark.parametrize("check", ["config", "model"])
def test_routes_the_widths_of_the_model_s_member(sglang, model_type, cfg, widths, tp_sizes, check):
    """SGLang reads the widths after the config check (the launcher) and after the model check (each rank's
    process, which imports the spec anew): from then on they are the model's member's, so a step only another
    member serves runs SGLang's forward."""
    spec = family.compose("deepseek_v4", {"deepseek_v41": _flash(), "deepseek_v4": _pro()})
    hf_config = SimpleNamespace(model_type=model_type, hidden_size=0)
    if check == "config":
        spec.config_disable_reasons(cfg, hf_config)
    else:
        spec.model_disable_reasons(_model(model_type), hf_config, {})
    assert spec.devices["gfx950"].widths == tuple(widths)
    assert spec.devices["gfx950"].tp_sizes == tp_sizes


def test_accepts_the_tp_sizes_and_features_of_any_member(sglang):
    """SGLang's own check takes the union; the chosen member's are checked against the model."""
    spec = family.compose("deepseek_v4", {"deepseek_v41": _flash(), "deepseek_v4": _pro()})
    assert spec.devices["gfx950"].tp_sizes == (2, 4, 8)
    assert spec.features == {Feature.SPECULATIVE_DECODING, Feature.CONTEXT_PARALLEL}


def test_skips_only_metadata_no_member_reads(sglang):
    pro = _pro(unread_metadata=frozenset({StepMetadata.LOW_RATIO_DECODE_SCHEDULE, StepMetadata.OTHER}))
    spec = family.compose("deepseek_v4", {"deepseek_v41": _flash(), "deepseek_v4": pro})
    assert spec.unread_metadata == {StepMetadata.LOW_RATIO_DECODE_SCHEDULE}


def test_states_only_what_every_member_requires(sglang):
    """SGLang checks the stated requirements for any model: a requirement of one member alone is the
    family's config check, for that member's model."""
    spec = family.compose("deepseek_v4", {"deepseek_v41": _flash(), "deepseek_v4": _pro()})
    assert spec.requires.dtypes == {"bfloat16"}
    assert spec.requires.attention_backends == {"dsv4"}
    assert spec.requires.server_args == {"kv_cache_dtype": {"fp8_e4m3"}}
    assert spec.requires.hf_config == {}


@pytest.mark.parametrize(
    "model_type, cfg, hf_config, reason",
    [
        ("deepseek_v4", _cfg(), {"hidden_size": 7168}, None),
        ("deepseek_v41", _cfg(tp_size=4, page_size=64), {"hidden_size": 5120}, None),
        ("deepseek_v41", _cfg(tp_size=8), {"hidden_size": 5120}, "tp_size 8"),
        ("deepseek_v4", _cfg(page_size=64), {"hidden_size": 7168}, "page_size 64"),
        ("deepseek_v4", _cfg(), {"hidden_size": 5120}, "config.hidden_size 5120"),
        (
            "deepseek_v41",
            _cfg(tp_size=4, features=(Feature.CONTEXT_PARALLEL,)),
            {"hidden_size": 5120},
            "context parallelism",
        ),
        (
            "deepseek_v3",
            _cfg(),
            {"hidden_size": 7168},
            "no aklr monokernel spec for model_type 'deepseek_v3'",
        ),
    ],
    ids=[
        "pro",
        "flash",
        "flash at tp8",
        "pro's server argument",
        "pro's config",
        "flash with cp",
        "other model",
    ],
)
def test_checks_the_chosen_member_s_requirements(sglang, model_type, cfg, hf_config, reason):
    spec = family.compose("deepseek_v4", {"deepseek_v41": _flash(), "deepseek_v4": _pro()})
    reasons = spec.config_disable_reasons(cfg, SimpleNamespace(model_type=model_type, **hf_config))
    if reason is None:
        assert reasons == []
    else:
        assert any(reason in r for r in reasons), reasons


def test_checks_the_chosen_member_s_environment(sglang):
    pro = _pro(
        requires=Requirements(dtypes=frozenset({"bfloat16"}), env={"SGLANG_DSV4_UNIFIED_KV_FP8": True})
    )
    spec = family.compose("deepseek_v4", {"deepseek_v41": _flash(), "deepseek_v4": pro})
    sglang.set_env("SGLANG_DSV4_UNIFIED_KV_FP8", False)
    reasons = spec.config_disable_reasons(_cfg(), SimpleNamespace(model_type="deepseek_v4"))
    assert any("SGLANG_DSV4_UNIFIED_KV_FP8 False is not True" in r for r in reasons), reasons


def test_adds_the_chosen_member_s_own_config_check(sglang):
    pro = _pro(config_disable_reasons=lambda cfg, hf_config: ["pro's own check"])
    spec = family.compose("deepseek_v4", {"deepseek_v41": _flash(), "deepseek_v4": pro})
    hf_config = SimpleNamespace(model_type="deepseek_v4", hidden_size=7168)
    assert spec.config_disable_reasons(_cfg(), hf_config) == ["pro's own check"]


@pytest.mark.parametrize("model_type", ["deepseek_v41", "deepseek_v4"])
def test_the_model_s_member_checks_and_builds_it(sglang, model_type):
    spec = family.compose("deepseek_v4", {"deepseek_v41": _flash(), "deepseek_v4": _pro()})
    hf_config = SimpleNamespace(model_type=model_type)
    assert spec.model_disable_reasons(_model(model_type), hf_config, {}) == [f"{model_type} checked"]
    assert spec.build(_model(model_type), hf_config, None) == f"{model_type} built"


def test_a_model_without_a_member_is_refused_after_load_too(sglang):
    spec = family.compose("deepseek_v4", {"deepseek_v41": _flash()})
    reasons = spec.model_disable_reasons(_model("deepseek_v4"), SimpleNamespace(model_type="deepseek_v4"), {})
    assert reasons == ["no aklr monokernel spec for model_type 'deepseek_v4' (deepseek_v41 has one)"]


def test_the_model_s_member_sees_the_checkpoint_tensors(sglang):
    seen = []
    pro = _pro(load_tensor=lambda copies, model, name, tensor: seen.append(name))
    spec = family.compose("deepseek_v4", {"deepseek_v41": _flash(), "deepseek_v4": pro})
    spec.load_tensor({}, _model("deepseek_v41"), "flash.weight", None)
    spec.load_tensor({}, _model("deepseek_v4"), "pro.weight", None)
    assert seen == ["pro.weight"]


def test_tokens_per_request_comes_from_the_model_s_member(sglang):
    flash = _flash().__class__(**{**msgspec.structs.asdict(_flash()), "tokens_per_request": lambda model: 6})
    pro = _pro(tokens_per_request=lambda model: 7)
    spec = family.compose("deepseek_v4", {"deepseek_v41": flash, "deepseek_v4": pro})
    assert spec.tokens_per_request(_model("deepseek_v41")) == 6
    assert spec.tokens_per_request(_model("deepseek_v4")) == 7


@pytest.mark.parametrize(
    "pro, match",
    [
        (_pro(api_version=2), "API version"),
        (_pro(requires=Requirements(dtypes=frozenset({"float16"}))), "dtypes"),
        (_pro(tokens_per_request=lambda model: 7), "tokens_per_request"),
        (_pro(devices={"gfx942": DeviceLimits(widths=(64,), tp_sizes=(8,), resident_blocks=256)}), "ISA"),
    ],
    ids=["api versions differ", "dtypes differ", "one member counts tokens", "other ISAs"],
)
def test_members_that_cannot_share_a_spec_are_refused(sglang, pro, match):
    with pytest.raises(ValueError, match=match):
        family.compose("deepseek_v4", {"deepseek_v41": _flash(), "deepseek_v4": pro})


def test_the_family_module_composes_the_members_tested_on_the_installed_release(sglang, monkeypatch):
    """``register_specs`` gives SGLang ``family:<architecture>``; SGLang imports it at start-up."""
    for name, spec in (("flash", _flash()), ("pro", _pro())):
        module = ModuleType(f"package.{name}")
        module.SPEC = spec
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        monokernels,
        "SPECS",
        {
            "DeepseekV4ForCausalLM": {
                "deepseek_v41": ("package.flash:SPEC", ("0.5.23",)),
                "deepseek_v4": ("package.pro:SPEC", ("0.5.24",)),
            }
        },
    )
    monkeypatch.setattr(hook, "sglang_version", lambda: "0.5.23")
    spec = family.DeepseekV4ForCausalLM
    assert spec.name == "deepseek_v41"
    assert not hasattr(family, "GlmMoeDsaForCausalLM")
