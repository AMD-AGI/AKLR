# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""family.compose(): models sharing an HF architecture behind the one spec SGLang takes, each model handed to
its own member by ``model_type``."""

import sys
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

from aklr.plugins.sglang.monokernels import family


@pytest.fixture(autouse=True)
def sglang(monkeypatch):
    """The parts of SGLang's monokernel API the family uses."""
    modules = {
        "sglang.kernels.plugin_kernels.amd.spec": dict(
            MonoSpec=NS,
            DeviceLimits=NS,
            Requirements=NS,
            Numerics=lambda kind, bounds: NS(kind=kind, bounds=bounds),
        ),
        "sglang.srt.kernel_plugins.amd.binding": dict(features_in_use=lambda cfg: set()),
        "sglang.srt.arg_groups.overrides": dict(attention_backends_of=lambda cfg: (None, "dsv4")),
        "sglang.srt.environ": dict(envs=NS(SGLANG_DSV4_UNIFIED_KV_FP8=NS(get=lambda: False))),
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)


def _member(name, widths, tp_sizes, env=None):
    return NS(
        name=name,
        devices={"gfx950": NS(widths=widths, tp_sizes=tp_sizes, resident_blocks=256)},
        features=frozenset(),
        requires=NS(
            dtypes=frozenset({"bfloat16"}),
            attention_backends=frozenset(),
            server_args={},
            hf_config={},
            env=env or {},
        ),
        numerics=NS(kind="tolerance", bounds={}),
        model_disable_reasons=lambda model, hf_config, copies: [f"{name} checked"],
        build=lambda model, hf_config, context: f"{name} built",
        config_disable_reasons=None,
        api_version=1,
        load_tensor=None,
        tokens_per_request=None,
        unread_metadata=frozenset(),
    )


def _family():
    return family.compose(
        "DeepseekV4ForCausalLM",
        {
            "deepseek_v41": _member("flash", tuple(range(1, 49)), (2, 4)),
            "deepseek_v4": _member(
                "pro", tuple(range(1, 85)), (8,), env={"SGLANG_DSV4_UNIFIED_KV_FP8": True}
            ),
        },
    )


@pytest.mark.parametrize(
    "model_type, member, widths, tp_sizes",
    [("deepseek_v4", "pro", range(1, 85), (8,)), ("deepseek_v41", "flash", range(1, 49), (2, 4))],
)
def test_each_model_is_checked_built_and_sized_by_its_own_member(model_type, member, widths, tp_sizes):
    spec = _family()
    # before the model is known, SGLang must accept what any member serves
    assert spec.devices["gfx950"].widths == tuple(range(1, 85)) and spec.devices["gfx950"].tp_sizes == (
        2,
        4,
        8,
    )
    hf_config = NS(model_type=model_type)
    model = NS(config=hf_config)
    assert spec.model_disable_reasons(model, hf_config, {}) == [f"{member} checked"]
    assert spec.build(model, hf_config, None) == f"{member} built"
    assert spec.devices["gfx950"].widths == tuple(widths) and spec.devices["gfx950"].tp_sizes == tp_sizes


def test_the_config_check_holds_a_model_to_its_member_s_requirements():
    spec = _family()
    cfg = NS(tp_size=8)
    pro = spec.config_disable_reasons(cfg, NS(model_type="deepseek_v4"))
    assert pro == ["pro: SGLANG_DSV4_UNIFIED_KV_FP8 False is not True"]
    assert any("tp_size 8" in r for r in spec.config_disable_reasons(cfg, NS(model_type="deepseek_v41")))
    other = spec.config_disable_reasons(cfg, NS(model_type="deepseek_v3"))
    assert other == [
        "no aklr monokernel spec for model_type 'deepseek_v3' (deepseek_v41, deepseek_v4 has one)"
    ]
