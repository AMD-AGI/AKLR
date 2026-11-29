# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""register(): which servers AKLR turns SGLang's AMD monokernel on for, with its own specs standing in for
sgl-amd-mono's, and what it leaves alone."""

import importlib.metadata
import sys
from types import ModuleType, SimpleNamespace

import pytest

from aklr.plugins.sglang import hook, monokernels

_RESOLUTION_HOOKS = "sglang.srt.arg_groups.resolution_hooks"
_OVERRIDES = "sglang.srt.arg_groups.overrides"
_BINDING = "sglang.srt.kernel_plugins.amd.binding"
_SPEC = "sglang.kernels.plugin_kernels.amd.spec"
_HOOK_REGISTRY = "sglang.srt.plugins.hook_registry"
LOAD_MODEL = "sglang.srt.model_executor.model_runner.ModelRunner.load_model"
AKLRS = {
    "DeepseekV4ForCausalLM": "aklr.plugins.sglang.monokernels.deepseek_v41.spec:SPEC",
    "DeepseekV4ForCausalLMDSpark": "aklr.plugins.sglang.monokernels.deepseek_v41.draft:SPEC",
}


def server(*, architectures=("DeepseekV4ForCausalLM",), model_type="deepseek_v41", flag=False):
    """Server arguments as SGLang's resolution reads them, and the decisions declared on them."""
    return SimpleNamespace(
        enable_amd_monokernel=flag,
        hf_config=SimpleNamespace(architectures=list(architectures), model_type=model_type),
        declared=[],
        ran=[],
    )


@pytest.fixture
def sglang(monkeypatch):
    """SGLang 0.5.23 with sgl-amd-mono loaded: the resolution steps plugins wrap, the decisions they declare,
    the monokernel specs registered, and the start-up checks of the spec registered for the server's
    architecture, which refuse a setup with ``refusals``."""
    sgl_amd_monos = {
        "DeepseekV4ForCausalLM": "sgl_amd_mono.deepseek_v41.spec:SPEC",
        "DeepseekV4ForCausalLMDSpark": "sgl_amd_mono.deepseek_v41.draft:SPEC",
        "GlmMoeDsaForCausalLM": "sgl_amd_mono.glm53.spec:SPEC",
    }
    state = SimpleNamespace(steps={}, refusals=[], checked=[], registry={"amd": sgl_amd_monos})
    hooks = ModuleType(_RESOLUTION_HOOKS)
    hooks.register_resolution_hook = lambda name: lambda step: state.steps.setdefault(name, step)
    overrides = ModuleType(_OVERRIDES)
    overrides.resolving_view = lambda server_args: server_args
    overrides.model_config_of = lambda server_args: SimpleNamespace(hf_config=server_args.hf_config)
    overrides.declare_resolution = lambda server_args, source, **fields: server_args.declared.append(fields)
    spec = ModuleType(_SPEC)
    spec._REGISTRY = state.registry
    binding = ModuleType(_BINDING)
    binding.device_isa = lambda: "gfx950"

    def monokernel_disable_reasons(*, cfg, model_config, isa):
        # the spec SGLang would look up for the server
        state.checked.append(state.registry["amd"][model_config.hf_config.architectures[0]])
        return object(), list(state.refusals)

    binding.monokernel_disable_reasons = monokernel_disable_reasons
    for module in (hooks, overrides, spec, binding):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(hook, "sglang_version", lambda: "0.5.23")
    monkeypatch.delenv(monokernels.ENV_MONOKERNEL, raising=False)
    return state


def resolve(sglang, server_args):
    """SGLang running its handle_amd_monokernel step on ``server_args``, as plugins wrapped it."""
    step = sglang.steps.get("handle_amd_monokernel")
    builtin = lambda args: args.ran.append("sglang's own step")  # noqa: E731
    if step is None:
        builtin(server_args)
    else:
        step(server_args, builtin)
    return server_args


def test_a_setup_aklrs_spec_accepts_gets_the_monokernel_on_aklrs_specs(sglang):
    monokernels.register()
    args = resolve(sglang, server())
    assert args.declared == [{"enable_amd_monokernel": True}]
    assert args.ran == ["sglang's own step"]
    # checked against AKLR's spec, which stands in for sgl-amd-mono's of the target and of its draft;
    # another model's spec is sgl-amd-mono's still
    assert sglang.checked == [AKLRS["DeepseekV4ForCausalLM"]]
    assert sglang.registry["amd"] == {**AKLRS, "GlmMoeDsaForCausalLM": "sgl_amd_mono.glm53.spec:SPEC"}


def test_a_setup_the_spec_refuses_keeps_sglangs_forward(sglang, caplog):
    sglang.refusals = ["tp_size 8 is not one of ['2', '4']"]
    monokernels.register()
    args = resolve(sglang, server())
    assert args.declared == []
    assert args.ran == ["sglang's own step"]
    assert "tp_size 8 is not one of" in caplog.text


def test_a_server_passing_the_flag_runs_aklrs_specs_without_a_decision_of_aklrs(sglang):
    monokernels.register()
    args = resolve(sglang, server(flag=True))
    assert args.declared == [] and args.ran == ["sglang's own step"]
    assert sglang.checked == []
    assert sglang.registry["amd"]["DeepseekV4ForCausalLM"] == AKLRS["DeepseekV4ForCausalLM"]


@pytest.mark.parametrize(
    "args",
    [
        server(architectures=("GlmMoeDsaForCausalLM",), model_type="glm_moe_dsa"),
        server(model_type="deepseek_v4"),
    ],
    ids=["another architecture", "DeepSeek-V4 on the same class"],
)
def test_a_model_it_does_not_select_is_left_without_the_flag(sglang, args):
    monokernels.register()
    resolve(sglang, args)
    assert args.declared == []
    assert args.ran == ["sglang's own step"]
    assert sglang.checked == []


def test_the_switch_at_0_leaves_the_monokernel_to_the_server_and_sgl_amd_mono(sglang, monkeypatch):
    monkeypatch.setenv(monokernels.ENV_MONOKERNEL, "0")
    monokernels.register()
    assert resolve(sglang, server()).declared == []
    assert sglang.steps == {}
    assert sglang.registry["amd"]["DeepseekV4ForCausalLM"] == "sgl_amd_mono.deepseek_v41.spec:SPEC"


def test_any_other_switch_value_raises(sglang, monkeypatch):
    monkeypatch.setenv(monokernels.ENV_MONOKERNEL, "yes")
    with pytest.raises(ValueError, match="AKLR_SGLANG_MONOKERNEL='yes'"):
        monokernels.register()


def test_a_release_no_spec_was_tested_on_wraps_nothing_and_needs_no_resolution_module(sglang, monkeypatch):
    """A release before the resolution hooks has no such module: the plugin starts on it all the same."""
    monkeypatch.setattr(hook, "sglang_version", lambda: "0.5.22")
    # importing it raises
    monkeypatch.setitem(sys.modules, _RESOLUTION_HOOKS, None)
    monokernels.register()
    assert sglang.steps == {}


def test_a_check_that_cannot_run_is_a_refusal_not_a_failed_start(sglang, monkeypatch, caplog):
    def broken(**kwargs):
        raise RuntimeError("no GPU driver")

    monkeypatch.setattr(sys.modules[_BINDING], "monokernel_disable_reasons", broken)
    monokernels.register()
    args = resolve(sglang, server())
    assert args.declared == [] and args.ran == ["sglang's own step"]
    assert "RuntimeError: no GPU driver" in caplog.text


@pytest.fixture
def load_model(sglang, monkeypatch):
    """A scheduler process loading its model, as AKLR hooked it on SGLang 0.5.23: sgl-amd-mono registered
    its specs there too, after or before AKLR's plugin ran."""
    registered = []
    registry = ModuleType(_HOOK_REGISTRY)
    registry.HookType = SimpleNamespace(AROUND="around")
    registry.HookRegistry = SimpleNamespace(register=lambda *args: registered.append(args))
    monkeypatch.setitem(sys.modules, _HOOK_REGISTRY, registry)
    runner = ModuleType("sglang.srt.model_executor.model_runner")
    runner.ModelRunner = type("ModelRunner", (), {"load_model": lambda self: "loaded"})
    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    monkeypatch.setattr(hook, "_ROUTES", [r for r in hook._ROUTES if r[0] == LOAD_MODEL])
    hook.install()
    (step,) = [wrapper for target, wrapper, _ in registered if target == LOAD_MODEL]
    return lambda: step(runner.ModelRunner.load_model, runner.ModelRunner())


def test_a_scheduler_loads_its_model_with_aklrs_specs_standing_in(sglang, load_model):
    assert load_model() == "loaded"
    assert sglang.registry["amd"] == {**AKLRS, "GlmMoeDsaForCausalLM": "sgl_amd_mono.glm53.spec:SPEC"}


def test_a_scheduler_with_the_switch_at_0_loads_its_model_on_sgl_amd_monos_specs(
    sglang, load_model, monkeypatch
):
    monkeypatch.setenv(monokernels.ENV_MONOKERNEL, "0")
    assert load_model() == "loaded"
    assert sglang.registry["amd"]["DeepseekV4ForCausalLM"] == "sgl_amd_mono.deepseek_v41.spec:SPEC"


@pytest.mark.gfx950
def test_on_the_installed_sglang_the_stand_in_is_what_sglang_looks_up(monkeypatch):
    """The registry AKLR stands in is SGLang's own: checked where SGLang is installed, on the spec's GPU (its
    modules build their kernels for the GPU they import on)."""
    try:
        installed = hook.sglang_version()
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("sglang is not installed")
    if not any(
        hook.sglang_version_matches(installed, versions) for _, versions in monokernels.SPECS.values()
    ):
        pytest.skip("no spec was tested on the installed sglang")
    from sglang.kernels.plugin_kernels.amd import spec

    monkeypatch.setattr(
        spec, "_REGISTRY", {"amd": {"DeepseekV4ForCausalLM": "sgl_amd_mono.deepseek_v41.spec:SPEC"}}
    )
    monkeypatch.delenv(monokernels.ENV_MONOKERNEL, raising=False)
    monokernels.stand_in()
    found, why = spec.find_spec(backend="amd", architectures=["DeepseekV4ForCausalLM"], isa="gfx950")
    assert found is not None, why
    assert found.name == "aklr_deepseek_v41_hip"
