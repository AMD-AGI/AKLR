# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""register_specs(): the specs tested on the installed SGLang, unless SGLang loads sgl-amd-mono, which
registers the same backend; and the flag AKLR passes for the models of ``FLAGGED``."""

import importlib
import importlib.metadata
import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest

from aklr.plugins.sglang import hook, monokernels

_SPEC_MODULE = "sglang.kernels.plugin_kernels.amd.spec"
_RESOLUTION_HOOKS_MODULE = "sglang.srt.arg_groups.resolution_hooks"
_OVERRIDES_MODULE = "sglang.srt.arg_groups.overrides"
_BINDING_MODULE = "sglang.srt.kernel_plugins.amd.binding"


@pytest.fixture
def installed(monkeypatch):
    """Sets the installed sglang.srt.plugins entry points by name."""

    def install(*names):
        eps = [SimpleNamespace(name=n) for n in names]
        monkeypatch.setattr(monokernels, "entry_points", lambda group: eps)

    return install


@pytest.fixture
def registered(monkeypatch):
    """SGLang's register(), recording its calls."""
    calls = []
    module = ModuleType(_SPEC_MODULE)
    module.register = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, _SPEC_MODULE, module)
    return calls


@pytest.mark.parametrize(
    "names, allowed, registers",
    [
        ((), "", True),
        (("sgl_amd_mono",), "", False),
        (("sgl_amd_mono",), "aklr,sgl_amd_mono", False),
        (("sgl_amd_mono",), "aklr", True),
    ],
    ids=["not installed", "installed", "installed and listed", "installed but not listed"],
)
def test_registers_the_specs_unless_sglang_loads_sgl_amd_mono_too(
    monkeypatch, installed, registered, specs, resolution_steps, names, allowed, registers
):
    """SGLang loads sgl-amd-mono where it is installed and SGLANG_PLUGINS, if set, lists it."""
    installed("aklr", *names)
    monkeypatch.setenv("SGLANG_PLUGINS", allowed)
    specs("0.5.23")
    monokernels.register_specs()
    assert bool(registered) is registers


@pytest.fixture
def specs(monkeypatch):
    """Two specs declared, one tested on 0.5.23 and 0.5.24 and one on 0.5.22; sets the installed release."""
    declared = {
        "Newer": ("package.newer:SPEC", ("0.5.23", "0.5.24")),
        "Older": ("package.older:SPEC", ("0.5.22",)),
    }
    monkeypatch.setattr(monokernels, "SPECS", declared)
    monkeypatch.setattr(monokernels, "FLAGGED", {})
    return lambda release: monkeypatch.setattr(hook, "sglang_version", lambda: release)


def test_a_release_no_spec_was_tested_on_registers_none_and_needs_no_spec_module(
    monkeypatch, installed, specs
):
    """A release before the monokernel interface has no spec module: the plugin starts on it all the same."""
    installed("aklr")
    specs("0.5.21")
    # importing it raises
    monkeypatch.setitem(sys.modules, _SPEC_MODULE, None)
    monokernels.register_specs()


def test_registers_the_specs_tested_on_the_installed_release_and_logs_the_others(
    installed, registered, specs, caplog
):
    installed("aklr")
    specs("0.5.23")
    monokernels.register_specs()
    assert registered == [{"backend": "amd", "architecture": "Newer", "path": "package.newer:SPEC"}]
    assert "Older" in caplog.text and "Newer" not in caplog.text and "0.5.23" in caplog.text


@pytest.fixture
def resolution_steps(monkeypatch):
    """SGLang's server-argument resolution: the steps plugins wrap, by name, on server arguments that name
    the model's architectures."""
    steps = {}
    hooks = ModuleType(_RESOLUTION_HOOKS_MODULE)
    hooks.register_resolution_hook = lambda name: lambda step: steps.setdefault(name, step)
    overrides = ModuleType(_OVERRIDES_MODULE)
    overrides.resolving_view = lambda server_args: server_args
    overrides.model_config_of = lambda server_args: SimpleNamespace(
        hf_config=SimpleNamespace(
            architectures=server_args.architectures, model_type=getattr(server_args, "model_type", None)
        )
    )
    # a resolution a step declares: the flag set on the server arguments, and noted
    overrides.declare_resolution = lambda server_args, by, **values: server_args.__dict__.update(
        values, declared_by=by
    )
    monkeypatch.setitem(sys.modules, _RESOLUTION_HOOKS_MODULE, hooks)
    monkeypatch.setitem(sys.modules, _OVERRIDES_MODULE, overrides)
    return steps


def test_beside_sgl_amd_mono_the_flag_on_a_model_it_has_a_spec_for_asks_for_one_plugin(
    monkeypatch, installed, registered, specs, resolution_steps
):
    """SGLang takes one spec an architecture: beside sgl-amd-mono, aklr registers none, and
    --enable-amd-monokernel on a model it has a spec for stops start-up, naming both plugins and how to
    choose one."""
    installed("aklr", "sgl_amd_mono")
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    specs("0.5.23")
    monokernels.register_specs()
    assert registered == []
    ran = []
    with pytest.raises(ValueError, match="aklr.*Newer.*sgl_amd_mono.*SGLANG_PLUGINS"):
        resolution_steps["handle_amd_monokernel"](
            SimpleNamespace(enable_amd_monokernel=True, architectures=["Newer"]), ran.append
        )
    assert ran == []


@pytest.mark.parametrize(
    "flag, architectures",
    [(False, ["Newer"]), (True, ["Other"]), (True, ["Older"])],
    ids=["no flag", "a model aklr has no spec for", "a spec untested on the release"],
)
def test_beside_sgl_amd_mono_any_other_start_up_runs_sglang_s_own_step(
    monkeypatch, installed, registered, specs, resolution_steps, flag, architectures
):
    """Only the flag on a model aklr serves asks for one plugin: sgl-amd-mono serves the others."""
    installed("aklr", "sgl_amd_mono")
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    specs("0.5.23")
    monokernels.register_specs()
    server_args = SimpleNamespace(enable_amd_monokernel=flag, architectures=architectures)
    ran = []
    resolution_steps["handle_amd_monokernel"](server_args, ran.append)
    assert ran == [server_args]


@pytest.fixture
def setup_checks(monkeypatch):
    """SGLang's start-up checks of the flag (``monokernel_disable_reasons``): the reasons they return, set
    by the test; or an exception they raise."""
    checks = SimpleNamespace(reasons=[], raises=None, calls=0)

    def monokernel_disable_reasons(*, cfg, model_config, isa):
        checks.calls += 1
        if checks.raises:
            raise checks.raises
        return "the spec", list(checks.reasons)

    binding = ModuleType(_BINDING_MODULE)
    binding.device_isa = lambda: "gfx950"
    binding.monokernel_disable_reasons = monokernel_disable_reasons
    monkeypatch.setitem(sys.modules, _BINDING_MODULE, binding)
    return checks


@pytest.fixture
def flagged(monkeypatch, installed, registered, specs, resolution_steps, setup_checks):
    """AKLR's specs registered, "Newer" a model it passes the flag for when its model type is "newer_41";
    returns SGLang's --enable-amd-monokernel step run on a server of the given arguments."""
    installed("aklr")
    specs("0.5.23")
    monkeypatch.setattr(monokernels, "FLAGGED", {"Newer": "newer_41"})
    monokernels.register_specs()

    def start(**server_args):
        args = SimpleNamespace(**{"enable_amd_monokernel": False, "model_type": "newer_41", **server_args})
        ran = []
        resolution_steps["handle_amd_monokernel"](args, ran.append)
        assert ran == [args]  # SGLang's own step runs after, on what AKLR declared
        return args

    return start


def test_a_flagged_model_s_server_gets_the_flag_where_its_spec_accepts_the_setup(flagged, caplog):
    args = flagged(architectures=["Newer"])
    assert args.enable_amd_monokernel is True and args.declared_by == monokernels.__name__
    assert "aklr passes --enable-amd-monokernel for Newer" in caplog.text


def test_the_flag_aklr_passes_has_a_switch(monkeypatch, flagged, setup_checks, caplog):
    """An e2e recipe's AKLR-on run without the monokernel: the model runs SGLang's own forward, unless the
    command line passes the flag itself."""
    monkeypatch.setenv(monokernels.ENV_PASS_FLAG, "0")
    args = flagged(architectures=["Newer"])
    assert args.enable_amd_monokernel is False and setup_checks.calls == 0
    assert "aklr's monokernel for Newer is off: AKLR_SGLANG_MONOKERNEL=0" in caplog.text
    assert flagged(architectures=["Newer"], enable_amd_monokernel=True).enable_amd_monokernel is True
    monkeypatch.setenv(monokernels.ENV_PASS_FLAG, "off")
    with pytest.raises(ValueError, match="AKLR_SGLANG_MONOKERNEL='off'"):
        flagged(architectures=["Newer"])


@pytest.mark.parametrize("refusal", ["a reason", "a check that raises"])
def test_a_setup_the_spec_refuses_keeps_sglang_s_forward_and_logs_why(flagged, setup_checks, caplog, refusal):
    """The server did not ask for the monokernel: a setup it cannot run is no reason to stop its start."""
    if refusal == "a reason":
        setup_checks.reasons = ["tp_size 8 is not one of [2, 4]"]
    else:
        setup_checks.raises = RuntimeError("no GPU")
    args = flagged(architectures=["Newer"])
    assert args.enable_amd_monokernel is False
    assert "aklr leaves Newer on sglang's own forward" in caplog.text
    assert ("tp_size 8" if refusal == "a reason" else "RuntimeError: no GPU") in caplog.text


@pytest.mark.parametrize(
    "server_args",
    [
        {"architectures": ["Newer"], "enable_amd_monokernel": True},
        {"architectures": ["Newer"], "model_type": "newer_4"},
        {"architectures": ["Other"]},
    ],
    ids=["the flag passed", "another model of the class", "another architecture"],
)
def test_any_other_server_is_left_to_sglang_s_own_step(flagged, setup_checks, server_args):
    args = flagged(**server_args)
    assert args.enable_amd_monokernel is server_args.get("enable_amd_monokernel", False)
    assert setup_checks.calls == 0 and not hasattr(args, "declared_by")


def test_without_a_flagged_spec_on_the_release_no_step_is_wrapped(
    monkeypatch, installed, registered, specs, resolution_steps
):
    installed("aklr")
    specs("0.5.23")
    monkeypatch.setattr(monokernels, "FLAGGED", {"Older": "older_1"})
    monokernels.register_specs()
    assert resolution_steps == {}


def test_beside_sgl_amd_mono_a_flagged_model_s_server_runs_and_logs_the_monokernel_off(
    monkeypatch, installed, registered, specs, resolution_steps, setup_checks, caplog
):
    """AKLR registered no spec there, so it passes no flag: the server would stop on it."""
    installed("aklr", "sgl_amd_mono")
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    specs("0.5.23")
    monkeypatch.setattr(monokernels, "FLAGGED", {"Newer": "newer_41"})
    monokernels.register_specs()
    args = SimpleNamespace(enable_amd_monokernel=False, architectures=["Newer"], model_type="newer_41")
    ran = []
    resolution_steps["handle_amd_monokernel"](args, ran.append)
    assert ran == [args] and args.enable_amd_monokernel is False and setup_checks.calls == 0
    assert "aklr's monokernel for Newer is off" in caplog.text and "SGLANG_PLUGINS=aklr" in caplog.text


def test_every_flagged_model_has_a_spec():
    assert set(monokernels.FLAGGED) <= set(monokernels.SPECS)


def test_every_spec_was_tested_on_the_installed_sglang():
    """A new sglang image needs the specs tested on it."""
    try:
        installed = hook.sglang_version()
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("sglang is not installed")
    assert [arch for arch, (_, versions) in monokernels.SPECS.items() if installed not in versions] == []


def test_the_flag_s_resolution_step_is_overridable_on_the_installed_sglang():
    """Beside sgl-amd-mono, aklr wraps SGLang's --enable-amd-monokernel step by its name, with the server
    arguments read as that step reads them: a new sglang image needs them as they are there."""
    hooks = pytest.importorskip(_RESOLUTION_HOOKS_MODULE)
    overrides = pytest.importorskip(_OVERRIDES_MODULE)
    # SGLang checks the name before it takes a wrapper, so naming the step wraps nothing
    hooks.register_resolution_hook("handle_amd_monokernel")
    assert callable(overrides.model_config_of) and callable(overrides.resolving_view)
    # and what the flag AKLR passes itself goes through
    binding = pytest.importorskip(_BINDING_MODULE)
    assert callable(overrides.declare_resolution) and callable(binding.device_isa)
    assert list(inspect.signature(binding.monokernel_disable_reasons).parameters) == [
        "cfg",
        "model_config",
        "isa",
    ]


def test_every_spec_is_a_monospec_of_the_installed_api():
    """Each spec imports on the installed SGLang, written against its MONOKERNEL_API_VERSION."""
    amd = pytest.importorskip(_SPEC_MODULE)
    for path, _ in monokernels.SPECS.values():
        module, _, attr = path.partition(":")
        spec = getattr(importlib.import_module(module), attr)
        assert isinstance(spec, amd.MonoSpec) and spec.api_version == amd.MONOKERNEL_API_VERSION, path
