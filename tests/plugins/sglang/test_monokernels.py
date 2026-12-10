# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""register_specs(): the specs tested on the installed SGLang, unless SGLang loads sgl-amd-mono, which
registers the same backend; and the check of kimik3_kda_front, Kimi-K3's KDA launch."""

import ast
import importlib
import importlib.metadata
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from aklr.plugins.sglang import hook, monokernels

_SPEC_MODULE = "sglang.kernels.plugin_kernels.amd.spec"
_RESOLUTION_HOOKS_MODULE = "sglang.srt.arg_groups.resolution_hooks"
_OVERRIDES_MODULE = "sglang.srt.arg_groups.overrides"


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


@pytest.mark.parametrize(
    "watchdog, seconds",
    [(300, 270.0), (10, 9.0), (10000, 5497.0), (None, 270.0), (0, 270.0)],
    ids=[
        "SGLang's default",
        "the smallest SGLang starts a monokernel with",
        "more than a wait's check holds",
        "no watchdog",
        "a watchdog of 0",
    ],
)
def test_a_kimi_k31_wait_lasts_nine_tenths_of_the_server_s_watchdog(watchdog, seconds):
    """SGLang's own limit for a spec's waits is half the watchdog and at most 60 s, which a rank held by other
    processes passes; Kimi-K3.1's follow the watchdog and stay under it. A server with none waits as under
    SGLang's default of 300 s."""
    from aklr.plugins.sglang.monokernels import kimi_k31

    assert kimi_k31.wait_deadline_s(watchdog, 5497) == pytest.approx(seconds)


@pytest.mark.parametrize("watchdog, seconds", [(300.0, 270.0), (100.0, 90.0)], ids=["300 s", "100 s"])
def test_kimi_k31_s_build_hands_that_limit_to_kimi_k3_s_launches_and_to_the_dcp_reduce(
    monkeypatch, watchdog, seconds
):
    """Kimi-K3's build gives its runner the limit of the context it is called with, and the DCP reduce's launch
    takes the one it is installed with: both get Kimi-K3.1's, not the 60 s of the context SGLang built."""
    spec = pytest.importorskip("aklr.plugins.sglang.monokernels.kimi_k31.spec")
    amd = pytest.importorskip(_SPEC_MODULE)
    runtime_context = pytest.importorskip("sglang.srt.runtime_context")
    msgspec = pytest.importorskip("msgspec")
    from aklr.plugins.sglang.monokernels.kimi_k31 import dcp_glue

    limits = {}
    monkeypatch.setattr(runtime_context, "get_device", lambda: SimpleNamespace(watchdog_timeout=watchdog))

    def kimi_k3_s_build(model, hf_config, ctx, k2_more=None):
        limits["Kimi-K3's build"] = ctx.deadline_s
        return SimpleNamespace(k2_options=lambda: [])

    monkeypatch.setattr(spec.k3, "SPEC", msgspec.structs.replace(spec.k3.SPEC, build=kimi_k3_s_build))
    monkeypatch.setattr(
        dcp_glue, "install", lambda heads, deadline_s, layers: limits.setdefault("the DCP reduce", deadline_s)
    )
    dsa_attention = SimpleNamespace(w_vc_qrep=None, dcp_size=8, num_local_heads=12)
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(self_attn=dsa_attention)]))
    ctx = amd.BuildContext(isa="gfx950", widths=(5,), deadline_s=60.0, copies={})
    spec.SPEC.build(model, None, ctx)
    assert limits == {"Kimi-K3's build": seconds, "the DCP reduce": seconds}


def layer_options():
    """The OPT_* bits and K2_OPT, Kimi-K3's word, as kimi_k3/gfx950/layer.py assigns them. Read from its source:
    the module imports the kernels' compiler, which a machine without the GPU stack does not have."""
    from aklr.plugins.sglang.monokernels import kimi_k3

    names = {}

    def value(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return names[node.id]
        return value(node.left) | value(node.right)

    source = Path(kimi_k3.__file__).parent / "gfx950" / "layer.py"
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.startswith("OPT_") or name == "K2_OPT":
                names[name] = value(node.value)
    return SimpleNamespace(**names)


def test_kimi_k31_s_layer_launch_has_six_option_bits_on_that_kimi_k3_s_word_has_off():
    """The launch is Kimi-K3's kernel. Kimi-K3's option word stays the layer module's K2_OPT, 29563; Kimi-K3.1's
    spec switches six bits on on top of it, which makes 4125563, the word its measured arms set by hand. None of
    the six is on in Kimi-K3's word, and OPT_GATE_LOCAL is on in neither."""
    from aklr.plugins.sglang.monokernels import kimi_k31

    layer = layer_options()
    assert layer.K2_OPT == 29563
    assert [getattr(layer, name) for name in kimi_k31.K2_MORE] == [
        32768,
        131072,
        262144,
        524288,
        1048576,
        2097152,
    ]
    more = kimi_k31.k2_more(layer)
    assert more == 4096000 and not more & layer.K2_OPT
    assert layer.K2_OPT | more == 4125563
    assert not (layer.K2_OPT | more) & layer.OPT_GATE_LOCAL


def test_kimi_k31_s_build_hands_kimi_k3_s_its_option_bits(monkeypatch):
    """Kimi-K3's build keys the layer launch with its own word unless the spec that calls it hands it more bits:
    Kimi-K3.1's does, and Kimi-K3's own spec, which SGLang calls with three arguments, hands none."""
    spec = pytest.importorskip("aklr.plugins.sglang.monokernels.kimi_k31.spec")
    amd = pytest.importorskip(_SPEC_MODULE)
    runtime_context = pytest.importorskip("sglang.srt.runtime_context")
    msgspec = pytest.importorskip("msgspec")
    from aklr.plugins.sglang.monokernels import kimi_k31
    from aklr.plugins.sglang.monokernels.kimi_k31 import dcp_glue

    handed = []

    def kimi_k3_s_build(model, hf_config, ctx, k2_more=None):
        handed.append(k2_more)
        return SimpleNamespace(k2_options=lambda: [])

    monkeypatch.setattr(runtime_context, "get_device", lambda: SimpleNamespace(watchdog_timeout=300.0))
    monkeypatch.setattr(spec.k3, "SPEC", msgspec.structs.replace(spec.k3.SPEC, build=kimi_k3_s_build))
    monkeypatch.setattr(dcp_glue, "install", lambda heads, deadline_s, layers: True)
    model = SimpleNamespace(model=SimpleNamespace(layers=[]))
    spec.SPEC.build(model, None, amd.BuildContext(isa="gfx950", widths=(5,), deadline_s=60.0, copies={}))
    assert handed == [kimi_k31.k2_more]


def test_registers_the_specs_tested_on_the_installed_release_and_logs_the_others(
    installed, registered, specs, caplog
):
    installed("aklr")
    specs("0.5.23")
    monokernels.register_specs()
    assert registered == [{"backend": "amd", "architecture": "Newer", "path": "package.newer:SPEC"}]
    assert "Older" in caplog.text and "Newer" not in caplog.text and "0.5.23" in caplog.text


@pytest.fixture(params=["handle_amd_monokernel", "handle_monokernel"], ids=["0.5.23", "0.5.24"])
def resolution_steps(monkeypatch, request):
    """SGLang's server-argument resolution: the steps plugins wrap, by name, on server arguments that name
    the model's architectures. A release takes a wrapper for the steps it has alone, and names the step that
    reads --enable-amd-monokernel its own way."""
    steps = {}

    def register_resolution_hook(name):
        if name != request.param:
            raise ValueError(f"{name!r} is not an overridable resolution hook")
        return lambda step: steps.setdefault("the flag's", step)

    hooks = ModuleType(_RESOLUTION_HOOKS_MODULE)
    hooks.register_resolution_hook = register_resolution_hook
    overrides = ModuleType(_OVERRIDES_MODULE)
    overrides.resolving_view = lambda server_args: server_args
    overrides.model_config_of = lambda server_args: SimpleNamespace(
        hf_config=SimpleNamespace(architectures=server_args.architectures)
    )
    monkeypatch.setitem(sys.modules, _RESOLUTION_HOOKS_MODULE, hooks)
    monkeypatch.setitem(sys.modules, _OVERRIDES_MODULE, overrides)
    return steps


@pytest.fixture
def kimik3_spec(monkeypatch):
    """Kimi-K3's spec module, imported on a stand-in of SGLang's monokernel API and dropped after the test."""
    api = ModuleType(_SPEC_MODULE)
    for name in ("DeviceLimits", "MonoSpec", "Numerics", "Requirements"):
        setattr(api, name, lambda *args, **kwargs: SimpleNamespace(**kwargs))
    api.Feature = SimpleNamespace(SPECULATIVE_DECODING="speculative", CONTEXT_PARALLEL="context parallel")
    api.NumericsKind = SimpleNamespace(TOLERANCE="tolerance")
    monkeypatch.setitem(sys.modules, _SPEC_MODULE, api)
    name = "aklr.plugins.sglang.monokernels.kimik3.spec"
    package = importlib.import_module("aklr.plugins.sglang.monokernels.kimik3")
    monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(package, "spec", None, raising=False)
    del sys.modules[name]
    return importlib.import_module(name)


def kimi_k3_mla_layer(dcp_size):
    """A Kimi-K3 MLA decoder layer stand-in: the tensors kimik3_mla_front reads, in bf16, under ``dcp_size``."""
    import torch

    def weight(*shape):
        return SimpleNamespace(weight=torch.zeros(shape, dtype=torch.bfloat16))

    attn = SimpleNamespace(
        dcp_size=dcp_size,
        fused_qkv_a_proj_with_mqa=weight(4, 8),
        q_b_proj=weight(6, 2),
        g_proj=weight(4, 8),
        w_kc=torch.zeros(2, 1, 3, dtype=torch.bfloat16),
        q_a_layernorm=weight(2),
        kv_a_layernorm=weight(1),
    )
    return SimpleNamespace(
        self_attn=attn,
        self_attention_res_proj=weight(1, 8),
        self_attention_res_norm=weight(8),
        input_layernorm=SimpleNamespace(weight=weight(8).weight, variance_epsilon=1e-5),
    )


@pytest.mark.parametrize(
    "dcp_size, takes", [(8, True), (4, False), (1, False)], ids=["DCP8", "DCP4", "no DCP"]
)
def test_kimi_k3_s_mla_launch_takes_an_mla_layer_only_where_decode_context_parallelism_spans_the_tp_group(
    kimik3_spec, dcp_size, takes
):
    """kimik3_mla_front packs every TP rank's heads for the DCP verify, which reads its own DCP group's: at TP8 a
    layer under DCP4 (the verify reads 48 heads) or without DCP gets no tensors, so it is neither built nor routed."""
    args = kimik3_spec.mla_call_args(kimi_k3_mla_layer(dcp_size), 8)
    assert (args is not None) is takes
    if takes:
        assert args["kc_weight"].shape == (2, 3, 1) and args["eps"] == 1e-5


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
        resolution_steps["the flag's"](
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
    resolution_steps["the flag's"](server_args, ran.append)
    assert ran == [server_args]


def _entries():
    """Every declared spec's (path, releases), those of an architecture's family included."""
    for entry in monokernels.SPECS.values():
        yield from entry.values() if isinstance(entry, dict) else [entry]


def test_registers_a_shared_architecture_as_the_family_of_its_members_tested_on_the_release(
    monkeypatch, installed, registered, caplog
):
    """SGLang takes one spec an architecture: models sharing one stand behind their family."""
    installed("aklr")
    monkeypatch.setattr(
        monokernels,
        "SPECS",
        {
            "Shared": {"a": ("package.a:SPEC", ("0.5.23",)), "b": ("package.b:SPEC", ("0.5.22",))},
            "Untested": {"c": ("package.c:SPEC", ("0.5.22",))},
        },
    )
    monkeypatch.setattr(hook, "sglang_version", lambda: "0.5.23")
    monokernels.register_specs()
    assert registered == [
        {"backend": "amd", "architecture": "Shared", "path": "aklr.plugins.sglang.monokernels.family:Shared"}
    ]
    assert "Untested" in caplog.text and "Shared" not in caplog.text


def test_the_flag_s_resolution_step_is_overridable_on_the_installed_sglang():
    """Beside sgl-amd-mono, aklr wraps SGLang's --enable-amd-monokernel step by one of the names it knows, with
    the server arguments read as that step reads them: a new sglang image needs them as they are there."""
    hooks = pytest.importorskip(_RESOLUTION_HOOKS_MODULE)
    overrides = pytest.importorskip(_OVERRIDES_MODULE)

    def overridable(name):
        # SGLang checks the name before it takes a wrapper, so naming the step wraps nothing
        try:
            hooks.register_resolution_hook(name)
        except ValueError:
            return False
        return True

    assert any(overridable(name) for name in monokernels.FLAG_STEPS)
    assert callable(overrides.model_config_of) and callable(overrides.resolving_view)


def test_every_spec_is_a_monospec_of_the_installed_api():
    """Each spec imports on the installed SGLang, written against its MONOKERNEL_API_VERSION."""
    amd = pytest.importorskip(_SPEC_MODULE)
    for path, _ in _entries():
        module, _, attr = path.partition(":")
        spec = getattr(importlib.import_module(module), attr)
        assert isinstance(spec, amd.MonoSpec) and spec.api_version == amd.MONOKERNEL_API_VERSION, path


def test_kimi_k3_s_spec_is_registered_on_0_5_23_and_the_flag_s_step_is_left_alone(
    monkeypatch, installed, registered, resolution_steps
):
    """Without sgl-amd-mono, Kimi-K3's spec is registered as every other is and SGLang's step for
    --enable-amd-monokernel is not wrapped: a server started without the flag runs without the monokernel."""
    installed("aklr")
    monkeypatch.setattr(hook, "sglang_version", lambda: "0.5.23")
    monokernels.register_specs()
    path = monokernels.SPECS["KimiK3ForConditionalGeneration"][0]
    assert {"backend": "amd", "architecture": "KimiK3ForConditionalGeneration", "path": path} in registered
    assert resolution_steps == {}


_KDA_FRONT_STATES = ("conv_state", "conv_window", "ring_v", "ring_k", "ring_g", "ring_beta")


@pytest.mark.parametrize("state", _KDA_FRONT_STATES)
def test_kimi_k3_s_kda_launch_leaves_every_state_entry_it_does_not_write_word_for_word(state):
    """kimik3_kda_front's states are bounded over the entries the call writes; every other entry of a pool must stay
    as it was. One such entry moved by an ulp stays under the bound over the whole pool (its other entries dilute
    the noise) and fails the check; a written entry's rounding within the bound passes it."""
    import torch

    from aklr.core.contract.reference import OpReference
    from tests.op_case import OpCase

    point = OpCase.of("kimik3_kda_front@1.0").point
    # a line the two requests do not write
    case = OpCase(point.model_copy(update={"axes": {**point.axes, "n_lines": 3}}))
    reference, schema = case.contract.reference, case.schema()
    expected = reference.reference(**case.inputs(), **case.point.attrs)
    written = reference.written(state, expected)
    assert written.any() and not written.all()

    def outputs():
        return {name: expected[name].clone() for name, spec in schema.tensors().items() if spec.error_bounds}

    assert reference.check(outputs(), expected, schema) == {}
    if expected[state].dtype == torch.float32:
        noisy = outputs()
        noisy[state][written] *= 1 + 2**-20
        assert reference.check(noisy, expected, schema) == {}
    moved = outputs()
    words = moved[state].view(torch.int16 if moved[state].dtype == torch.bfloat16 else torch.int32)
    words[tuple((~written).nonzero()[0])] += 1
    assert OpReference.check(reference, moved, expected, schema) == {}
    assert list(reference.check(moved, expected, schema)) == [state]
