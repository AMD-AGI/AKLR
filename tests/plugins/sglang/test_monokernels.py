# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""register_specs(): the specs tested on the installed SGLang, unless SGLang loads sgl-amd-mono, which
registers the same backend; Kimi-K3.1's spec beside Kimi-K3's; and the check of kimik3_kda_front, Kimi-K3's KDA
launch."""

import importlib
import importlib.metadata
import sys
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
    api.Feature = SimpleNamespace(
        SPECULATIVE_DECODING="speculative", CONTEXT_PARALLEL="context parallel", KV_OFFLOAD="KV offload"
    )
    api.NumericsKind = SimpleNamespace(TOLERANCE="tolerance")
    monkeypatch.setitem(sys.modules, _SPEC_MODULE, api)
    name = "aklr.plugins.sglang.monokernels.kimik3.spec"
    package = importlib.import_module("aklr.plugins.sglang.monokernels.kimik3")
    monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(package, "spec", None, raising=False)
    del sys.modules[name]
    return importlib.import_module(name)


def kimi_k3_mla_layer(dcp_size, indexer=None):
    """A Kimi-K3 MLA decoder layer stand-in: the tensors kimik3_mla_front reads, in bf16, under ``dcp_size``; with
    ``indexer``, a Kimi-K3.1 DSA layer."""
    import torch

    def weight(*shape):
        return SimpleNamespace(weight=torch.zeros(shape, dtype=torch.bfloat16))

    attn = SimpleNamespace(
        indexer=indexer,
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


def test_kimi_k3_s_mla_launch_leaves_a_kimi_k3_1_dsa_layer_to_sglang(kimik3_spec):
    """A Kimi-K3.1 DSA layer has kimik3_mla_front's tensors and spans the TP group under DCP8, but its attention
    also runs an indexer, which the launch does not: it gets no tensors, so its attention stays SGLang's."""
    assert kimik3_spec.mla_call_args(kimi_k3_mla_layer(8, indexer=object()), 8) is None


def kimi_k3_kda_layer(merged_in_proj):
    """A Kimi-K3 KDA decoder layer stand-in at TP8 (12 heads a rank): the tensors kimik3_kda_front reads, in bf16;
    ``merged_in_proj`` is whether SGLang 1.0.0 on gfx950 merged its in-projections into one weight."""
    import torch

    def weight(*shape):
        return SimpleNamespace(weight=torch.zeros(shape, dtype=torch.bfloat16))

    heads, width = 12, 128
    merged = SimpleNamespace(weight=torch.zeros(4 * heads * width + 136, 8)) if merged_in_proj else None
    attn = SimpleNamespace(
        qkv_conv1d=weight(3 * heads * width, 1, 4),
        fused_qkvg_proj=weight(4 * heads * width, 8),
        _bfa_w=torch.zeros(136, 8, dtype=torch.bfloat16),
        _qkvgbfa_layer=merged,
        use_full_rank_gate=True,
        attn=SimpleNamespace(
            bias=None,
            lower_bound=-5.0,
            num_q_heads=heads,
            num_k_heads=heads,
            num_v_heads=heads,
            head_q_dim=width,
            head_k_dim=width,
            head_v_dim=width,
            conv_weights=torch.zeros(3 * heads * width, 4, dtype=torch.bfloat16),
        ),
        f_b_proj=weight(heads * width, width),
        A_log=torch.zeros(heads, 1, 1),
        dt_bias=torch.zeros(heads * width),
        o_norm=weight(width),
    )
    return SimpleNamespace(
        self_attn=attn,
        self_attention_res_proj=weight(1, 8),
        self_attention_res_norm=weight(8),
        input_layernorm=SimpleNamespace(weight=weight(8).weight, variance_epsilon=1e-5),
    )


def test_kimi_k3_s_kda_launch_leaves_a_layer_whose_in_projections_sglang_merged(kimik3_spec):
    """SGLang 1.0.0 on gfx950 merges a KDA layer's [q, k, v, g | f_a | b] in-projections into one weight
    (``_qkvgbfa_layer``), where kimik3_kda_front reads the two it was measured with: a merged layer gets no tensors
    (its attention stays SGLang's, quietly), an unmerged one does."""
    assert kimik3_spec.front_call_args(kimi_k3_kda_layer(merged_in_proj=True)) is None
    args = kimik3_spec.front_call_args(kimi_k3_kda_layer(merged_in_proj=False))
    assert args is not None and args["a_log"].numel() == 12 and args["lower_bound"] == -5.0


def test_kimi_k3_1_s_spec_takes_dflash_verify_steps_of_one_or_two_requests_with_kv_offload(kimik3_spec):
    """Kimi-K3.1's daily recipe verifies 5-token DFLASH chains on the dsa backend SGLang picks for its DSA layers and
    offloads KV to the host: its spec routes the 5- and 10-row steps of that, while Kimi-K3's stays on DSpark's 8-
    and 16-row ones on aiter without KV offload."""
    k31, k3 = kimik3_spec.SPEC_K31, kimik3_spec.SPEC
    assert k31.name == "kimik31_aklr" and k31.devices["gfx950"].widths == (5, 10)
    assert k31.requires.server_args["speculative_algorithm"] == frozenset({"DFLASH"})
    assert k31.requires.attention_backends == frozenset({"dsa"})
    assert k31.features == {"speculative", "context parallel", "KV offload"}
    assert k3.devices["gfx950"].widths == (8, 16)
    assert k3.requires.server_args["speculative_algorithm"] == frozenset({"DSPARK"})
    assert k3.requires.attention_backends == frozenset({"aiter"})
    assert k3.features == {"speculative", "context parallel"}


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


def test_every_spec_was_tested_on_the_installed_sglang():
    """A new sglang image needs the specs tested on it."""
    try:
        installed = hook.sglang_version()
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("sglang is not installed")
    assert [path for path, versions in _entries() if installed not in versions] == []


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


@pytest.mark.parametrize("release, registers", [("1.0.0", True), ("0.5.23", False)])
def test_kimi_k3_1_s_spec_is_registered_on_sglang_1_0_0_only(
    monkeypatch, installed, registered, release, registers
):
    """Kimi-K3.1's spec was tested on SGLang 1.0.0 alone, under its own architecture beside Kimi-K3's."""
    installed("aklr")
    monkeypatch.setattr(hook, "sglang_version", lambda: release)
    monokernels.register_specs()
    entry = {
        "backend": "amd",
        "architecture": "KimiK31ForConditionalGeneration",
        "path": "aklr.plugins.sglang.monokernels.kimik3.spec:SPEC_K31",
    }
    assert (entry in registered) is registers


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


_FORWARD_CONTEXT_MODULE = "sglang.srt.model_executor.forward_context"


def kimi_k3_kda_backend(monkeypatch, cache, *, state_pool):
    """SGLang's KDA backend behind the forward context, holding ``cache`` as the KDA layer 3's recurrent state: read
    through its state pool (``state_pool``, SGLang 1.0.0) or through the request pool (0.5.23)."""
    metadata = SimpleNamespace(
        mamba_cache_indices=[10, 11, 12],
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_parent_token=None,
    )
    backend = SimpleNamespace(forward_metadata=metadata, verify_intermediate_state_indices=[20, 21, 22])
    states = {3: cache}
    if state_pool:
        backend.state_layer_cache = states.__getitem__
        backend.req_to_token_pool = SimpleNamespace()
    else:
        backend.req_to_token_pool = SimpleNamespace(mamba2_layer_cache=states.__getitem__)
    context = ModuleType(_FORWARD_CONTEXT_MODULE)
    context.get_attn_backend = lambda: SimpleNamespace(linear_attn_backend=backend)
    monkeypatch.setitem(sys.modules, _FORWARD_CONTEXT_MODULE, context)
    return backend


@pytest.mark.parametrize("state_pool", [True, False], ids=["1.0.0", "0.5.23"])
def test_kimi_k3_s_kda_launch_takes_the_layer_s_state_where_sglang_s_kda_backend_reads_it(
    monkeypatch, kimik3_spec, state_pool
):
    """kimik3_kda_front writes the pools SGLang's KDA verify reads: the layer's recurrent state from the backend's
    state pool on SGLang 1.0.0 (whose request pool no longer slices it), from the request pool on 0.5.23."""
    cache = SimpleNamespace(
        conv=["conv"],
        intermediate_conv_window=["window"],
        temporal="ssm",
        replayssm_rawv="v",
        replayssm_rawk="k",
        replayssm_g="g",
        replayssm_beta="beta",
    )
    kimi_k3_kda_backend(monkeypatch, cache, state_pool=state_pool)
    layer = SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(layer_id=3)))
    assert kimik3_spec.front_state(layer, 2) == {
        "conv_state": "conv",
        "cache_indices": [10, 11],
        "conv_window": "window",
        "window_indices": [20, 21],
        "ssm_state": "ssm",
        "ring_v": "v",
        "ring_k": "k",
        "ring_g": "g",
        "ring_beta": "beta",
    }


_LINEAR_ATTENTION_PACKAGE = "sglang.srt.layers.attention.linear"


@pytest.mark.parametrize(
    "ragged, reason", [(None, None), ("a layout", "ragged verify layout")], ids=["chains", "ragged"]
)
def test_kimi_k3_s_kda_launch_takes_a_verify_step_of_whole_chains_on_sglang_1_0_0(
    monkeypatch, kimik3_spec, ragged, reason
):
    """On SGLang 1.0.0 a verify step's ragged layout is the ForwardBatch's (its DSpark verify input only seeds it)
    and the layer's ring is in the backend's state pool: a ring-mode step of whole chains takes kimik3_kda_front, a
    ragged one is left to SGLang."""
    cache = SimpleNamespace(replayssm_rawv="v", intermediate_ssm=None)
    backend = kimi_k3_kda_backend(monkeypatch, cache, state_pool=True)

    class TritonKDAKernel:
        pass

    backend.kernel_dispatcher = SimpleNamespace(
        verify_kernel=TritonKDAKernel(), verify_backend=SimpleNamespace(is_nv_cutedsl=lambda: False)
    )
    kda_backend = ModuleType(f"{_LINEAR_ATTENTION_PACKAGE}.kda_backend")
    kda_backend.is_cuda = lambda: False
    utils = ModuleType(f"{_LINEAR_ATTENTION_PACKAGE}.utils")
    utils.pp_spec_stable_rows_enabled = lambda: False
    package = ModuleType(_LINEAR_ATTENTION_PACKAGE)
    package.kda_backend, package.utils = kda_backend, utils
    for module in (package, kda_backend, utils):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    layer = SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(layer_id=3)))
    step = SimpleNamespace(spec_info=SimpleNamespace(draft_token_num=8), ragged_verify_layout=ragged)
    assert kimik3_spec.front_step_reason(layer, step, 16) == reason


def kimi_k3_moe(**changes):
    """A Kimi-K3 MoE layer stand-in that meets every clause of ``latent_moe_falls_back``, with ``changes`` set over it:
    a dotted name ("shared_experts.act_fn.beta") sets a field of a field."""
    import torch

    moe = SimpleNamespace(
        _eligible_for_fused_front=True,
        _front_fp32=False,
        _front_w=torch.zeros(1, dtype=torch.bfloat16),
        _front_sizes=(8, 4, 3),
        experts=SimpleNamespace(num_experts=4),
        shared_experts=SimpleNamespace(
            down_proj=SimpleNamespace(weight=torch.zeros(2, 4, dtype=torch.bfloat16)),
            act_fn=type("SituAndMul", (), {})(),
        ),
        moe_hidden_size=3,
        num_shared_experts=2,
        topk=object(),
        routed_expert_norm=object(),
        routed_expert_up_proj=SimpleNamespace(quant_method=type("UnquantizedLinearMethod", (), {})()),
    )
    moe.shared_experts.act_fn.beta, moe.shared_experts.act_fn.linear_beta = 4.0, 25.0
    for name, value in changes.items():
        *path, leaf = name.split(".")
        target = moe
        for part in path:
            target = getattr(target, part)
        setattr(target, leaf, value)
    return moe


@pytest.fixture
def moe_stand_ins(monkeypatch, kimik3_spec):
    """What ``moe_unmet`` reads from SGLang and from the K3 route, stood in for: the all-reduce fusion and the EP size;
    a8w4's layout, the top-k's and the experts' clauses (``route_clauses``: their own tests are the route's). The
    route's module stands in too, its latent_moe_falls_back set by a test."""
    state = SimpleNamespace(
        ar_fusion=False, ep_size=1, a8w4=True, topk_falls_back=False, experts_fall_back=False
    )
    monkeypatch.setattr(
        kimik3_spec,
        "route_clauses",
        lambda: {
            kimik3_spec.A8W4: lambda moe: not state.a8w4,
            kimik3_spec.TOPK: lambda moe: state.topk_falls_back,
            kimik3_spec.EXPERTS: lambda moe: state.experts_fall_back,
        },
    )
    fusion = ModuleType("sglang.srt.layers.communication.k3_ar_fusion")
    fusion.enabled = lambda: state.ar_fusion
    communication = ModuleType("sglang.srt.layers.communication")
    communication.k3_ar_fusion = fusion
    runtime_context = ModuleType("sglang.srt.runtime_context")
    runtime_context.get_parallel = lambda: SimpleNamespace(moe_ep_size=state.ep_size)
    route = ModuleType("aklr.plugins.sglang.models.kimi_k3.api")
    route.latent_moe_falls_back = lambda moe: False
    for name, module in (
        ("sglang.srt.layers.communication.k3_ar_fusion", fusion),
        ("sglang.srt.layers.communication", communication),
        ("sglang.srt.runtime_context", runtime_context),
        ("aklr.plugins.sglang.models.kimi_k3.api", route),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr("aklr.plugins.sglang.models.kimi_k3.api", route, raising=False)
    state.route = route
    return state


_UNMET = [
    ({"_eligible_for_fused_front": False}, "the fused front eligible"),
    ({"_front_fp32": True}, "a bf16 front (_front_fp32 is set)"),
    ({"_front_w": None}, "the merged front weight"),
    ({"_front_sizes": (8, 4, 4)}, "the front's sizes (shared gate-up, experts, latent)"),
    ({"num_shared_experts": None}, "shared experts"),
    (
        {"shared_experts.act_fn": type("GeluAndMul", (), {"beta": 4.0, "linear_beta": 25.0})()},
        "SituAndMul on the shared experts",
    ),
    ({"shared_experts.act_fn.beta": 1.0}, "SiTU 4 / 25 on the shared experts"),
    (
        {"shared_experts.down_proj.weight": SimpleNamespace(shape=(2, 4), dtype="float16")},
        "the shared down projection in the front's dtype",
    ),
    ({"routed_expert_norm": None}, "a routed expert norm"),
    ({"routed_expert_up_proj": None}, "a latent up projection"),
    (
        {"routed_expert_up_proj": SimpleNamespace(quant_method=type("Fp8LinearMethod", (), {})())},
        "an unquantized latent up projection",
    ),
]


def test_kimi_k3_s_route_clauses_are_the_three_the_route_s_module_decides(kimik3_spec):
    """The real seam, unpatched: the three clauses by name, each a check of the MoE (the route's own tests cover what
    its helpers decide)."""
    clauses = kimik3_spec.route_clauses()
    assert set(clauses) == {kimik3_spec.A8W4, kimik3_spec.TOPK, kimik3_spec.EXPERTS}
    assert all(callable(check) for check in clauses.values())


def test_kimi_k3_s_moe_clause_check_names_nothing_for_a_moe_meeting_every_clause(kimik3_spec, moe_stand_ins):
    assert kimik3_spec.moe_unmet(kimi_k3_moe()) == []


@pytest.mark.parametrize("changes, named", _UNMET, ids=[named for _, named in _UNMET])
def test_kimi_k3_s_moe_clause_check_names_the_clause_a_moe_does_not_meet(
    kimik3_spec, moe_stand_ins, changes, named
):
    """SGLang 1.0.0's MoE on gfx950 has _front_fp32 set where 0.5.22's had not: the clause that stopped
    --enable-amd-monokernel there is named in the error, and nothing else is."""
    assert kimik3_spec.moe_unmet(kimi_k3_moe(**changes)) == [named]


@pytest.mark.parametrize(
    "field, value, named",
    [
        ("ar_fusion", True, "no K3 all-reduce fusion"),
        ("ep_size", 2, "expert parallelism of 1"),
        ("a8w4", False, "a8w4's gate-up-interleaved weights"),
        ("topk_falls_back", True, "sigmoid routing with a bias over one group"),
        ("experts_fall_back", True, "SiTU experts on aiter's fused_moe over MXFP4"),
    ],
)
def test_kimi_k3_s_moe_clause_check_names_the_clauses_that_read_sglang_or_the_route(
    kimik3_spec, moe_stand_ins, field, value, named
):
    setattr(moe_stand_ins, field, value)
    assert kimik3_spec.moe_unmet(kimi_k3_moe()) == [named]


def test_kimi_k3_s_moe_clause_check_names_the_clauses_a_layer_without_shared_experts_cannot_answer(
    kimik3_spec, moe_stand_ins
):
    moe = kimi_k3_moe()
    del moe.shared_experts
    unmet = kimik3_spec.moe_unmet(moe)
    assert [clause.split(" (not readable: AttributeError(")[0] for clause in unmet] == [
        "the front's sizes (shared gate-up, experts, latent)",
        "SituAndMul on the shared experts",
        "SiTU 4 / 25 on the shared experts",
        "the shared down projection in the front's dtype",
    ]
    assert all(" (not readable: AttributeError(" in clause for clause in unmet)


def test_kimi_k3_s_moe_clause_check_names_a_clause_whose_sglang_module_is_missing(
    monkeypatch, kimik3_spec, moe_stand_ins
):
    """An SGLang without the module a clause reads: the clause is named, the check does not raise."""
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", None)
    (unmet,) = kimik3_spec.moe_unmet(kimi_k3_moe())
    assert unmet.startswith("expert parallelism of 1 (not readable: ModuleNotFoundError(")
    (reason,) = kimik3_spec.layer_reasons(3, kimi_k3_moe_layer(kimi_k3_moe()))
    assert reason.endswith(unmet)


def test_kimi_k3_s_moe_clause_check_names_a_field_sglang_s_layer_lacks(kimik3_spec, moe_stand_ins):
    moe = kimi_k3_moe()
    del moe.moe_hidden_size
    (unmet,) = kimik3_spec.moe_unmet(moe)
    assert unmet.startswith(
        "the front's sizes (shared gate-up, experts, latent) (not readable: AttributeError("
    )


def kimi_k3_moe_layer(moe):
    """A Kimi-K3 layer stand-in that meets everything ``layer_reasons`` asks of the layer but its MoE."""
    import torch

    from aklr.plugins.sglang.monokernels import kimik3

    hidden, core = (
        kimik3.HF_CONFIG["hidden_size"],
        kimik3.HF_CONFIG["num_attention_heads"] * kimik3.HF_CONFIG["v_head_dim"] // 8,
    )
    o_proj = SimpleNamespace(
        quant_method=type("UnquantizedLinearMethod", (), {})(),
        weight=torch.zeros(hidden, core, dtype=torch.bfloat16),
        bias=None,
        reduce_results=False,
    )
    return SimpleNamespace(
        self_attn=SimpleNamespace(o_proj=o_proj),
        use_attn_residuals=True,
        _ffn_writes_stream=True,
        all_reduce_fusion=False,
        _sp_moe=False,
        mlp=moe,
    )


def test_kimi_k3_s_layer_takes_the_moe_front_sglang_1_0_0_runs_in_fp32(kimik3_spec, moe_stand_ins):
    """On gfx950 with AITER SGLang 1.0.0 sets ``_front_fp32``: the launch computes its own front (the router's logits
    in fp32, as that front gives them), so the layer is let through, and the shared route's own check
    (api.latent_moe_falls_back, which says no to it) is not asked."""

    def not_asked(moe):
        raise AssertionError("the spec's gate is its own clauses")

    moe_stand_ins.route.latent_moe_falls_back = not_asked
    assert kimik3_spec.layer_reasons(3, kimi_k3_moe_layer(kimi_k3_moe(_front_fp32=True))) == []
    assert kimik3_spec.moe_unmet(kimi_k3_moe(_front_fp32=True)) == [kimik3_spec.FRONT_FP32]


_GATING = [(changes, named) for changes, named in _UNMET if named != "a bf16 front (_front_fp32 is set)"]


@pytest.mark.parametrize("fp32_front", [False, True], ids=["bf16 front", "fp32 front"])
@pytest.mark.parametrize("changes, named", _GATING, ids=[named for _, named in _GATING])
def test_kimi_k3_s_layer_still_says_no_to_every_other_clause_of_the_moe(
    kimik3_spec, moe_stand_ins, changes, named, fp32_front
):
    moe = kimi_k3_moe(_front_fp32=fp32_front, **changes)
    (reason,) = kimik3_spec.layer_reasons(3, kimi_k3_moe_layer(moe))
    assert reason.startswith("layer 3: needs the MoE as kimik3_post_attn takes it (the fused front, ")
    assert reason.endswith(f"it does not hold: {named}")


def test_kimi_k3_s_layer_reasons_name_every_clause_that_does_not_hold_but_the_fp32_front(
    kimik3_spec, moe_stand_ins
):
    moe = kimi_k3_moe(_front_fp32=True, num_shared_experts=None, routed_expert_norm=None)
    moe_stand_ins.ep_size = 2
    (reason,) = kimik3_spec.layer_reasons(3, kimi_k3_moe_layer(moe))
    assert reason.endswith("it does not hold: expert parallelism of 1, shared experts, a routed expert norm")
    assert "_front_fp32" not in reason


@pytest.mark.parametrize(
    "states", [{"ar_fusion": True}, {"a8w4": False}, {"topk_falls_back": True}, {"experts_fall_back": True}]
)
def test_kimi_k3_s_layer_still_says_no_where_the_route_or_sglang_do(kimik3_spec, moe_stand_ins, states):
    for field, value in states.items():
        setattr(moe_stand_ins, field, value)
    assert kimik3_spec.layer_reasons(3, kimi_k3_moe_layer(kimi_k3_moe(_front_fp32=True)))
