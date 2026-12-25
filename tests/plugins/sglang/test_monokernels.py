# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""register_specs(): the specs tested on the installed SGLang, unless SGLang loads sgl-amd-mono, which
registers the same backend; Kimi-K3.1's spec beside Kimi-K3's; and the check of kimik3_kda_front, Kimi-K3's KDA
launch."""

import importlib
import importlib.metadata
import json
import pathlib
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


def kimi_k3_kda_layer(merged_in_proj, merged_sizes=None, bfa_rows=144):
    """A Kimi-K3 KDA decoder layer stand-in at TP8 (12 heads a rank): the tensors kimik3_kda_front reads, in bf16;
    ``merged_in_proj`` is whether SGLang 1.0.0 on gfx950 merged its in-projections into one weight."""
    import torch

    def weight(*shape):
        return SimpleNamespace(weight=torch.zeros(shape, dtype=torch.bfloat16))

    heads, width = 12, 128
    qkvg_rows = 4 * heads * width
    merged = (
        SimpleNamespace(weight=torch.zeros(qkvg_rows + bfa_rows, 8, dtype=torch.bfloat16))
        if merged_in_proj
        else None
    )
    if merged_in_proj and merged_sizes is None:
        merged_sizes = [3 * heads * width, heads * width, width, heads, bfa_rows - width - heads]
    attn = SimpleNamespace(
        qkv_conv1d=weight(3 * heads * width, 1, 4),
        fused_qkvg_proj=SimpleNamespace(
            weight=merged.weight[:qkvg_rows]
            if merged is not None
            else torch.zeros(qkvg_rows, 8, dtype=torch.bfloat16)
        ),
        _bfa_w=merged.weight[qkvg_rows:]
        if merged is not None
        else torch.zeros(bfa_rows, 8, dtype=torch.bfloat16),
        _qkvgbfa_layer=merged,
        _qkvgbfa_sizes=merged_sizes,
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


def test_kimi_k3_s_kda_launch_reads_a_merged_in_projection_as_zero_copy_views(kimik3_spec):
    """SGLang 1.0.0 on gfx950 merges a KDA layer's [q, k, v, g | f_a | b | pad] in-projections into one
    contiguous bf16 weight (``_qkvgbfa_layer``) whose zero-padded tail matches kimik3_kda_front's two inputs:
    a matching merged layer exposes zero-copy views, an unmerged layer passes through, and a mismatched layout
    gets None."""
    merged_layer = kimi_k3_kda_layer(merged_in_proj=True)
    args = kimik3_spec.front_call_args(merged_layer)
    assert args is not None and args["a_log"].numel() == 12 and args["lower_bound"] == -5.0
    assert args["qkvg_weight"].shape == (6144, 8) and args["bfa_weight"].shape == (144, 8)
    assert args["qkvg_weight"].data_ptr() == merged_layer.self_attn.fused_qkvg_proj.weight.data_ptr()
    assert (
        args["bfa_weight"].data_ptr()
        == merged_layer.self_attn.fused_qkvg_proj.weight.data_ptr() + 6144 * 8 * 2
    )

    # mismatched split sizes or pad rows are rejected
    assert kimik3_spec.front_call_args(kimi_k3_kda_layer(merged_in_proj=True, bfa_rows=136)) is None
    assert (
        kimik3_spec.front_call_args(
            kimi_k3_kda_layer(merged_in_proj=True, merged_sizes=[4608, 1536, 128, 12, 0])
        )
        is None
    )

    unmerged_args = kimik3_spec.front_call_args(kimi_k3_kda_layer(merged_in_proj=False, bfa_rows=136))
    assert unmerged_args is not None and unmerged_args["a_log"].numel() == 12


class OwnLinearMethod:
    """Stands for SGLang's UnquantizedLinearMethod: the class its DCP decode tests o_proj's quant method against,
    with the two calls it makes on it."""

    def __init__(self):
        self.tag = object()

    def apply(self, layer, x, bias=None):
        return "own", x

    def apply_into(self, layer, x, out):
        return out


class OtherLinearMethod:
    """A quantized o_proj's method: not the class SGLang projects first for."""

    def apply(self, layer, x, bias=None):
        return "own", x


def project_before_merge(o_proj):
    """The part of SGLang 1.0.0's DeepseekV2AttentionMLA._dcp_project_before_merge that reads o_proj:
    isinstance(self.o_proj.quant_method, UnquantizedLinearMethod). True: every head's partial is projected before
    the DCP exchange (v_head_dim columns); False: the kv_lora_rank latent is exchanged."""
    return isinstance(o_proj.quant_method, OwnLinearMethod)


@pytest.mark.parametrize("own_class", [OwnLinearMethod, OtherLinearMethod])
def test_kimi_k3_s_handed_over_o_proj_reads_to_sglang_as_it_did(kimik3_spec, own_class):
    """The launches take o_proj's input through its quant method's apply; SGLang's DCP decode must still read the
    layer's own method there, or it exchanges the latent instead of every head's projected partial."""
    import torch

    own = own_class()
    o_proj = SimpleNamespace(quant_method=own)
    before = project_before_merge(o_proj)
    stand_in = torch.zeros(8, 4)
    hand = kimik3_spec.HandOver(own, {8: stand_in})
    o_proj.quant_method = hand.quant_method()

    method = o_proj.quant_method
    assert project_before_merge(o_proj) == before
    assert method is not own and type(method) is own_class and vars(own).get("apply") is None
    assert hasattr(method, "apply_into") == hasattr(own, "apply_into")
    x = torch.ones(8, 4)
    assert method.apply(o_proj, x) == ("own", x)
    hand.armed = True
    assert method.apply(o_proj, x) is stand_in and hand.core is x


def test_kimi_k3_1_s_spec_takes_dflash_verify_steps_of_one_or_two_requests_with_kv_offload(kimik3_spec):
    """Kimi-K3.1's daily recipe verifies 5-token DFLASH chains on the dsa backend SGLang picks for its DSA layers and
    offloads KV to the host: its spec routes the 5- and 10-row steps of that, and the 8-row step of one request at block
    8 (InferenceX's concurrency-1 agentic cell), while Kimi-K3's stays on DSpark's 8- and 16-row ones on aiter without
    KV offload."""
    k31, k3 = kimik3_spec.SPEC_K31, kimik3_spec.SPEC
    assert k31.name == "kimik31_aklr" and k31.devices["gfx950"].widths == (5, 8, 10)
    assert k31.requires.server_args["speculative_algorithm"] == frozenset({"DFLASH"})
    assert k31.requires.attention_backends == frozenset({"dsa"})
    assert k31.features == {"speculative", "context parallel", "KV offload"}
    assert k3.devices["gfx950"].widths == (8, 16)
    assert k3.requires.server_args["speculative_algorithm"] == frozenset({"DSPARK"})
    assert k3.requires.attention_backends == frozenset({"aiter"})
    assert k3.features == {"speculative", "context parallel"}


def test_every_width_of_kimi_k3_1_s_spec_has_a_layer_launch_point(kimik3_spec):
    """A routed step runs every covered layer, so a width is served only where each layer variant has a
    kimik3_post_attn point at that many rows."""
    schemas = pathlib.Path(kimik3_spec.__file__).parent / "impls" / "flydsl"
    points = {}
    for path in schemas.glob("kimik3_post_attn_*/*.json"):
        schema = json.loads(path.read_text())
        variant = (schema["attrs"]["n_blocks"], schema["attrs"]["new_block"])
        for workload in schema["workloads"]:
            points.setdefault(workload["axes"]["n_tokens"], set()).add(variant)
    for rows in kimik3_spec.SPEC_K31.devices["gfx950"].widths:
        assert points.get(rows, set()) >= set(kimik3_spec.VARIANTS), rows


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


def _make_width_layer(layer_idx, n_blocks, new_block, is_mla, events):
    import torch

    hidden, core = 7168, 1536

    class OwnQM:
        def apply(self, layer, x, bias=None):
            events.append((layer_idx, "own_o_proj_qm"))
            return torch.full((x.shape[0], hidden), float(layer_idx), dtype=torch.bfloat16)

    def o_proj_call(self_proj, core_in):
        events.append((layer_idx, "o_proj_call"))
        return (self_proj.quant_method.apply(self_proj, core_in), None)

    o_proj_obj = type("OProj", (), {"__call__": o_proj_call})()
    o_proj_obj.quant_method = OwnQM()
    o_proj_obj.weight = torch.zeros(hidden, core, dtype=torch.bfloat16)
    o_proj_obj.bias = None
    o_proj_obj.reduce_results = False

    if is_mla:
        attn = SimpleNamespace(
            o_proj=o_proj_obj,
            dcp_size=8,
            fused_qkv_a_proj_with_mqa=SimpleNamespace(weight=torch.zeros(1, 1, dtype=torch.bfloat16)),
            q_b_proj=SimpleNamespace(weight=torch.zeros(1, 1, dtype=torch.bfloat16)),
            g_proj=SimpleNamespace(weight=torch.zeros(1, 1, dtype=torch.bfloat16)),
            w_kc=torch.zeros(1, 2, 3, dtype=torch.bfloat16),
            q_a_layernorm=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16)),
            kv_a_layernorm=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16)),
            rotary_emb=None,
            forward_absorb_rocm_core=lambda *a, **kw: (
                events.append((layer_idx, "mla_core", o_proj_obj.quant_method.apply.__self__.armed)),
                o_proj_obj(torch.zeros(a[3].shape[0], core, dtype=torch.bfloat16))[0],
            )[1],
        )
    else:
        attn = SimpleNamespace(
            o_proj=o_proj_obj,
            qkv_conv1d=SimpleNamespace(weight=torch.zeros(3 * 12 * 128, 1, 4, dtype=torch.bfloat16)),
            fused_qkvg_proj=SimpleNamespace(weight=torch.zeros(4 * 12 * 128, 8, dtype=torch.bfloat16)),
            _bfa_w=torch.zeros(144, 8, dtype=torch.bfloat16),
            _qkvgbfa_layer=None,
            use_full_rank_gate=True,
            attn=SimpleNamespace(
                bias=None,
                lower_bound=-5.0,
                num_q_heads=12,
                num_k_heads=12,
                num_v_heads=12,
                head_q_dim=128,
                head_k_dim=128,
                head_v_dim=128,
                conv_weights=torch.zeros(3 * 12 * 128, 4, dtype=torch.bfloat16),
                layer_id=layer_idx,
            ),
            f_b_proj=SimpleNamespace(weight=torch.zeros(12 * 128, 128, dtype=torch.bfloat16)),
            A_log=torch.zeros(12, 1, 1),
            dt_bias=torch.zeros(12 * 128),
            o_norm=SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16)),
        )

    def own_forward(self, positions, hidden_states, forward_batch, zero_allocator, capture_gathered=None):
        events.append((layer_idx, "own_forward"))
        return torch.full_like(hidden_states, 9.0)

    def boundary(tag):
        return SimpleNamespace(
            prepare=lambda x, fb, capture_gathered=None: (events.append((layer_idx, f"{tag}.prepare")), x)[1],
            finish=lambda x, fb: (events.append((layer_idx, f"{tag}.finish")), x)[1],
            outputs_on_cp_shards=lambda fb: False,
        )

    mlp = SimpleNamespace(
        routed_experts=SimpleNamespace(),
        _front_w=torch.zeros(1, 1, dtype=torch.bfloat16),
        gate=SimpleNamespace(
            weight=torch.zeros(1, 1, dtype=torch.bfloat16),
            e_score_correction_bias=torch.zeros(1),
        ),
        routed_expert_down_proj=SimpleNamespace(weight=torch.zeros(1, 1, dtype=torch.bfloat16)),
        routed_expert_norm=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16)),
        routed_expert_up_proj=SimpleNamespace(weight=torch.zeros(1, 1, dtype=torch.bfloat16)),
        shared_experts=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=torch.zeros(1, 1, dtype=torch.bfloat16)),
            down_proj=SimpleNamespace(weight=torch.zeros(1, 1, dtype=torch.bfloat16)),
        ),
        experts=SimpleNamespace(
            w13_weight=torch.zeros(1, 1),
            w13_weight_scale=torch.zeros(1, 1),
            w2_weight=torch.zeros(1, 1),
            w2_weight_scale=torch.zeros(1, 1),
        ),
        topk=SimpleNamespace(topk_config=SimpleNamespace(top_k=16)),
        _use_mega_moe=False,
    )
    mlp_cls = type(
        "FakeMLP",
        (),
        {
            "__call__": lambda self, x, prefix_sum=None: (
                events.append((layer_idx, "mlp", prefix_sum is not None)),
                x + 1.0,
            )[1]
        },
    )
    mlp_obj = mlp_cls()
    for k, v in mlp.__dict__.items():
        setattr(mlp_obj, k, v)

    def run_self_attn(x, pos, fb, za):
        events.append((layer_idx, "run_self_attn"))
        return o_proj_obj(torch.zeros(x.shape[0], core, dtype=torch.bfloat16))[0]

    layer_cls = type(
        "FakeDecoderLayer",
        (),
        {
            "forward": own_forward,
            "_ffn_writes_stream": True,
            "_sp_moe": False,
            "_kda_dwdp": None,
            "_run_self_attn": staticmethod(run_self_attn),
        },
    )
    layer = layer_cls()
    layer.layer_idx = layer_idx
    layer.self_attn = attn
    layer.mlp = mlp_obj
    layer.self_attention_res_proj = SimpleNamespace(weight=torch.zeros(1, hidden, dtype=torch.bfloat16))
    layer.self_attention_res_norm = SimpleNamespace(weight=torch.zeros(hidden, dtype=torch.bfloat16))
    layer.input_layernorm = SimpleNamespace(
        weight=torch.zeros(hidden, dtype=torch.bfloat16), variance_epsilon=1e-5
    )
    layer.mlp_res_proj = SimpleNamespace(weight=torch.zeros(1, hidden, dtype=torch.bfloat16))
    layer.mlp_res_norm = SimpleNamespace(
        weight=torch.zeros(hidden, dtype=torch.bfloat16), variance_epsilon=1e-5
    )
    layer.post_attention_layernorm = SimpleNamespace(
        weight=torch.zeros(hidden, dtype=torch.bfloat16), variance_epsilon=1e-5
    )
    layer.prev_valid_blocks = n_blocks
    layer.is_block_write_layer = new_block
    layer.use_attn_residuals = True
    layer.all_reduce_fusion = False
    layer.attn_boundary = boundary("attn_boundary")
    layer.ffn_boundary = boundary("ffn_boundary")
    return layer


def _install_width_runtime(monkeypatch, kimik3_spec, events, stream_holder):
    import torch

    from aklr.core.runtime.dispatch import FallbackReason

    rt_ctx = ModuleType("sglang.srt.runtime_context")
    rt_ctx.get_parallel = lambda: SimpleNamespace(
        tp_size=8, tp_group=SimpleNamespace(world_size=8, cpu_group=None)
    )
    # the build readies every launch on every rank before it runs one: eight ranks alike, and a kernel module
    # that the fake ops below serve
    import torch.distributed as dist

    monkeypatch.setattr(
        dist, "all_gather_object", lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out))
    )
    kernel = ModuleType("fake_k3_kernel")
    kernel.prepare, kernel.connect = lambda **call: None, lambda device, tp_size, offers: None
    monkeypatch.setitem(sys.modules, kernel.__name__, kernel)
    res_mod = ModuleType("sglang.srt.layers.layer_boundary.residual")
    res_mod.batch = SimpleNamespace(
        stream_of=lambda fb: stream_holder["s"],
        written_residual=lambda fb: stream_holder["s"].residual,
        set_written=lambda val, fb: (setattr(stream_holder["s"], "residual", val), val)[1],
    )
    lb_mod = ModuleType("sglang.srt.layers.layer_boundary")
    lb_mod.residual = res_mod
    fmha_mod = ModuleType("sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha")
    fmha_mod.resolve_attn_backend = lambda fb: SimpleNamespace(
        forward_metadata=SimpleNamespace(cprr_kernel_heads=128)
    )
    k3_api = ModuleType("aklr.plugins.sglang.models.kimi_k3.api")
    k3_api.hand_mla_front = lambda attn, q_packed, gate: events.append(("hand_mla_front", q_packed.shape[0]))
    for mod_name, mod in (
        ("sglang.srt.runtime_context", rt_ctx),
        ("sglang.srt.layers.layer_boundary", lb_mod),
        ("sglang.srt.layers.layer_boundary.residual", res_mod),
        ("sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha", fmha_mod),
        ("aklr.plugins.sglang.models.kimi_k3.api", k3_api),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)
    monkeypatch.setattr(kimik3_spec, "mla_step_reason", lambda attn, fb: None)
    monkeypatch.setattr(kimik3_spec, "front_step_reason", lambda layer, fb, rows: None)
    monkeypatch.setattr(
        kimik3_spec,
        "front_state",
        lambda layer, reqs: {
            "conv_state": torch.zeros(2, 3, 3 * 12 * 128, dtype=torch.bfloat16),
            "cache_indices": torch.zeros(reqs, dtype=torch.int32),
            "conv_window": torch.zeros(2, 8, 3, 3 * 12 * 128, dtype=torch.bfloat16),
            "window_indices": torch.zeros(reqs, dtype=torch.int32),
            "ssm_state": torch.zeros(2, 12, 128, 128, dtype=torch.float32),
            "ring_v": torch.zeros(2, 12, 16, 128, dtype=torch.bfloat16),
            "ring_k": torch.zeros(2, 12, 16, 128, dtype=torch.bfloat16),
            "ring_g": torch.zeros(2, 12, 16, 128, dtype=torch.float32),
            "ring_beta": torch.zeros(2, 12, 16, dtype=torch.float32),
        },
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    return FallbackReason


def test_post_attn_unqualified_at_16_keeps_mla_front_and_no_blocks_post_attn(monkeypatch, kimik3_spec):
    """A contract failing qualification at one width and variant drops only that (contract, width, variant),
    not the whole width: at 16 rows with blocks1 post_attn unqualified, kimik3_mla_front still runs at 16 rows
    (falling back to SGLang's o_proj and MLP) and no-blocks post_attn still runs."""
    import torch

    events = []
    stream_holder = {"s": SimpleNamespace(pending=None, residual=None)}
    FallbackReason = _install_width_runtime(monkeypatch, kimik3_spec, events, stream_holder)

    class FakeOp:
        serving = staticmethod(lambda **call: SimpleNamespace(misc={"module_name": "fake_k3_kernel"}))

        def __init__(self, name, fb, call):
            self.name, self.fb, self.call = name, fb, call

        def fallback_reason(self, **kw):
            return self.fb(**kw)

        def __call__(self, **kw):
            return self.call(**kw)

    def post_fb(**kw):
        rows = kw["core"].shape[0]
        if rows == 16 and kw["n_blocks"] >= 2:
            return FallbackReason.NOT_QUALIFIED
        return None

    def post_call(**kw):
        events.append(("post_attn", kw["core"].shape[0], kw["n_blocks"]))
        return kw["out"]

    def mla_call(**kw):
        rows = kw["prefix"].shape[0]
        events.append(("mla_front", rows, kw["n_blocks"]))
        return (kw["q_packed"], kw["k_nope8"], kw["k_pe8"], kw["gate"])

    def front_call(**kw):
        events.append(("kda_front", kw["prefix"].shape[0], kw["n_blocks"]))
        return kw["core"]

    kimik3_api = importlib.import_module("aklr.plugins.sglang.monokernels.kimik3.api")
    monkeypatch.setattr(kimik3_api, "kimik3_post_attn", FakeOp("post", post_fb, post_call))
    monkeypatch.setattr(kimik3_api, "kimik3_mla_front", FakeOp("mla", lambda **kw: None, mla_call))
    monkeypatch.setattr(
        kimik3_api,
        "kimik3_kda_front",
        FakeOp("kda", lambda **kw: FallbackReason.NO_WORKLOAD, front_call),
    )

    layers = [
        _make_width_layer(0, 1, False, is_mla=False, events=events),  # KDA, 1 bank row (post served at 16)
        _make_width_layer(
            1, 2, False, is_mla=False, events=events
        ),  # KDA, 2 bank rows (post NOT served at 16)
        _make_width_layer(
            2, 2, False, is_mla=True, events=events
        ),  # MLA, 2 bank rows (post NOT served, mla served at 16)
        _make_width_layer(3, 1, False, is_mla=True, events=events),  # MLA, 1 bank row (both served at 16)
    ]
    bank = SimpleNamespace(
        num_valid_blocks=1,
        block_residual=torch.zeros(16, 8, 7168, dtype=torch.bfloat16),
        _count_write=lambda val: None,
    )
    bank.require = lambda: bank
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=layers, attn_bank=bank))
    )
    ctx = SimpleNamespace(widths=(8, 16))
    built = kimik3_spec.SPEC.build(model, None, ctx)
    assert built.served == frozenset({8, 16})

    fb = SimpleNamespace(spec_info=SimpleNamespace(draft_token_num=8))
    x = torch.zeros(16, 7168, dtype=torch.bfloat16)
    events.clear()
    built.rows = 16

    # Layer 0: KDA, n_blocks=1 -> post_attn IS served at (16, 1, False)
    bank.num_valid_blocks = 1
    stream_holder["s"].residual = x
    layers[0].forward(None, x, fb, None)
    assert ("post_attn", 16, 1) in events
    assert (0, "own_forward") not in events

    # Layer 1: KDA, n_blocks=2 -> neither kda_front nor post_attn served -> own_forward
    events.clear()
    bank.num_valid_blocks = 2
    stream_holder["s"].residual = x
    layers[1].forward(None, x, fb, None)
    assert events == [(1, "own_forward")]

    # Layer 2: MLA, n_blocks=2 -> mla_front served, post_attn NOT served -> real o_proj + SGLang MLP tail
    events.clear()
    bank.num_valid_blocks = 2
    stream_holder["s"].residual = x
    out2 = layers[2].forward(None, x, fb, None)
    assert ("mla_front", 16, 2) in events
    assert (2, "mla_core", False) in events
    assert (2, "own_o_proj_qm") in events
    assert (2, "attn_boundary.finish") in events
    assert (2, "ffn_boundary.prepare") in events
    assert (2, "mlp", True) in events
    assert (2, "ffn_boundary.finish") in events
    assert not any(e[0] == "post_attn" for e in events)
    assert out2.shape == x.shape

    # Layer 3: MLA, n_blocks=1 -> both mla_front and post_attn served -> hand_over=True
    events.clear()
    bank.num_valid_blocks = 1
    stream_holder["s"].residual = x
    layers[3].forward(None, x, fb, None)
    assert ("mla_front", 16, 1) in events
    assert (3, "mla_core", True) in events
    assert ("post_attn", 16, 1) in events
    assert (3, "own_o_proj_qm") not in events


def test_kda_front_served_without_post_attn_runs_o_proj_and_sglang_tail(monkeypatch, kimik3_spec):
    """When kimik3_kda_front is served at a width/variant where kimik3_post_attn is not, the layer runs
    kimik3_kda_front, SGLang's o_proj, and the SGLang boundary/MLP tail."""
    import torch

    events = []
    stream_holder = {"s": SimpleNamespace(pending=None, residual=None)}
    FallbackReason = _install_width_runtime(monkeypatch, kimik3_spec, events, stream_holder)

    class FakeOp:
        serving = staticmethod(lambda **call: SimpleNamespace(misc={"module_name": "fake_k3_kernel"}))

        def __init__(self, fb, call):
            self.fb, self.call = fb, call

        def fallback_reason(self, **kw):
            return self.fb(**kw)

        def __call__(self, **kw):
            return self.call(**kw)

    kimik3_api = importlib.import_module("aklr.plugins.sglang.monokernels.kimik3.api")
    monkeypatch.setattr(
        kimik3_api,
        "kimik3_post_attn",
        FakeOp(lambda **kw: FallbackReason.NOT_QUALIFIED, lambda **kw: kw["out"]),
    )
    monkeypatch.setattr(
        kimik3_api,
        "kimik3_kda_front",
        FakeOp(
            lambda **kw: None,
            lambda **kw: (events.append(("kda_front", kw["prefix"].shape[0])), kw["core"])[1],
        ),
    )
    monkeypatch.setattr(
        kimik3_api,
        "kimik3_mla_front",
        FakeOp(lambda **kw: FallbackReason.NO_WORKLOAD, lambda **kw: None),
    )
    layer = _make_width_layer(0, 2, False, is_mla=False, events=events)
    bank = SimpleNamespace(
        num_valid_blocks=2,
        block_residual=torch.zeros(16, 8, 7168, dtype=torch.bfloat16),
        _count_write=lambda val: None,
    )
    bank.require = lambda: bank
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=[layer], attn_bank=bank))
    )
    built = kimik3_spec.SPEC.build(model, None, SimpleNamespace(widths=(8, 16)))
    assert built.served == frozenset({8, 16})
    events.clear()
    built.rows = 16
    x = torch.zeros(16, 7168, dtype=torch.bfloat16)
    stream_holder["s"].residual = x
    out = layer.forward(None, x, SimpleNamespace(spec_info=SimpleNamespace(draft_token_num=8)), None)
    assert events == [
        ("kda_front", 16),
        (0, "o_proj_call"),
        (0, "own_o_proj_qm"),
        (0, "attn_boundary.finish"),
        (0, "ffn_boundary.prepare"),
        (0, "mlp", True),
        (0, "ffn_boundary.finish"),
    ]
    assert out.shape == x.shape


def test_model_disable_reasons_allows_mla_or_kda_front_when_post_attn_unserved(monkeypatch, kimik3_spec):
    """After load, the spec stays enabled when any covered contract serves a width; it disables only when
    none of post_attn, kda_front or mla_front serves any width."""
    import torch

    events = []
    FallbackReason = _install_width_runtime(
        monkeypatch, kimik3_spec, events, {"s": SimpleNamespace(pending=None, residual=None)}
    )

    class FakeOp:
        def __init__(self, reason):
            self._reason = reason

        def fallback_reason(self, **kw):
            return self._reason

    monkeypatch.setattr(kimik3_spec, "layer_reasons", lambda i, layer: [])
    layer = _make_width_layer(3, 1, False, is_mla=True, events=events)
    bank = SimpleNamespace(block_residual=torch.zeros(16, 8, 7168, dtype=torch.bfloat16))
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=[layer], attn_bank=bank))
    )

    # post_attn unserved everywhere, mla_front served -> stays enabled
    kimik3_api = importlib.import_module("aklr.plugins.sglang.monokernels.kimik3.api")
    monkeypatch.setattr(kimik3_api, "kimik3_post_attn", FakeOp(FallbackReason.NOT_QUALIFIED))
    monkeypatch.setattr(kimik3_api, "kimik3_kda_front", FakeOp(FallbackReason.NO_WORKLOAD))
    monkeypatch.setattr(kimik3_api, "kimik3_mla_front", FakeOp(None))
    assert kimik3_spec.SPEC.model_disable_reasons(model, None, {}) == []

    # all three unserved -> disables
    monkeypatch.setattr(kimik3_api, "kimik3_mla_front", FakeOp(FallbackReason.NOT_QUALIFIED))
    reasons = kimik3_spec.SPEC.model_disable_reasons(model, None, {})
    assert reasons and "kimik3_post_attn" in reasons[0]


def test_build_says_once_a_width_why_post_attn_is_left_to_sglang_s_tail(monkeypatch, kimik3_spec, caplog):
    """A width built on the fronts alone logs what kimik3_post_attn does not serve there and why; a width it serves
    logs nothing, and neither line reads as a fall back of a running step."""
    import torch

    events = []
    FallbackReason = _install_width_runtime(
        monkeypatch, kimik3_spec, events, {"s": SimpleNamespace(pending=None, residual=None)}
    )

    class FakeOp:
        serving = staticmethod(lambda **call: SimpleNamespace(misc={"module_name": "fake_k3_kernel"}))

        def __init__(self, fb):
            self.fb = fb

        def fallback_reason(self, **kw):
            return self.fb(**kw)

        def __call__(self, **kw):
            return kw.get("out")

    kimik3_api = importlib.import_module("aklr.plugins.sglang.monokernels.kimik3.api")
    narrow = lambda **kw: None if kw["core"].shape[0] == 8 else FallbackReason.NOT_QUALIFIED  # noqa: E731
    monkeypatch.setattr(kimik3_api, "kimik3_post_attn", FakeOp(narrow))
    monkeypatch.setattr(kimik3_api, "kimik3_kda_front", FakeOp(lambda **kw: FallbackReason.NO_WORKLOAD))
    monkeypatch.setattr(kimik3_api, "kimik3_mla_front", FakeOp(lambda **kw: None))
    layer = _make_width_layer(0, 1, False, is_mla=True, events=events)  # its index is its place in layers
    bank = SimpleNamespace(block_residual=torch.zeros(16, 8, 7168, dtype=torch.bfloat16))
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=[layer], attn_bank=bank))
    )

    with caplog.at_level("WARNING"):
        built = kimik3_spec.SPEC.build(model, None, SimpleNamespace(widths=(8, 16)))

    assert built.served == frozenset({8, 16})
    said = [r.getMessage() for r in caplog.records if "does not serve" in r.getMessage()]
    assert said == [
        "Kimi-K3 monokernel: kimik3_post_attn does not serve 1 of 1 layer variants at 16 rows (first: 1 bank rows: "
        f"{FallbackReason.NOT_QUALIFIED.value}); those layers end their 16-row steps in SGLang's tail"
    ]
    assert "fell back" not in said[0] and "layer to SGLang" not in said[0]


@pytest.mark.parametrize(
    "bad_kind",
    [None, "sizes_none", "sizes_mismatch", "wrong_dtype", "non_contig", "unpadded_rows"],
)
def test_front_call_args_reads_merged_qkvgbfa_zero_copy_views(kimik3_spec, bad_kind):
    """SGLang 1.0.0's zero-padded [q,k,v,g | f_a | b | pad] merged weight maps zero-copy onto
    kimik3_kda_front's qkvg_weight and bfa_weight views, and malformed layouts return None."""
    import torch

    heads, width, dim = 12, 128, 16
    qkvg_rows = 4 * heads * width
    fa_rows, b_rows, pad_rows = width, heads, 4
    expected_sizes = [3 * heads * width, heads * width, width, heads, pad_rows]

    qkvg_ref = torch.randn(qkvg_rows, dim, dtype=torch.bfloat16)
    fa_ref = torch.randn(fa_rows, dim, dtype=torch.bfloat16)
    b_ref = torch.randn(b_rows, dim, dtype=torch.bfloat16)
    pad_ref = torch.zeros(pad_rows, dim, dtype=torch.bfloat16)
    merged = torch.cat([qkvg_ref, fa_ref, b_ref, pad_ref], dim=0).contiguous()
    sizes = list(expected_sizes)

    if bad_kind == "sizes_none":
        sizes = None
    elif bad_kind == "sizes_mismatch":
        sizes = [3 * heads * width, heads * width, width, heads, 0]
    elif bad_kind == "wrong_dtype":
        merged = merged.float()
    elif bad_kind == "non_contig":
        merged = merged.t().contiguous().t()
    elif bad_kind == "unpadded_rows":
        merged = merged[:-pad_rows].contiguous()

    layer = _make_width_layer(0, 2, False, is_mla=False, events=[])
    layer.self_attn = SimpleNamespace(
        **{
            **vars(layer.self_attn),
            "_qkvgbfa_layer": SimpleNamespace(weight=merged),
            "_qkvgbfa_sizes": sizes,
        }
    )
    got = kimik3_spec.front_call_args(layer)

    if bad_kind is not None:
        assert got is None
        return

    assert got is not None
    assert got["qkvg_weight"].data_ptr() == merged.data_ptr()
    assert got["bfa_weight"].untyped_storage().data_ptr() == merged.untyped_storage().data_ptr()
    assert got["bfa_weight"].data_ptr() == merged[qkvg_rows:].data_ptr()
    assert torch.equal(got["qkvg_weight"], qkvg_ref)
    assert torch.equal(got["bfa_weight"], torch.cat([fa_ref, b_ref, pad_ref], dim=0))


@pytest.mark.parametrize(
    ("spec_attr", "widths", "want_steps"),
    [("SPEC", (8, 16), 8), ("SPEC_K31", (5, 10), 5)],
)
def test_front_served_and_build_use_per_request_verify_steps_with_merged_inproj(
    monkeypatch, kimik3_spec, spec_attr, widths, want_steps
):
    """With SGLang 1.0.0's merged _qkvgbfa_layer, kimik3_kda_front is probed and warmed with
    steps=widths[0] (K3: 8 -> 2x8 at width 16; K3.1: 5 -> 2x5 at width 10) and dispatches even if
    post_attn fails."""
    import torch

    events = []
    stream_holder = {"s": SimpleNamespace(pending=None, residual=None)}
    FallbackReason = _install_width_runtime(monkeypatch, kimik3_spec, events, stream_holder)
    seen_steps = []

    class FakeOp:
        serving = staticmethod(lambda **call: SimpleNamespace(misc={"module_name": "fake_k3_kernel"}))

        def __init__(self, fb, call):
            self.fb, self.call = fb, call

        def fallback_reason(self, **kw):
            return self.fb(**kw)

        def __call__(self, **kw):
            return self.call(**kw)

    def front_fb(**kw):
        rows, steps = kw["prefix"].shape[0], kw["conv_window"].shape[1]
        reqs = kw["cache_indices"].shape[0]
        seen_steps.append((rows, steps, reqs))
        if steps != want_steps or reqs != rows // want_steps:
            return FallbackReason.NO_WORKLOAD
        return None

    kimik3_api = importlib.import_module("aklr.plugins.sglang.monokernels.kimik3.api")
    monkeypatch.setattr(
        kimik3_api,
        "kimik3_post_attn",
        FakeOp(lambda **kw: FallbackReason.NOT_QUALIFIED, lambda **kw: kw["out"]),
    )
    monkeypatch.setattr(
        kimik3_api,
        "kimik3_kda_front",
        FakeOp(
            front_fb,
            lambda **kw: (
                events.append(("kda_front", kw["prefix"].shape[0], kw["conv_window"].shape[1])),
                kw["core"],
            )[1],
        ),
    )
    monkeypatch.setattr(
        kimik3_api,
        "kimik3_mla_front",
        FakeOp(lambda **kw: FallbackReason.NO_WORKLOAD, lambda **kw: None),
    )

    wide = widths[1]
    layer = _make_width_layer(0, 2, False, is_mla=False, events=events)
    merged = torch.zeros(4 * 12 * 128 + 144, 16, dtype=torch.bfloat16)
    layer.self_attn = SimpleNamespace(
        **{
            **vars(layer.self_attn),
            "_qkvgbfa_layer": SimpleNamespace(weight=merged),
            "_qkvgbfa_sizes": [3 * 12 * 128, 12 * 128, 128, 12, 4],
        }
    )
    bank = SimpleNamespace(
        num_valid_blocks=2,
        block_residual=torch.zeros(wide, 8, 7168, dtype=torch.bfloat16),
        _count_write=lambda val: None,
    )
    bank.require = lambda: bank
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=[layer], attn_bank=bank))
    )

    built = getattr(kimik3_spec, spec_attr).build(model, None, SimpleNamespace(widths=widths))
    assert (want_steps, want_steps, 1) in seen_steps and (wide, want_steps, 2) in seen_steps
    assert built.served == frozenset(widths)

    events.clear()
    monkeypatch.setattr(
        kimik3_spec,
        "front_state",
        lambda layer, reqs: {
            "conv_state": torch.zeros(2, 3, 3 * 12 * 128, dtype=torch.bfloat16),
            "cache_indices": torch.zeros(reqs, dtype=torch.int32),
            "conv_window": torch.zeros(2, want_steps, 3, 3 * 12 * 128, dtype=torch.bfloat16),
            "window_indices": torch.zeros(reqs, dtype=torch.int32),
            "ssm_state": torch.zeros(2, 12, 128, 128, dtype=torch.float32),
            "ring_v": torch.zeros(2, 12, 2 * want_steps, 128, dtype=torch.bfloat16),
            "ring_k": torch.zeros(2, 12, 2 * want_steps, 128, dtype=torch.bfloat16),
            "ring_g": torch.zeros(2, 12, 2 * want_steps, 128, dtype=torch.float32),
            "ring_beta": torch.zeros(2, 12, 2 * want_steps, dtype=torch.float32),
        },
    )
    built.rows = wide
    x = torch.zeros(wide, 7168, dtype=torch.bfloat16)
    stream_holder["s"].residual = x
    layer.forward(None, x, SimpleNamespace(spec_info=SimpleNamespace(draft_token_num=want_steps)), None)
    assert events[0] == ("kda_front", wide, want_steps)
    assert (0, "o_proj_call") in events
