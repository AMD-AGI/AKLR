# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""register_specs(): the specs tested on the installed SGLang, unless SGLang loads sgl-amd-mono, which
registers the same backend; and the check of kimik3_kda_front, Kimi-K3's KDA launch."""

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


def test_kimi_k3_s_dcp_reduce_weighs_each_rank_by_its_lse_and_drops_a_shard_without_keys():
    """kimik3_dcp_combine's reference at two ranks: each owned head's values are the ranks' partials weighed by
    exp(lse - max), and a NaN or +inf LSE (a shard with no key for the head) weighs nothing."""
    import torch

    from aklr.plugins.sglang.monokernels.kimik3.contract import KIMIK3_DCP_COMBINE

    gen = torch.Generator().manual_seed(0)
    rows, heads, dim = 3, 4, 128
    calls = [
        {
            "partials": torch.randn(rows, heads, dim, generator=gen).bfloat16(),
            "lse": torch.randn(rows, heads, generator=gen),
            "gate": torch.randn(rows, heads // 2 * dim, generator=gen).bfloat16(),
            "base_e": True,
            "gated": False,
            "tp_size": 2,
        }
        for _ in range(2)
    ]
    calls[0]["lse"][1, 2] = float("nan")
    calls[1]["lse"][2, 3] = float("inf")
    reference = KIMIK3_DCP_COMBINE.reference
    out = reference.reference(calls, 1)["out"].float().view(rows, heads // 2, dim)
    lse = torch.stack([c["lse"][:, 2:] for c in calls])
    weights = (lse - lse.amax(0)).exp()
    expected = (
        sum(w[..., None] * c["partials"][:, 2:].float() for w, c in zip(weights, calls))
        / weights.sum(0)[..., None]
    )
    expected[1, 0] = calls[1]["partials"][1, 2].float()
    expected[2, 1] = calls[0]["partials"][2, 3].float()
    torch.testing.assert_close(out, expected.bfloat16().float(), atol=0, rtol=0)
    masked = [dict(c, masked=True, empty=torch.zeros(rows, dtype=torch.bool)) for c in calls]
    # rank 0's row 0 has no key on its shard: its partials there (NaN) and lse are not read
    masked[0]["empty"][0] = True
    masked[0]["partials"] = masked[0]["partials"].clone()
    masked[0]["partials"][0] = float("nan")
    out_masked = reference.reference(masked, 1)["out"].float().view(rows, heads // 2, dim)
    torch.testing.assert_close(out_masked[1:], expected[1:].bfloat16().float(), atol=0, rtol=0)
    torch.testing.assert_close(
        out_masked[0], calls[1]["partials"][0, 2:].float().bfloat16().float(), atol=0, rtol=0
    )
    calls[1]["gated"] = True
    gated = reference.reference(calls, 1)["out"].float()
    torch.testing.assert_close(
        gated,
        (expected.flatten(1).bfloat16() * torch.sigmoid(calls[1]["gate"].float()).bfloat16())
        .bfloat16()
        .float(),
    )


def test_kimi_k3_s_dcp_reduce_routes_are_declared_on_sglang_1_0_0_only():
    """The two routes of kimik3_dcp_combine, around sglang's own calls, on the release they were written for."""
    from aklr.plugins.sglang.monokernels.kimik3 import api

    targets = {
        r.target: r for r in hook.routes() if r.route in (api._dcp_project_partials, api._dcp_a2a_lse_reduce)
    }
    assert sorted(targets) == [
        "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm.dcp_a2a_lse_reduce",
        "sglang.srt.models.kimi_k3.KimiK3MLAAttention._dcp_project_partials",
    ]
    assert all(r.versions == ("1.0.0",) and r.around for r in targets.values())


@pytest.fixture
def dcp(monkeypatch):
    """kimik3_dcp_combine's routes on rank 0 of a DCP group of eight, the default group's ranks in order, a Kimi-K3
    MLA layer of 96 heads with an output gate pending; ``dcp.verdict`` is the op's (None: served) and
    ``dcp.served`` its calls."""
    import torch
    import torch.distributed as dist

    from aklr.core.runtime.dispatch import FallbackReason
    from aklr.plugins.sglang.monokernels.kimik3 import api

    rows, heads, dim, ranks = 8, 96, 128, 8
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: ranks)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(api, "_NOTED", [None, None])
    monkeypatch.setattr(api, "_CHECKED", [True])
    monkeypatch.setattr(api, "_OFF", [False])
    monkeypatch.setattr(api, "_EMPTY", [None, None])
    monkeypatch.setattr(api, "_routes_installed", lambda: True)
    monkeypatch.setattr(api, "_EAGER", {})
    monkeypatch.setattr(api, "_CAPTURE", [])
    state = SimpleNamespace(verdict=None, served=[], reduced=[])

    class Op:
        def fallback_reason(self, **call):
            return state.verdict

        def __call__(self, **call):
            state.served.append(call)
            return call["out"].fill_(1)

        def serving(self, **call):
            return SimpleNamespace(kernel_ref="flydsl:kimik3_dcp_combine:0123456789ab")

    monkeypatch.setattr(api, "kimik3_dcp_combine", Op())
    gate = torch.randn(rows, heads // ranks * dim).bfloat16()
    hidden = torch.randn(rows, 64).bfloat16()

    def compute(h):
        assert h is hidden
        return gate

    state.attn = SimpleNamespace(
        layer_id=3,
        use_output_gate=True,
        _gate_hidden_states=hidden,
        g_proj=SimpleNamespace(weight=torch.empty(heads // ranks * dim, 64, dtype=torch.bfloat16)),
        _compute_output_gate=compute,
    )
    state.gate = gate
    state.group = SimpleNamespace(world_size=ranks, rank_in_group=0)
    state.lse = torch.randn(rows, heads)
    state.attn_output = torch.randn(rows, heads, 512).bfloat16()

    def project(attn, attn_output):
        return torch.randn(rows, heads, dim).bfloat16()

    def sglang(out, lse, group, is_lse_base_on_e=True, cuda_graph_buffers=None, comm_backend="a2a"):
        state.reduced.append((out, lse))
        return out[:, : heads // ranks]

    def step(note=True, partials=None):
        """The layer's projection (noted unless ``note`` is False) and the reduce sglang calls on it."""
        projected = (
            api._dcp_project_partials(project, state.attn, state.attn_output) if note else project(None, None)
        )
        return api._dcp_a2a_lse_reduce(
            sglang, projected if partials is None else partials, state.lse, state.group
        )

    state.step = step
    state.not_measured = FallbackReason.NOT_MEASURED
    return state


def test_kimi_k3_s_dcp_reduce_takes_the_noted_layer_s_reduce_and_its_gate(dcp):
    """The layer's reduce on its own partials is the op's one launch with the gate the o_proj wrapper would have
    applied, which the wrapper then has none of; the result is the [rows, owned heads, value width] sglang's
    reduce returns."""
    out = dcp.step()
    (call,) = dcp.served
    assert call["gated"] and call["base_e"] and call["tp_size"] == 8 and call["gate"] is dcp.gate
    assert dcp.attn._gate_hidden_states is None and not dcp.reduced
    assert tuple(out.shape) == (8, 12, 128)


def test_kimi_k3_s_dcp_reduce_leaves_any_other_call_to_sglang(dcp):
    """A reduce no K3 layer noted, or on other partials than the noted ones, or that the op does not serve, is
    sglang's own, and the o_proj wrapper keeps the gate."""
    import torch

    dcp.step(note=False)
    dcp.step(partials=torch.randn(8, 96, 128).bfloat16())
    dcp.verdict = dcp.not_measured
    dcp.step()
    assert len(dcp.reduced) == 3 and not dcp.served
    assert dcp.attn._gate_hidden_states is not None


def test_kimi_k3_s_dcp_reduce_turns_itself_off_when_the_first_check_fails(dcp, monkeypatch):
    """A first reduce out of the check's bound turns the launch off and the server keeps serving: that call is
    sglang's reduce with the gate it took applied as the o_proj wrapper applies it, and every later call is
    sglang's own, the gate left to the wrapper."""
    import torch

    from aklr.plugins.sglang.monokernels.kimik3 import api

    gated = []
    gate_module = SimpleNamespace(
        covered=lambda x, gate: True,
        kimi_k3_mla_output_gate=lambda x, gate: gated.append((x, gate)) or x * 2,
    )
    monkeypatch.setitem(
        sys.modules, "sglang.kernels.ops.elementwise", SimpleNamespace(mla_output_gate=gate_module)
    )
    monkeypatch.setattr(api, "_CHECKED", [False])
    monkeypatch.setattr(api, "_check", lambda *args: False)
    out = dcp.step()
    ((x, gate),) = gated
    assert gate is dcp.gate and tuple(x.shape) == (8, 12 * 128)
    torch.testing.assert_close(out, dcp.reduced[0][0][:, :12] * 2)
    assert len(dcp.served) == 1 and api._OFF[0]
    dcp.attn._gate_hidden_states = object()  # the next step's
    dcp.step()
    assert len(dcp.served) == 1 and len(dcp.reduced) == 2
    assert dcp.attn._gate_hidden_states is not None


def test_kimi_k3_s_dcp_reduce_check_is_the_group_s_verdict_on_seeded_inputs(dcp, monkeypatch, caplog):
    """The first reduce's check runs the launch and sglang's reduce and gate on seeded inputs, never the call's own
    (a dummy batch's zeros), and takes the worst head over every rank: one NaN head on one rank turns it off."""
    import torch
    import torch.distributed as dist

    from aklr.plugins.sglang.monokernels.kimik3 import api

    gate_module = SimpleNamespace(covered=lambda x, gate: False, kimi_k3_mla_output_gate=None)
    monkeypatch.setitem(
        sys.modules, "sglang.kernels.ops.elementwise", SimpleNamespace(mla_output_gate=gate_module)
    )
    other = [0.0, 1.0]  # another rank's worst head and smallest reference head norm

    def all_gather_into_tensor(out, mine):
        out.copy_(torch.cat([mine] + [torch.tensor(other)] * 7))

    monkeypatch.setattr(dist, "all_gather_into_tensor", all_gather_into_tensor)

    def sglang(partials, lse, empty=None):
        return partials[:, :12]

    def combine(partials, lse, gate, empty):
        return (partials[:, :12].flatten(1) * torch.sigmoid(gate)).view(8, 12, 128)

    zeros = torch.zeros(8, 96, 128).bfloat16()
    gate = torch.zeros(8, 12 * 128).bfloat16()
    with caplog.at_level("WARNING"):
        assert api._check(combine, sglang, zeros, torch.zeros(8, 96), gate, None, 3, True)
        other[0] = float("inf")
        assert not api._check(combine, sglang, zeros, torch.zeros(8, 96), gate, None, 3, True)
    kept, off = (r.getMessage() for r in caplog.records)
    assert "kimik3_dcp_combine's one launch (flydsl:kimik3_dcp_combine:0123456789ab)" in kept
    assert "each rank's worst head 0.00e+00, 0.00e+00" in kept and "smallest reference head norm" in kept
    assert off.startswith("[k3 dcp] kimik3_dcp_combine off, sglang's reduce kept") and "inf" in off


def test_kimi_k3_s_dcp_reduce_takes_the_verify_s_deferred_empty_rows_into_the_launch(dcp):
    """Empty rows a verify route defers to the layer's reduce are the launch's: masked, their mask the deferred one."""
    import torch

    from aklr.plugins.sglang.monokernels.kimik3 import api

    empty = torch.zeros(8, dtype=torch.bool)
    assert api.defer_empty_rows(3, empty)
    dcp.step()
    (call,) = dcp.served
    assert call["masked"] and call["empty"] is empty and api._EMPTY == [None, None]


def test_kimi_k3_s_dcp_reduce_masks_the_deferred_empty_rows_before_sglang_s_reduce(dcp):
    """Where the reduce stays sglang's, the deferred rows' partials (NaN, unwritten) are 0 and their lse -1e30 in
    what sglang's reduce gets, as the aiter backend would have left them."""
    import torch

    from aklr.plugins.sglang.monokernels.kimik3 import api

    dcp.verdict = dcp.not_measured
    empty = torch.tensor([True] + [False] * 7)
    assert api.defer_empty_rows(3, empty)
    nan_partials = torch.full((8, 96, 128), float("nan")).bfloat16()
    nan_partials[1:] = 1
    api._dcp_a2a_lse_reduce(
        lambda out, lse, *_, **__: dcp.reduced.append((out, lse)) or out[:, :12],
        nan_partials,
        dcp.lse,
        dcp.group,
    )
    ((out, lse),) = dcp.reduced
    assert out[0].eq(0).all() and out[1:].eq(1).all() and not dcp.served
    assert lse[0].eq(-1e30).all() and torch.equal(lse[1:], dcp.lse[1:])


def test_kimi_k3_s_dcp_reduce_deferring_empty_rows(dcp):
    """No deferral once the launch is off (the verify masks them itself), and a deferral the reduce never applied
    stops the server at the next."""
    import torch

    from aklr.plugins.sglang.monokernels.kimik3 import api

    empty = torch.zeros(8, dtype=torch.bool)
    api._OFF[0] = True
    assert not api.defer_empty_rows(3, empty) and api._EMPTY == [None, None]
    api._OFF[0] = False
    assert api.defer_empty_rows(3, empty)
    with pytest.raises(RuntimeError, match="layer 3's empty rows were deferred to its reduce, which never"):
        api.defer_empty_rows(4, empty)


def test_kimi_k3_s_dcp_reduce_says_whether_a_capture_took_the_eager_pass_s_layers_each_once(dcp, caplog):
    """In a graph capture the layers the reduces take are checked against the eager pass at the same rows."""
    from aklr.plugins.sglang.monokernels.kimik3 import api

    for layer in (3, 7, 11, 3, 7, 11):
        api._eager(layer, 8)
    with caplog.at_level("WARNING"):
        for layer in (3, 7, 11):
            api._captured(layer, 8)
        for layer in (3, 3):
            api._captured(layer, 8)
    lines = [r.getMessage() for r in caplog.records]
    assert (
        lines[0]
        == "[k3 dcp] a capture at 8 rows takes 3 layers' reduces (3 .. 11): the eager pass's, each once"
    )
    assert lines[1] == "[k3 dcp] a capture at 8 rows took layer 3 twice: [3, 3]"


def test_kimi_k3_s_dcp_verify_leaves_its_empty_rows_to_the_reduce_under_a_projected_merge_only(dcp):
    """The backend's DCP verify of the layer kimi_k3's verify core runs with a projected-first merge (sglang 1.0.0):
    the asm cp round-robin kernel's partials go on unmasked where the reduce takes the empty rows, masked where it
    does not; any other call, another layer's included, is sglang's."""
    import torch

    from aklr.plugins.sglang.models.kimi_k3 import api as k3
    from aklr.plugins.sglang.monokernels.kimik3 import api

    target = "sglang.srt.layers.attention.aiter_backend.AiterAttnBackend._forward_verify_dcp"
    ((route, versions, around),) = [
        (r.route, r.versions, r.around) for r in hook.routes() if r.target == target
    ]
    assert versions == ("1.0.0",) and around
    rows, heads = 4, 96
    empty = torch.tensor([False, True, False, True])
    metadata = SimpleNamespace(
        use_asm_cprr_verify=True, local_kv_lens=torch.zeros(rows), cprr_empty_rows=empty
    )
    backend = SimpleNamespace(
        forward_metadata=metadata,
        _forward_verify_asm_cprr=lambda q, layer, k_descale, n_rows: (
            torch.ones(n_rows, heads, 128),
            torch.zeros(n_rows, heads),
        ),
    )

    def verify(layer_id):
        return route(lambda *args: "sglang's", backend, None, None, SimpleNamespace(layer_id=layer_id), None)

    assert verify(3) == "sglang's"
    token = k3._PROJECTED_MERGE.set(3)
    try:
        out, lse = verify(3)
        assert out.eq(1).all() and lse.eq(0).all() and api._EMPTY[0] == 3 and api._EMPTY[1] is empty
        api._EMPTY[:] = [None, None]
        api._OFF[0] = True
        out, lse = verify(3)
        assert (
            out[1::2].eq(0).all()
            and lse[1::2].eq(-1e30).all()
            and out[::2].eq(1).all()
            and lse[::2].eq(0).all()
        )
        assert verify(4) == "sglang's"
        metadata.use_asm_cprr_verify = False
        assert verify(3) == "sglang's"
    finally:
        k3._PROJECTED_MERGE.reset(token)
