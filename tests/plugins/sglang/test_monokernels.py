# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""register_specs(): the specs tested on the installed SGLang, unless SGLang loads sgl-amd-mono, which
registers the same backend; a spec that is on for a server started without --enable-amd-monokernel; and the check
of kimik3_kda_front, Kimi-K3's KDA launch."""

import importlib
import importlib.metadata
import sys
from types import ModuleType, SimpleNamespace

import pytest

from aklr.plugins.sglang import hook, monokernels
from aklr.plugins.sglang.monokernels import flag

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


@pytest.fixture
def kimik3_dispatcher(monkeypatch):
    """AKLR's dispatcher of kimik3_post_attn in this process, as its registry would set it from the committed
    schema files: ``serve(min_speedup, without=(), closed=None)`` makes the table (a schema file left out, the
    dispatcher closed with a reason) and returns the Kimi-K3 spec module."""
    spec = pytest.importorskip("aklr.plugins.sglang.monokernels.kimik3.spec")
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.runtime.dispatch import DispatcherRegistry, DispatchTable
    from aklr.plugins.sglang.monokernels.kimik3.contract import KIMIK3_POST_ATTN as contract

    schemas, errors = ContractRegistry.default().read_schemas(contract.op_package)
    assert not errors
    own = [
        schema
        for _, schema in schemas
        if schema.contract_id == contract.contract_id and schema.kernel.sources
    ]

    def serve(min_speedup, without=(), closed=None):
        kept = [schema for schema in own if schema.name not in without]
        table = DispatchTable.from_schemas(
            contract, None, [(schema, object(), schema.workloads) for schema in kept], min_speedup=min_speedup
        )
        dispatcher = SimpleNamespace(table=None if closed else table, closed_reason=closed)
        registry = SimpleNamespace(init_once=lambda: None, dispatcher=lambda contract: dispatcher)
        monkeypatch.setattr(DispatcherRegistry, "default", lambda: registry)
        return spec

    serve.schemas = [schema.name for schema in own]
    return serve


def test_kimi_k3_asks_for_all_15_layer_variants_at_both_widths_and_they_are_the_schema_files_points(
    kimik3_dispatcher,
):
    """Every variant's Point at 8 and at 16 rows is a workload of a committed schema file: served where
    unmeasured kernels are (AKLR_MIN_SPEEDUP=0), no width is left without a kernel."""
    spec = kimik3_dispatcher(min_speedup=0.0)
    assert len(spec.VARIANTS) == 15 == len(kimik3_dispatcher.schemas)
    assert spec.unserved_before_load(8) == {}


def test_kimi_k3_s_monokernel_waits_for_its_schema_files_to_be_measured(kimik3_dispatcher):
    """The tree right after a merge: the schema files are there and none is measured, so AKLR serves the launch
    at no width. With the flag passed that stops start-up after the load; a server started without it is told
    before, and keeps the flag off."""
    from aklr.core.runtime.dispatch import FallbackReason

    spec = kimik3_dispatcher(min_speedup=1.05)
    unserved = spec.unserved_before_load(8)
    assert sorted(unserved) == [8, 16]
    assert {reason for _, _, reason in unserved.values()} == {FallbackReason.NOT_MEASURED}


def test_kimi_k3_needs_every_variant_s_schema_file_at_a_width(kimik3_dispatcher):
    """A routed step runs every covered layer, so one variant without a kernel leaves the width unserved."""
    from aklr.core.runtime.dispatch import FallbackReason

    missing = next(name for name in kimik3_dispatcher.schemas if "blocks5_new" in name)
    spec = kimik3_dispatcher(min_speedup=0.0, without=(missing,))
    assert spec.unserved_before_load(8) == {
        8: (5, True, FallbackReason.NO_WORKLOAD),
        16: (5, True, FallbackReason.NO_WORKLOAD),
    }


def test_kimi_k3_s_monokernel_is_off_where_its_contract_is_disabled(kimik3_dispatcher):
    """AKLR_DISABLE=kimik3_post_attn@1.0 closes the op's dispatcher: no width is served, so the flag stays off
    for a server started without it, and AKLR's routes go on serving the layers."""
    from aklr.core.runtime.dispatch import FallbackReason

    spec = kimik3_dispatcher(min_speedup=0.0, closed=FallbackReason.DISABLED)
    unserved = spec.unserved_before_load(8)
    assert sorted(unserved) == [8, 16] and unserved[8][2] is FallbackReason.DISABLED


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


_BINDING_MODULE = "sglang.srt.kernel_plugins.amd.binding"


@pytest.fixture
def declares(monkeypatch):
    """Makes ``specs``' Newer a spec whose package declares it on without the flag (``ON_WITHOUT_FLAG`` in the
    package, the spec and the function in its module); returns the reasons the function gives, for a test to
    fill."""
    later = []
    package, module = ModuleType("package"), ModuleType("package.newer")
    package.ON_WITHOUT_FLAG = {"model_type": "newer", "reasons": "package.newer:reasons"}
    module.SPEC = SimpleNamespace(
        name="newer_aklr",
        tokens_per_request=None,
        widths=lambda isa: (5, 10),
        devices={"gfx950": SimpleNamespace(resident_blocks=256)},
    )
    module.reasons = lambda cfg, hf_config: list(later)
    monkeypatch.setitem(sys.modules, "package", package)
    monkeypatch.setitem(sys.modules, "package.newer", module)
    return later


@pytest.fixture(params=[False, True], ids=["the check of 0.5.23", "the check of 0.5.24"])
def start_up(monkeypatch, request, resolution_steps):
    """SGLang's start-up check of the spec it looks up for a model (a release from 0.5.24 is told the backend),
    the declarations of its resolution, and GPUs of 256 compute units. ``found`` is what the check returns:
    Newer's spec with no reason against the server, until a test says otherwise."""
    found = SimpleNamespace(spec=None, reasons=[], raises=None, units=256, declaring=None)

    def check(**asked):
        assert asked["isa"] == "gfx950"
        if found.raises is not None:
            raise found.raises
        return found.spec or sys.modules["package.newer"].SPEC, found.reasons

    binding = ModuleType(_BINDING_MODULE)
    binding.device_isa = lambda: "gfx950"
    if request.param:
        binding.monokernel_disable_reasons = lambda *, cfg, backend, model_config, isa: check(isa=isa)
    else:
        binding.monokernel_disable_reasons = lambda *, cfg, model_config, isa: check(isa=isa)
    monkeypatch.setitem(sys.modules, _BINDING_MODULE, binding)

    def declare_resolution(server_args, source, **values):
        if found.declaring is not None:
            raise found.declaring
        vars(server_args).update(values)

    sys.modules[_OVERRIDES_MODULE].declare_resolution = declare_resolution
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=found.units)
    )
    return found


def _started_without_the_flag(**settings):
    """Server arguments of a Newer model, DFLASH at 5 draft tokens a request, the flag not passed."""
    values = {
        "enable_amd_monokernel": False,
        "enable_nvidia_megakernel": False,
        "architectures": ["Newer"],
        "speculative_algorithm": "DFLASH",
        "speculative_num_draft_tokens": 5,
    }
    return SimpleNamespace(**(values | settings))


def test_a_spec_whose_package_declares_it_is_on_for_a_server_started_without_the_flag(
    installed, registered, specs, declares, resolution_steps, start_up, caplog
):
    """AKLR resolves the flag on before SGLang's own step for it runs, so that step reads it as passed; one line
    says so."""
    installed("aklr")
    specs("0.5.23")
    monokernels.register_specs()
    server_args, read = _started_without_the_flag(), []
    resolution_steps["the flag's"](server_args, lambda args: read.append(args.enable_amd_monokernel))
    assert read == [True]
    assert (
        "aklr: --enable-amd-monokernel is on for Newer though it was not passed: aklr's spec newer_aklr takes "
        "this server"
    ) in caplog.text


@pytest.mark.parametrize(
    "setting, found, later, why",
    [
        ({"enable_nvidia_megakernel": True}, {}, [], "--enable-nvidia-megakernel is passed"),
        (
            {},
            {"reasons": ["tp_size 4 is not one of ['8']"]},
            [],
            "does not take this server: tp_size 4 is not",
        ),
        (
            {},
            {"spec": SimpleNamespace(name="newer_hip")},
            [],
            "SGLang looks up another spec for it (newer_hip)",
        ),
        (
            {},
            {},
            ["newer_op at 5 rows: no AKLR kernel serves it (not_measured)"],
            "would refuse this server after the load: newer_op at 5 rows: no AKLR kernel serves it (not_measured)",
        ),
        ({"speculative_num_draft_tokens": 4}, {}, [], "no width of [5, 10] is whole requests of 4 tokens"),
        ({}, {"units": 32}, [], "a GPU has 32 compute units, the launch grid needs 256"),
        (
            {},
            {"raises": RuntimeError("no device")},
            [],
            "the check of the spec raised RuntimeError: no device",
        ),
        ({}, {"declaring": ValueError("published")}, [], "declaring it raised ValueError: published"),
    ],
    ids=[
        "the other kernel flag",
        "a setup SGLang's check refuses",
        "another plugin's spec looked up",
        "a schema file not measured yet",
        "no width for the tokens a request",
        "a partitioned GPU",
        "a check that raises",
        "a declaration SGLang refuses",
    ],
)
def test_a_declared_spec_stays_off_where_the_server_would_be_refused_and_the_server_starts_as_it_was(
    installed, registered, specs, declares, resolution_steps, start_up, caplog, setting, found, later, why
):
    """With the flag passed each of these stops start-up, before the load or after it. Without it nothing is
    raised: the flag stays off, SGLang's own step runs on the arguments as they were, and one line says why."""
    installed("aklr")
    specs("0.5.23")
    monokernels.register_specs()
    vars(start_up).update(found)
    declares.extend(later)
    server_args, read = _started_without_the_flag(**setting), []
    resolution_steps["the flag's"](server_args, lambda args: read.append(args.enable_amd_monokernel))
    assert read == [False]
    lines = [r.getMessage() for r in caplog.records if "stays off" in r.getMessage()]
    assert len(lines) == 1 and lines[0].startswith("aklr: --enable-amd-monokernel stays off for Newer: ")
    assert why in lines[0]


def test_a_spec_that_does_not_declare_itself_stays_behind_the_flag(
    installed, registered, specs, resolution_steps
):
    """Without sgl-amd-mono and without a declaration SGLang's step for the flag is not wrapped at all."""
    installed("aklr")
    specs("0.5.23")
    monokernels.register_specs()
    assert resolution_steps == {} and [call["architecture"] for call in registered] == ["Newer"]


@pytest.fixture
def registry(monkeypatch):
    """SGLang's register() of a release, recording its calls: keyed by the model type too (from 0.5.24), or by
    the architecture alone (0.5.23)."""

    def release(keys_by_model_type):
        calls = []

        def by_model_type(*, backend, architecture, path, model_type=None):
            calls.append((architecture, path, model_type))

        def by_architecture(*, backend, architecture, path):
            calls.append((architecture, path))

        module = ModuleType(_SPEC_MODULE)
        module.register = by_model_type if keys_by_model_type else by_architecture
        monkeypatch.setitem(sys.modules, _SPEC_MODULE, module)
        return calls

    return release


def test_beside_sgl_amd_mono_a_declared_spec_is_registered_for_its_model_type(
    monkeypatch, installed, registry, specs, declares, resolution_steps
):
    """SGLang from 0.5.24 looks a model type's spec up before the architecture's, which is how sgl-amd-mono
    registers its own: both stay registered, and no SGLANG_PLUGINS is needed. The flag passed by hand still
    asks for one plugin."""
    installed("aklr", "sgl_amd_mono")
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    specs("0.5.24")
    calls = registry(keys_by_model_type=True)
    monokernels.register_specs()
    assert calls == [("Newer", "package.newer:SPEC", "newer")]
    with pytest.raises(ValueError, match="SGLANG_PLUGINS.*without the flag aklr turns its own on for Newer"):
        resolution_steps["the flag's"](
            SimpleNamespace(enable_amd_monokernel=True, architectures=["Newer"]), lambda args: None
        )


@pytest.mark.parametrize(
    "declared, table, registers",
    [
        (True, {"Other": "sgl_amd_mono.other.spec:SPEC"}, True),
        (True, {"Newer": "sgl_amd_mono.newer.spec:SPEC"}, False),
        (True, {("Newer", None): "sgl_amd_mono.newer.spec:SPEC"}, False),
        (True, None, False),
        (False, {"Newer": "sgl_amd_mono.newer.spec:SPEC"}, False),
    ],
    ids=[
        "the architecture free",
        "the architecture sgl-amd-mono's",
        "sgl-amd-mono's, by a model type",
        "sgl-amd-mono's table unreadable",
        "a spec that does not declare itself",
    ],
)
def test_beside_sgl_amd_mono_a_registry_by_architecture_takes_a_declared_spec_only_where_it_is_free(
    monkeypatch, request, installed, registry, specs, resolution_steps, declared, table, registers
):
    """SGLang 0.5.23 takes one spec an architecture, and a second one raises in whichever plugin loads last:
    aklr registers a declared spec only where sgl-amd-mono's own table has none. A spec that does not declare
    itself is not registered beside sgl-amd-mono, as before; nothing is raised either way."""
    installed("aklr", "sgl_amd_mono")
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    specs("0.5.23")
    if declared:
        request.getfixturevalue("declares")
    other = ModuleType("sgl_amd_mono")
    if table is not None:
        other.SPECS = table
    monkeypatch.setitem(sys.modules, "sgl_amd_mono", other)
    calls = registry(keys_by_model_type=False)
    monokernels.register_specs()
    assert calls == ([("Newer", "package.newer:SPEC")] if registers else [])


def test_every_declaration_names_a_model_type_and_a_function_of_its_spec_s_module():
    """A package that declares its spec on without the flag says what SGLang keys the spec by and where the
    function is that tells, before the load, what the spec would refuse a server for."""
    pytest.importorskip(_SPEC_MODULE)
    declarations = {}
    for path, _ in _entries():
        package = importlib.import_module(path.partition(":")[0].rpartition(".")[0])
        if hasattr(package, flag.DECLARATION):
            declarations[path] = getattr(package, flag.DECLARATION)
    for path, declaration in declarations.items():
        module, _, function = declaration["reasons"].partition(":")
        assert isinstance(declaration["model_type"], str), path
        assert callable(getattr(importlib.import_module(module), function)), path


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


@pytest.mark.parametrize(
    "release, hip, gfx95, aiter, fp32",
    [
        ("1.0.0", True, True, "1", True),
        ("1.0.0", True, True, "0", False),
        ("1.0.0", True, False, "1", False),
        ("0.5.23", True, True, "1", False),
        ("0.5.23", False, False, "1", True),
    ],
    ids=["1.0.0_gfx950_aiter", "1.0.0_gfx950_no_aiter", "1.0.0_gfx942", "0.5.23_gfx950", "off_hip"],
)
def test_kimi_k3_s_monokernel_stays_off_without_the_flag_where_the_moe_front_is_fp32(
    monkeypatch, release, hip, gfx95, aiter, fp32
):
    """SGLang 1.0.0 emits Kimi-K3's fused MoE front in fp32 on gfx950 with aiter (off HIP on every release), which
    the monokernel's MoE layer does not take and the layer check after the load refuses on every layer: before the
    load, the flag stays off for it, with the reason logged, so that the server starts with AKLR's routes."""
    spec = pytest.importorskip("aklr.plugins.sglang.monokernels.kimik3.spec")
    import sglang.srt.utils as utils

    from aklr.plugins.sglang import hook as sglang_hook

    monkeypatch.setattr(utils, "is_hip", lambda: hip)
    monkeypatch.setattr(utils, "is_gfx95_supported", lambda: gfx95)
    monkeypatch.setattr(sglang_hook, "sglang_version", lambda: release)
    monkeypatch.setenv("SGLANG_USE_AITER", aiter)
    assert spec._front_in_fp32() is fp32
    if fp32:
        monkeypatch.setenv("SGLANG_K3_AR_FUSION", "0")
        reasons = spec.without_flag_reasons(SimpleNamespace(moe_a2a_backend=None, tp_size=8), None)
        assert any("fused front is fp32" in reason for reason in reasons)
