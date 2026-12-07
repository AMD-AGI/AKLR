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
