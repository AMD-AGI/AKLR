# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The plugin switch, the routes, and falling back to sglang."""

import importlib
import importlib.metadata
import inspect
import itertools
import os
import pkgutil
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from packaging.specifiers import SpecifierSet
from packaging.version import Version

import aklr.plugins.sglang as plugin
from aklr.core.contract.locate import op_packages
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.aiter import provider
from aklr.plugins.sglang import hook

# at collection, as the plugin does at start-up: importing an api module, or a speculative step's, declares its routes
for package in op_packages():
    if package.startswith("aklr.plugins.sglang."):
        importlib.import_module(f"{package}.api")
for step in ("dspark_verify_logits", "dsv41_glue"):
    importlib.import_module(f"aklr.plugins.sglang.speculative.{step}")
importlib.import_module("aklr.plugins.sglang.weight_epoch")
DECLARED = hook.routes()  # before any test declares its own


def test_no_two_routes_take_one_target():
    targets = [declared.target for declared in DECLARED]
    assert targets and len(set(targets)) == len(targets)


def installed_sglang():
    try:
        return hook.sglang_version()
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("sglang is not installed")


def model_image_only(versions):
    """A route declared only for development builds: a model image's sglang, where it was tested."""
    return all(not v.startswith(("<", ">", "=", "!", "~")) and Version(v).is_devrelease for v in versions)


def test_every_route_was_tested_on_the_installed_sglang():
    """A new sglang image needs the routes adapted."""
    installed = installed_sglang()
    untested = [
        declared.target
        for declared in DECLARED
        if not hook.sglang_version_matches(installed, declared.versions)
        and not model_image_only(declared.versions)
    ]
    assert untested == []


def test_every_range_ends():
    """A range open above admits sglang's next releases and Miles's next development builds untested."""
    # the routes of no op package, which the plugin imports apart
    for module in ("aiter_capture", "aiter_gemm"):
        importlib.import_module(f"aklr.plugins.sglang.{module}")
    open_above = [
        (declared.target, v)
        for declared in hook.routes()
        for v in declared.versions
        if v.startswith(("<", ">", "=", "!", "~"))
        and not any(s.operator in ("<", "<=", "==", "===", "~=") for s in SpecifierSet(v))
    ]
    assert open_above == []


@pytest.mark.parametrize(
    "target",
    [
        "sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal",
        "sglang.srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend._forward_tilelang",
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.capture_one_shape",
    ],
)
def test_the_ranges_from_0_5_23s_daily_build_end_at_1_0_0(target):
    """Not Miles's 1.0.1 development builds, nor the 1.0.1 release."""
    importlib.import_module("aklr.plugins.sglang.aiter_capture")
    (versions,) = (declared.versions for declared in hook.routes() if declared.target == target)
    admitted = [hook.sglang_version_matches(v, versions) for v in ("0.5.24", "1.0.0", "1.0.1.dev99", "1.0.1")]
    assert admitted == [True, True, False, False]


# aiter's options that pick a kernel's schedule, not its result
SCHEDULING_OPTIONS = frozenset({"config", "kernel_type", "backend", "persistent"})


def parameters(fn, *, defaults=True):
    return [
        (p.name, p.kind, *((p.default,) if defaults else ()))
        for p in inspect.signature(fn).parameters.values()
    ]


@pytest.mark.parametrize("declared", DECLARED, ids=[declared.target for declared in DECLARED])
def test_every_route_takes_its_targets_parameters(declared):
    target, versions, route, around = declared
    if not hook.sglang_version_matches(installed_sglang(), versions):
        pytest.skip("declared for another sglang, which holds its target")
    if not target.startswith("aiter."):
        taken = parameters(route)
        if around:  # it takes sglang's own call first, then the target's parameters
            assert taken[0][0] == "orig", taken[0]
            taken = taken[1:]
        assert taken == parameters(pkgutil.resolve_name(target))
        return
    # A newer aiter than the installed one adds parameters at the end, which the route takes too.
    aiters = pkgutil.resolve_name(target)
    taken = parameters(aiters, defaults=False)
    assert parameters(route, defaults=False)[: len(taken)] == taken
    # Defaults that shape the result match, all but aiter's own types (enums the route modules cannot import) and
    # the scheduling options the routes do not take.
    routes = {p.name: p.default for p in inspect.signature(route).parameters.values()}
    for p in inspect.signature(aiters).parameters.values():
        if p.name not in SCHEDULING_OPTIONS and type(p.default).__module__ in (
            "builtins",
            "torch",
            "inspect",
        ):
            assert routes[p.name] == p.default, p.name


def test_routes_lists_a_route_as_it_was_declared():
    def route(x):
        return x

    hook.sglang_route("aklr_test.listed", versions=("0.0.0.dev1",))(route)
    assert hook.routes()[-1] == hook.Route("aklr_test.listed", ("0.0.0.dev1",), route)


@pytest.mark.parametrize(
    ("installed", "supported"),
    [
        ("0.5.23", True),
        ("0.5.23.dev20261120+g28e5763574", True),
        ("0.5.23.dev20261121+gnew", True),
        ("0.5.24", True),
        ("0.5.23.dev20261119", False),
        ("0.5.22", False),
    ],
)
def test_deepseek_moe_hook_from_minimum_version(monkeypatch, installed, supported):
    registered = []
    registry = ModuleType("sglang.srt.plugins.hook_registry")
    registry.HookType = SimpleNamespace(AROUND="around")
    registry.HookRegistry = SimpleNamespace(
        register=lambda *args: registered.append(args), apply_hooks=lambda: None
    )
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    # External distribution metadata and Python resolution, not AKLR routing internals.
    monkeypatch.setattr(hook, "version", lambda dist: installed)
    monkeypatch.setattr(pkgutil, "resolve_name", lambda target: original)
    hook.install()
    target = "sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal"
    assert any(name == target for name, _, _ in registered) is supported


@pytest.mark.parametrize(
    ("installed", "release"),
    [("0.5.22+rocm7.0", "0.5.22"), ("0.5.22.dev20260906+g5bebe7a", "0.5.22.dev20260906")],
)
def test_only_a_local_label_is_dropped(monkeypatch, installed, release):
    """A development build is not the release it precedes."""
    monkeypatch.setattr(hook, "version", lambda dist: installed)
    assert hook.sglang_version() == release


def original(x):
    return f"sglang({x})"


TARGET = f"{__name__}.original"
_VERSIONS = itertools.count()


class _Hooks:
    """What install() hooks on a sglang of a version no other route is declared for, as sglang's
    HookRegistry records it: routes declare for the process, so a version of its own keeps a test's apart."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.installed = f"0.0.{next(_VERSIONS)}"
        self.registered: list[tuple] = []
        self.unapplied: set[str] = set()
        self.monkeypatch = monkeypatch
        registry = ModuleType("sglang.srt.plugins.hook_registry")
        registry.HookType = SimpleNamespace(AROUND="around")
        self.registry = registry.HookRegistry = SimpleNamespace(
            register=lambda *args: self.registered.append(args), apply_hooks=self.apply
        )
        monkeypatch.setitem(sys.modules, registry.__name__, registry)
        monkeypatch.setattr(hook, "version", lambda dist: self.installed)

    def declare(self, route, target: str = TARGET, **options):
        return hook.sglang_route(target, versions=(self.installed,), **options)(route)

    def install(self):
        """The wrapper install() hooks TARGET with."""
        hook.install()
        (around,) = [w for t, w, kind in self.registered if t == TARGET and kind == "around"]
        return around

    def apply(self) -> None:
        """sglang's apply_hooks: each registered target becomes its wrapper, all but those in ``unapplied``, whose
        failure sglang only logs."""
        for target, around, _ in self.registered:
            if target in self.unapplied:
                continue
            module, _, name = target.rpartition(".")
            sglangs = pkgutil.resolve_name(target)
            self.monkeypatch.setattr(
                sys.modules[module],
                name,
                lambda *args, _a=around, _s=sglangs, **kwargs: _a(_s, *args, **kwargs),
            )


@pytest.fixture
def hooks(monkeypatch):
    return _Hooks(monkeypatch)


def test_a_route_serves(hooks):
    hooks.declare(lambda x: f"aklr({x})")
    assert hooks.install()(original, 1) == "aklr(1)"


def test_a_fallback_reason_runs_sglang(hooks):
    hooks.declare(lambda x: FallbackReason.NOT_MEASURED)
    assert hooks.install()(original, 1) == "sglang(1)"


@pytest.mark.parametrize(
    ("mode", "is_traced"), [("", False), ("0", False), ("op", False), ("plugin", True), ("all", True)]
)
def test_trace_names_the_route_and_its_result_once(hooks, monkeypatch, caplog, mode, is_traced):
    monkeypatch.setenv("AKLR_TRACE", mode)
    route = hooks.declare(lambda x: f"aklr({x})" if x else FallbackReason.NOT_MEASURED)
    around = hooks.install()
    assert [around(original, x) for x in (1, 1, 0, 0)] == ["aklr(1)", "aklr(1)", "sglang(0)", "sglang(0)"]
    lines = [r.message for r in caplog.records if r.name == "aklr.trace.plugin"]
    if not is_traced:
        assert lines == []
        return
    prefix = f"framework=sglang target={TARGET} route={route.__module__}.{route.__qualname__}"
    assert [line.split(" ", 3)[3] for line in lines] == [
        f"{prefix} result=served reason=-",
        f"{prefix} result=fallback reason=not_measured",
    ]
    assert all(line.startswith("[aklr plugin] pid=") for line in lines)


def applied_lines(caplog):
    return [r.message for r in caplog.records if r.message.startswith("aklr applied ")]


@pytest.mark.parametrize(("boot_id", "logged"), [("g3-on-1", "g3-on-1"), (None, "-")])
def test_once_sglang_applied_the_hooks_a_line_names_the_start_the_process_and_its_targets(
    hooks, monkeypatch, caplog, boot_id, logged
):
    """What a runner reads to know that this process of this start serves through AKLR's routes."""
    if boot_id is not None:
        monkeypatch.setenv("AKLR_BOOT_ID", boot_id)
    hooks.declare(lambda x: f"aklr({x})")
    hooks.install()
    assert applied_lines(caplog) == []  # registered, not yet applied
    hooks.registry.apply_hooks()
    assert applied_lines(caplog) == [
        f"aklr applied 1/1 sglang hooks on sglang {hooks.installed}; "
        f"boot_id={logged} role=engine pid={os.getpid()} targets={TARGET}"
    ]
    assert original(1) == "aklr(1)"


def test_a_hook_sglang_did_not_apply_ends_the_process(hooks, caplog):
    """sglang only logs a hook it cannot apply, and the process would serve that target with sglang's own code."""
    hooks.declare(lambda x: f"aklr({x})")
    hooks.unapplied.add(TARGET)
    hooks.install()
    with pytest.raises(SystemExit, match=f"applied 0 of the 1 hooks AKLR registered, not {TARGET}"):
        hooks.registry.apply_hooks()
    assert applied_lines(caplog) == []


def started(x):
    return f"started({x})"


STARTED = f"{__name__}.started"


@pytest.mark.parametrize("is_applied", [True, False])
def test_the_hook_aklr_starts_from_is_confirmed_with_the_routes(hooks, caplog, is_applied):
    """sglang applying every route and not the hook AKLR's dispatch starts from leaves each route to fall back."""
    hooks.declare(lambda x: f"aklr({x})")
    hooks.registered.append((STARTED, lambda sglangs, x: sglangs(x), "after"))
    if not is_applied:
        hooks.unapplied.add(STARTED)
    hook.install((STARTED,))
    if not is_applied:
        with pytest.raises(SystemExit, match=f"applied 1 of the 2 hooks AKLR registered, not {STARTED}"):
            hooks.registry.apply_hooks()
        return
    hooks.registry.apply_hooks()
    (line,) = applied_lines(caplog)
    assert line.startswith("aklr applied 2/2 sglang hooks ")
    assert sorted(line.rpartition(" targets=")[2].split(",")) == sorted([TARGET, STARTED])


def test_register_has_the_hook_aklr_starts_from_confirmed(monkeypatch, register_calls):
    monkeypatch.setenv("AKLR_SGLANG_PLUGIN", "1")
    monkeypatch.setattr(hook, "install", lambda also=(): register_calls.append(("install", tuple(also))))
    plugin.register()
    started_from = "sglang.srt.model_executor.model_runner.ModelRunner.init_torch_distributed"
    assert register_calls[-1] == ("install", (started_from,))


def test_a_process_that_hooks_nothing_confirms_nothing_applied(hooks, caplog):
    hook.install()
    hooks.registry.apply_hooks()
    (line,) = applied_lines(caplog)
    assert line.startswith(f"aklr applied 0/0 sglang hooks on sglang {hooks.installed}; ")
    assert line.endswith(" targets=")


def entry_point(name: str, module: str):
    """A function of this name in a module of this name that asks, as install() does, which process it is in."""
    scope = {"__name__": module, "process_role": hook.process_role}
    exec(f"def {name}():\n    return process_role()", scope)
    return scope[name]


@pytest.mark.parametrize(
    ("name", "module", "role"),
    [
        ("run_scheduler_process", "sglang.srt.managers.scheduler", "scheduler"),
        ("run_detokenizer_process", "sglang.srt.managers.detokenizer_manager", "detokenizer"),
        (
            "run_data_parallel_controller_process",
            "sglang.srt.managers.data_parallel_controller",
            "data_parallel_controller",
        ),
        ("launch_server", "sglang.srt.entrypoints.http_server", "engine"),
        ("run_scheduler_process", "another_package.scheduler", "engine"),
    ],
)
def test_the_role_is_the_sglang_entry_point_the_plugins_load_in(name, module, role):
    """A server is three processes, each loading the plugins: the one that starts the others (the engine), the
    scheduler, which runs the model, and the detokenizer."""
    assert entry_point(name, module)() == role


def test_the_confirmation_names_the_role_install_ran_in(hooks, caplog):
    hooks.declare(lambda x: f"aklr({x})")
    scope = {"__name__": "sglang.srt.managers.scheduler", "install": hook.install}
    exec("def run_scheduler_process():\n    install()", scope)
    scope["run_scheduler_process"]()
    hooks.registry.apply_hooks()
    assert " role=scheduler " in applied_lines(caplog)[0]


class _Layer(torch.nn.Module):
    """A sglang layer as a route takes it: a registered weight and buffer, scalars and a tensor among what it
    holds, a submodule."""

    def __init__(self) -> None:
        super().__init__()
        self.num_v_heads = 32
        self.activation = "silu"
        self.weight = torch.nn.Parameter(torch.zeros(4, 8, dtype=torch.bfloat16))
        self.register_buffer("scale", torch.ones(1))
        self.positions = torch.zeros(3, dtype=torch.int64)
        self.norm = torch.nn.Identity()
        self._private = 1


def unkeyed_lines(caplog):
    return [r.message for r in caplog.records if r.name == "aklr.trace.unkeyed"]


def test_a_call_out_of_contract_names_its_arguments_once(hooks, monkeypatch, caplog):
    """The dispatch of such a call has no Point to name ([aklr op] scenario=- point=-): this names what came in."""
    monkeypatch.setenv("AKLR_TRACE_UNKEYED", "1")

    def route(self, x, scale=1.0, *, mode=None):
        return FallbackReason.OUT_OF_CONTRACT

    hooks.declare(route)
    around = hooks.install()
    layer = _Layer()
    for rows in (2, 2, 3):
        around(lambda *args, **kwargs: None, layer, torch.ones(rows, 5), mode=("extend", 7))
    prefix = (
        f"[aklr unkeyed] pid={os.getpid()} framework=sglang target={TARGET} "
        f"route={route.__module__}.{route.__qualname__} reason=out_of_contract "
        "args=self=_Layer(weight=bfloat16[4,8],scale=float32[1],training=True,num_v_heads=32,activation=silu,"
        "positions=int64[3]);"
    )
    assert unkeyed_lines(caplog) == [
        prefix + "x=float32[2,5];mode=(extend,7)",
        prefix + "x=float32[3,5];mode=(extend,7)",
    ]


@pytest.mark.parametrize(
    ("switch", "reason"),
    [
        ("0", FallbackReason.OUT_OF_CONTRACT),
        ("", FallbackReason.OUT_OF_CONTRACT),
        ("1", FallbackReason.NOT_MEASURED),
    ],
)
def test_only_a_call_out_of_contract_is_named_and_only_when_asked(hooks, monkeypatch, caplog, switch, reason):
    monkeypatch.setenv("AKLR_TRACE_UNKEYED", switch)
    hooks.declare(lambda x: reason)
    assert hooks.install()(original, torch.ones(2)) == "sglang(tensor([1., 1.]))"
    assert unkeyed_lines(caplog) == []


class _Unreadable:
    @property
    def __dict__(self):
        raise RuntimeError("no attributes to read")


def test_arguments_that_cannot_be_described_do_not_fail_the_call(hooks, monkeypatch, caplog):
    monkeypatch.setenv("AKLR_TRACE_UNKEYED", "1")
    hooks.declare(lambda x: FallbackReason.OUT_OF_CONTRACT)
    assert hooks.install()(lambda x: "sglang's", _Unreadable()) == "sglang's"
    (line,) = unkeyed_lines(caplog)
    assert line.endswith(" args=undescribed:RuntimeError")


def test_a_target_names_sixteen_distinct_calls_out_of_contract_at_most(hooks, monkeypatch, caplog):
    monkeypatch.setenv("AKLR_TRACE_UNKEYED", "1")
    hooks.declare(lambda x: FallbackReason.OUT_OF_CONTRACT)
    around = hooks.install()
    for rows in range(1, 21):
        around(lambda x: None, torch.ones(rows))
    assert len(unkeyed_lines(caplog)) == 16


def test_a_raising_route_raises(hooks):
    def boom(x):
        raise RuntimeError("boom")

    hooks.declare(boom)
    around = hooks.install()
    with pytest.raises(RuntimeError, match="boom"):
        around(original, 1)


def test_a_route_untested_on_the_installed_sglang_is_neither_resolved_nor_hooked(hooks):
    hook.sglang_route(f"{__name__}.missing", versions=("0.0.0.dev0",))(lambda x: x)
    hook.install()
    assert hooks.registered == []


def test_a_target_that_does_not_resolve_raises(hooks):
    hooks.declare(lambda x: x, f"{__name__}.missing")
    with pytest.raises(AttributeError, match="missing"):
        hook.install()


def test_a_target_in_a_package_that_is_not_installed_is_left_unhooked(hooks, caplog):
    hooks.declare(lambda x: x, "aklr_absent_package.fused_moe.fused_moe")
    hooks.declare(lambda x: f"aklr({x})")
    hooks.install()
    assert [t for t, *_ in hooks.registered] == [TARGET]
    assert "aklr_absent_package.fused_moe.fused_moe (aklr_absent_package is not installed)" in caplog.text


def test_a_target_whose_module_needs_a_missing_part_of_an_installed_package_raises(
    hooks, monkeypatch, tmp_path
):
    (tmp_path / "aklr_test_needs_json_part.py").write_text(
        "import json.aklr_absent_part\n\ndef f(x):\n    return x\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    hooks.declare(lambda x: x, "aklr_test_needs_json_part.f")
    with pytest.raises(ModuleNotFoundError, match="json.aklr_absent_part"):
        hook.install()


@pytest.fixture
def compiler():
    """Dynamo with nothing compiled, before the test and after it."""
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def sglangs(x):
    return x * 2


@pytest.mark.usefixtures("compiler")
def test_inside_a_compiled_region_the_route_is_not_traced(hooks):
    traced = []
    hooks.declare(lambda x: traced.append(x) or x + 10)
    around = hooks.install()
    compiled = torch.compile(lambda x: around(sglangs, x), backend="eager")
    assert torch.equal(compiled(torch.ones(2)), torch.full((2,), 2.0))
    assert traced == []
    assert torch.equal(around(sglangs, torch.ones(2)), torch.full((2,), 11.0))


@pytest.mark.usefixtures("compiler")
def test_inside_a_compiled_region_an_eager_route_serves_outside_the_graph(hooks):
    served = []
    hooks.declare(lambda x: served.append(x) or x + 10, eager=True)
    around = hooks.install()
    compiled = torch.compile(lambda x: around(sglangs, x), backend="eager")
    assert torch.equal(compiled(torch.ones(2)), torch.full((2,), 11.0))
    assert len(served) == 1


@pytest.fixture
def register_calls(monkeypatch):
    """What register() did, in order."""
    calls = []
    monkeypatch.setattr(plugin.compat, "apply", lambda framework: calls.append(f"compat {framework}"))
    monkeypatch.setattr(plugin, "register_sglang_plugin", lambda: calls.append("aklr starts"))
    monkeypatch.setattr(plugin.monokernels, "register_specs", lambda: calls.append("monokernel specs"))
    monkeypatch.setattr(
        plugin, "op_packages", lambda: ("aklr.plugins.aiter.provider.gemm", "aklr.plugins.sglang.x.y")
    )
    monkeypatch.setattr(plugin.importlib, "import_module", calls.append)
    monkeypatch.setattr(hook, "install", lambda also=(): calls.append("install"))
    return calls


@pytest.mark.parametrize(
    "env, on",
    [
        ({}, False),
        ({"AKLR_SGLANG_PLUGIN": "0"}, False),
        ({"AKLR_SGLANG_PLUGIN": "1"}, True),
        ({"AKLR_SGLANG_PLUGIN": "1", "AKLR_DISABLE": "1"}, False),
    ],
)
def test_only_1_turns_on_the_routes_and_the_monokernel_specs(monkeypatch, register_calls, env, on):
    """AKLR_SGLANG_PLUGIN=1 turns on all the plugin does in sglang, the layer routes (the op packages' and
    the one at sglang's own call of aiter's fp8 GEMM) and the monokernel specs alike, and AKLR_DISABLE=1
    turns both off; the compat patches apply first either way."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    plugin.register()
    routes = [
        "aklr.plugins.sglang.x.y.api",
        "aklr.plugins.sglang.aiter_gemm",
        "aklr.plugins.sglang.weight_epoch",
    ]
    expected = ["monokernel specs", *routes, "install"] if on else []
    assert register_calls == ["compat sglang", "aklr starts", *expected]


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"AKLR_DISABLE": "1"},
        {"AKLR_SGLANG_PLUGIN": "1", "AKLR_DISABLE": "1"},
        {"AKLR_AITER_PLUGIN": "1", "AKLR_DISABLE": "1"},
        {"AKLR_SGLANG_PLUGIN": "1"},
        {"AKLR_AITER_PLUGIN": "1"},
        {"AKLR_AITER_PLUGIN": "capture"},
    ],
)
def test_the_compat_patches_apply_with_aklr_on_or_off(monkeypatch, register_calls, env):
    """The patches apply whatever the AKLR switches say; AKLR_COMPAT_PATCHES=none is the stock baseline."""
    monkeypatch.setattr(provider, "enable", lambda source: None)
    monkeypatch.setattr(provider, "disable", lambda source: None)
    monkeypatch.setattr(provider, "status", lambda: None)
    monkeypatch.setattr(plugin.importlib, "import_module", lambda name: SimpleNamespace(SOURCE=name))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    plugin.register()
    assert register_calls[0] == "compat sglang"


def provider_lines(caplog):
    return [r.message for r in caplog.records if r.message.startswith("aklr aiter_provider status")]


@pytest.mark.parametrize(
    ("switch", "kill_switch", "account"),
    [
        (
            "1",
            False,
            "aiter_plugin=1 enabled=aklr asks_aklr=true kill_switch=false "
            "config_source=AKLR_sglang_plugin,_AKLR_AITER_PLUGIN=1 eligible_ops=gemm_a16w16:1,rmsnorm:2",
        ),
        (
            "1",
            True,
            "aiter_plugin=1 enabled=aklr asks_aklr=false kill_switch=true "
            "config_source=AKLR_sglang_plugin,_AKLR_AITER_PLUGIN=1 eligible_ops=",
        ),
        (
            "capture",
            False,
            "aiter_plugin=capture enabled=none asks_aklr=false kill_switch=false config_source=capture eligible_ops=",
        ),
    ],
)
def test_aiters_account_of_its_providers_is_logged_with_the_start_and_the_process(
    monkeypatch, register_calls, aiter_plugin, caplog, switch, kill_switch, account
):
    """What a launcher reads to know that aiter asks AKLR in this process of this start: a server whose scheduler
    never got AKLR_AITER_PLUGIN logs no such line, and one behind aiter's kill switch says so and still starts."""
    aiter_plugin.kill_switch = kill_switch
    monkeypatch.setattr(plugin.importlib, "import_module", lambda name: SimpleNamespace(SOURCE="capture"))
    monkeypatch.setenv("AKLR_AITER_PLUGIN", switch)
    monkeypatch.setenv("AKLR_BOOT_ID", "g1-on")
    plugin.register()
    assert provider_lines(caplog) == [
        f"aklr aiter_provider status; boot_id=g1-on role=engine pid={os.getpid()} {account}"
    ]


def test_an_aiter_without_a_plugin_interface_is_logged_as_absent(monkeypatch, register_calls, caplog):
    monkeypatch.setitem(sys.modules, "aiter", ModuleType("aiter"))
    monkeypatch.setenv("AKLR_AITER_PLUGIN", "1")
    plugin.register()
    assert provider_lines(caplog) == [
        f"aklr aiter_provider status; boot_id=- role=engine pid={os.getpid()} "
        "aiter_plugin=1 enabled=none asks_aklr=false kill_switch=- config_source=absent eligible_ops="
    ]


@pytest.mark.parametrize(
    "env", [{}, {"AKLR_SGLANG_PLUGIN": "1"}, {"AKLR_AITER_PLUGIN": "1", "AKLR_DISABLE": "1"}]
)
def test_a_plugin_that_leaves_aiters_providers_alone_logs_no_account_of_them(
    monkeypatch, register_calls, aiter_plugin, caplog, env
):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    plugin.register()
    assert provider_lines(caplog) == []
    assert aiter_plugin.sources == []


def test_any_other_switch_value_ends_the_process(monkeypatch, register_calls):
    monkeypatch.setenv("AKLR_SGLANG_PLUGIN", "true")
    with pytest.raises(SystemExit, match="AKLR_SGLANG_PLUGIN"):
        plugin.register()


def test_a_plugin_that_cannot_start_ends_the_process(monkeypatch, register_calls):
    """sglang only logs an exception from a plugin."""
    monkeypatch.setenv("AKLR_SGLANG_PLUGIN", "1")

    def install(also=()):
        raise ValueError("broken declaration")

    monkeypatch.setattr(hook, "install", install)
    with pytest.raises(SystemExit, match="broken declaration"):
        plugin.register()
