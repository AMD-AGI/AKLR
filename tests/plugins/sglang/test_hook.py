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
from packaging.version import Version

import aklr.plugins.sglang as plugin
from aklr.core.contract.locate import op_packages
from aklr.core.runtime.dispatch import SGLANG_HOOKED_METHOD, FallbackReason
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
    for module in ("aiter_capture", "aiter_gemm"):  # the plugin imports these routes apart
        importlib.import_module(f"aklr.plugins.sglang.{module}")
    assert [r.target for r in hook.routes() if hook.sglang_version_matches("99.0", r.versions)] == []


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
    registry.HookType = SimpleNamespace(AROUND="around", AFTER="after")
    registry.HookRegistry = SimpleNamespace(register=lambda *args: registered.append(args))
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
        registry = ModuleType("sglang.srt.plugins.hook_registry")
        registry.HookType = SimpleNamespace(AROUND="around", AFTER="after")
        registry.HookRegistry = SimpleNamespace(register=self.register)
        monkeypatch.setitem(sys.modules, registry.__name__, registry)
        monkeypatch.setattr(hook, "version", lambda dist: self.installed)

    def register(self, target, step, kind) -> None:
        if kind == "after":  # what the process that runs the model does once sglang applied the hooks
            assert target == SGLANG_HOOKED_METHOD
            self.start_the_model = lambda: step(None)
        else:
            self.registered.append((target, step, kind))

    def declare(self, route, target: str = TARGET, **options):
        return hook.sglang_route(target, versions=(self.installed,), **options)(route)

    def install(self):
        """The wrapper install() hooks TARGET with."""
        hook.install()
        (around,) = [w for t, w, kind in self.registered if t == TARGET and kind == "around"]
        return around


@pytest.fixture
def hooks(monkeypatch):
    return _Hooks(monkeypatch)


def test_a_route_serves(hooks):
    hooks.declare(lambda x: f"aklr({x})")
    assert hooks.install()(original, 1) == "aklr(1)"


def test_a_fallback_reason_runs_sglang(hooks):
    hooks.declare(lambda x: FallbackReason.NOT_MEASURED)
    assert hooks.install()(original, 1) == "sglang(1)"


@pytest.mark.parametrize("is_enabled", [True, False])
def test_the_process_that_runs_the_model_names_the_hooks_it_serves_through(
    hooks, monkeypatch, caplog, aiter_plugin, is_enabled
):
    """What a launcher reads to know that AKLR serves the model, and that aiter asks AKLR in that process."""
    provider.enable("test")
    aiter_plugin.kill_switch = not is_enabled
    hooks.declare(lambda x: f"aklr({x})")
    hooks.install()
    monkeypatch.setattr(sys.modules[__name__], "original", lambda x: "sglang's wrapper")
    caplog.set_level("ERROR", logger=hook.__name__)  # sglang's log level: the line shows at any
    hooks.start_the_model()
    assert caplog.messages[-1] == (
        f"aklr applied 1 sglang hooks on sglang {hooks.installed}; pid={os.getpid()} "
        f"aiter_asks_aklr={str(is_enabled).lower()} targets={TARGET}"
    )


def test_a_hook_sglang_did_not_apply_ends_the_process(hooks):
    """sglang only logs it, and would serve that target with its own code."""
    hooks.declare(lambda x: f"aklr({x})")
    hooks.install()
    with pytest.raises(RuntimeError, match=f"did not apply the hooks of {TARGET}"):
        hooks.start_the_model()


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


def test_a_sglang_without_the_method_aklr_starts_after_raises(hooks, monkeypatch):
    monkeypatch.setattr(hook, "SGLANG_HOOKED_METHOD", f"{__name__}.missing")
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
    monkeypatch.setattr(hook, "install", lambda: calls.append("install"))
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
    routes = [f"aklr.plugins.sglang.{module}" for module in ("x.y.api", "aiter_gemm", "weight_epoch")]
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
    monkeypatch.setattr(plugin.importlib, "import_module", lambda name: SimpleNamespace(SOURCE=name))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    plugin.register()
    assert register_calls[0] == "compat sglang"


def test_any_other_switch_value_ends_the_process(monkeypatch, register_calls):
    monkeypatch.setenv("AKLR_SGLANG_PLUGIN", "true")
    with pytest.raises(SystemExit, match="AKLR_SGLANG_PLUGIN"):
        plugin.register()


def test_a_plugin_that_cannot_start_ends_the_process(monkeypatch, register_calls):
    """sglang only logs an exception from a plugin."""
    monkeypatch.setenv("AKLR_SGLANG_PLUGIN", "1")

    def install():
        raise ValueError("broken declaration")

    monkeypatch.setattr(hook, "install", install)
    with pytest.raises(SystemExit, match="broken declaration"):
        plugin.register()
