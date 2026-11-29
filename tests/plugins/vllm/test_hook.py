# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The plugin switch, the routes, and falling back to aiter."""

import importlib
import importlib.metadata
import inspect
import itertools
import pkgutil
import sys
import tomllib
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from packaging.version import Version

import aklr.plugins.vllm as plugin
from aklr.core.platform.env import ENV_AITER_PLUGIN, ENV_DISABLE, ENV_TRACE, ENV_VLLM_PLUGIN
from aklr.core.runtime.dispatch import DispatcherRegistry, FallbackReason
from aklr.plugins.vllm import hook

# at collection, as the plugin does in each worker: importing them declares the routes
importlib.import_module("aklr.plugins.vllm.layers")
importlib.import_module("aklr.plugins.vllm.models")
DECLARED = hook.routes()  # before any test declares its own


def test_the_entry_point_is_the_plugins():
    pyproject = tomllib.loads((Path(__file__).parents[3] / "pyproject.toml").read_text())
    entry = pyproject["project"]["entry-points"]["vllm.general_plugins"]["aklr"]
    assert pkgutil.resolve_name(entry.replace(":", ".")) is plugin.register


def test_no_two_routes_take_one_callee():
    callees = [declared.callee for declared in DECLARED]
    assert callees and len(set(callees)) == len(callees)


def installed_vllm():
    try:
        return hook.vllm_version()
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("vllm is not installed")


def fork_only(declaration):
    """Whether a route is declared on builds of no release alone (vLLM's Kimi-K3.1-Pro image reports
    0.0.0+kk31.020490a.rocm100.rocm100): what it replaces is in that image only, in no vLLM release."""
    return all(Version(v).release == (0, 0, 0) for v in declaration.versions)


def test_every_route_was_tested_on_the_installed_vllm():
    """A new vLLM image needs the routes adapted; the routes of a build of no release stay on that build."""
    installed = installed_vllm()
    assert [
        declared.caller
        for declared in DECLARED
        if installed not in declared.versions and not fork_only(declared)
    ] == []


def parameters(fn):
    # aiter's defaults are aiter's enums, which api modules cannot import
    return [(p.name, p.kind) for p in inspect.signature(fn).parameters.values()]


@pytest.mark.parametrize("declared", DECLARED, ids=[declared.callee for declared in DECLARED])
def test_every_route_takes_its_callees_parameters(declared):
    installed = installed_vllm()
    if fork_only(declared) and installed not in declared.versions:
        pytest.skip(f"{declared.callee} is in the image of {', '.join(declared.versions)} only")
    assert parameters(declared.route) == parameters(pkgutil.resolve_name(declared.callee))


def test_routes_lists_a_route_once_for_each_callee():
    def route(x):
        return x

    hook.vllm_route("aklr_test.caller", "aklr_test.a", "aklr_test.b", versions=("0.0.0.dev1",), group="pair")(
        route
    )
    assert hook.routes()[-2:] == (
        hook.Route("aklr_test.a", "aklr_test.caller", ("0.0.0.dev1",), "pair", route),
        hook.Route("aklr_test.b", "aklr_test.caller", ("0.0.0.dev1",), "pair", route),
    )


@pytest.mark.parametrize(
    ("installed", "release"),
    [("0.33.0rc1.dev910+g4fab5a074", "0.33.0rc1.dev910"), ("0.33.0+rocm7.0", "0.33.0")],
)
def test_only_a_local_label_is_dropped(monkeypatch, installed, release):
    """A development build is not the release it precedes."""
    monkeypatch.setattr(hook, "version", lambda dist: installed)
    assert hook.vllm_version() == release


def caller(x):
    from fake_aiter import callee

    return callee(x)


def other_caller(x):
    from fake_aiter import other

    return other(x)


def both_caller(x):
    from fake_aiter import callee, other

    return callee(x), other(x)


CALLER = f"{__name__}.caller"
OTHER_CALLER = f"{__name__}.other_caller"
UNTESTED = "0.0.0.dev0"
_VERSIONS = itertools.count()


class _Fake:
    """A module ``fake_aiter`` with ``callee`` and ``other``, which ``caller`` and ``other_caller`` look up when
    they run, on a vLLM of a version no other route is declared for: routes declare for the process, so a
    version (and a group) of its own keeps a test's apart."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.installed = f"0.0.{next(_VERSIONS)}"
        self.group = f"paired-{self.installed}"
        self.module = ModuleType("fake_aiter")
        self.module.callee = lambda x: f"aiter({x})"
        self.module.other = lambda x: f"other({x})"
        monkeypatch.setitem(sys.modules, self.module.__name__, self.module)
        monkeypatch.setattr(hook, "version", lambda dist: self.installed)

    def declare(self, route, caller=CALLER, callees=("fake_aiter.callee",), versions=None, group=None):
        versions = (self.installed,) if versions is None else versions
        return hook.vllm_route(caller, *callees, versions=versions, group=group)(route)


@pytest.fixture
def fake(monkeypatch):
    fake = _Fake(monkeypatch)
    yield fake
    hook.uninstall()


def test_a_route_serves(fake):
    fake.declare(lambda x: f"aklr({x})")
    assert hook.install() == ["fake_aiter.callee"]
    assert caller(1) == "aklr(1)"


def test_a_fallback_reason_runs_aiter(fake):
    fake.declare(lambda x: FallbackReason.NOT_MEASURED)
    hook.install()
    assert caller(1) == "aiter(1)"


@pytest.mark.parametrize(
    ("mode", "is_traced"), [("0", False), ("op", False), ("plugin", True), ("all", True)]
)
def test_trace_names_the_route_and_its_result_once(fake, monkeypatch, caplog, mode, is_traced):
    monkeypatch.setenv(ENV_TRACE, mode)
    route = fake.declare(lambda x: f"aklr({x})" if x else FallbackReason.NOT_MEASURED)
    hook.install()
    assert [caller(x) for x in (1, 1, 0, 0)] == ["aklr(1)", "aklr(1)", "aiter(0)", "aiter(0)"]
    lines = [r.message for r in caplog.records if r.name == "aklr.trace.plugin"]
    if not is_traced:
        assert lines == []
        return
    prefix = f"framework=vllm target=fake_aiter.callee route={route.__module__}.{route.__qualname__}"
    assert [line.split(" ", 3)[3] for line in lines] == [
        f"{prefix} result=served reason=-",
        f"{prefix} result=fallback reason=not_measured",
    ]
    assert all(line.startswith("[aklr plugin] pid=") for line in lines)


def test_a_raising_route_raises(fake):
    def boom(x):
        raise RuntimeError("boom")

    fake.declare(boom)
    hook.install()
    with pytest.raises(RuntimeError, match="boom"):
        caller(1)


def test_installing_twice_wraps_once(fake):
    native = fake.module.callee
    fake.declare(lambda x: FallbackReason.NOT_MEASURED)
    hook.install()
    wrapped = fake.module.callee
    hook.install()
    assert fake.module.callee is wrapped
    assert wrapped.__wrapped__ is native
    assert caller(1) == "aiter(1)"


def test_uninstall_puts_the_native_back_and_forgets_the_saved_one(fake):
    native = fake.module.callee
    route = fake.declare(lambda x: f"aklr({x})")
    hook.install()
    assert hook.original(route) is native
    hook.uninstall()
    assert fake.module.callee is native
    with pytest.raises(RuntimeError, match="has not been applied"):
        hook.original(route)


def test_original_names_one_of_several_callees(fake):
    route = fake.declare(
        lambda x: f"aklr({x})", f"{__name__}.both_caller", ("fake_aiter.callee", "fake_aiter.other")
    )
    undeclared = lambda x: x
    callee, other = fake.module.callee, fake.module.other
    hook.install()
    assert both_caller(1) == ("aklr(1)", "aklr(1)")
    assert hook.original(route, "fake_aiter.callee") is callee
    assert hook.original(route, "fake_aiter.other") is other
    with pytest.raises(ValueError, match="select one of its declared callees"):
        hook.original(route)
    with pytest.raises(ValueError, match="undeclared callee fake_aiter.missing"):
        hook.original(route, "fake_aiter.missing")
    with pytest.raises(ValueError, match="route is not declared"):
        hook.original(undeclared)


def test_different_routes_on_aliased_modules_conflict_before_writing(monkeypatch, fake):
    monkeypatch.setitem(sys.modules, "fake_aiter_compat", fake.module)
    native, other_native = fake.module.callee, fake.module.other
    fake.declare(lambda x: f"first({x})")
    fake.declare(lambda x: f"second({x})", callees=("fake_aiter_compat.callee",))
    fake.declare(lambda x: f"aklr_other({x})", OTHER_CALLER, ("fake_aiter.other",))
    with pytest.raises(RuntimeError, match="conflicts with"):
        hook.install()
    assert fake.module.callee is native
    assert fake.module.other is other_native


def test_a_route_untested_on_the_installed_vllm_is_not_hooked(fake):
    fake.declare(lambda x: f"aklr({x})", versions=(UNTESTED,))
    assert hook.install() == []
    assert caller(1) == "aiter(1)"


@pytest.mark.parametrize(
    ("declared", "hooked"),
    [("its_build", True), ("another_build", False), ("every_unreleased_build", False)],
)
def test_a_build_of_no_release_is_told_apart_by_its_label(fake, monkeypatch, declared, hooked):
    """A build of no release (vLLM's Kimi-K3.1-Pro image reports 0.0.0+kk31.020490a.rocm100.rocm100): its
    label names the commit, so a route tested on one such build is not hooked on another."""
    label = fake.installed.rsplit(".", 1)[1]  # the test's own, as its release is
    installed = f"0.0.0+kk31.a{label}"
    versions = {
        "its_build": installed,
        "another_build": f"0.0.0+kk31.b{label}",
        "every_unreleased_build": "0.0.0",
    }
    monkeypatch.setattr(hook, "version", lambda dist: installed)
    fake.declare(lambda x: f"aklr({x})", versions=(versions[declared],))
    hook.install()
    assert caller(1) == ("aklr(1)" if hooked else "aiter(1)")


def test_a_caller_that_does_not_call_the_callee_raises(fake):
    fake.declare(lambda x: x, f"{__name__}.test_a_route_serves")
    with pytest.raises(RuntimeError, match="does not call"):
        hook.install()


@pytest.fixture
def compiler():
    """Dynamo with nothing compiled, before the test and after it."""
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.mark.usefixtures("compiler")
def test_inside_a_compiled_region_the_route_is_not_traced(fake):
    traced = []
    fake.module.callee = lambda x: x * 2
    fake.declare(lambda x: traced.append(x) or x + 10)
    hook.install()
    compiled = torch.compile(lambda x: fake.module.callee(x), backend="eager")
    assert torch.equal(compiled(torch.ones(2)), torch.full((2,), 2.0))
    assert traced == []
    assert torch.equal(fake.module.callee(torch.ones(2)), torch.full((2,), 11.0))


@pytest.mark.parametrize("is_other_tested", [True, False], ids=["both_tested", "one_untested"])
def test_group_members_are_installed_or_skipped_together(fake, is_other_tested):
    fake.declare(lambda x: f"aklr({x})", group=fake.group)
    other_versions = None if is_other_tested else (UNTESTED,)
    fake.declare(
        lambda x: f"aklr_other({x})", OTHER_CALLER, ("fake_aiter.other",), other_versions, fake.group
    )
    installed = hook.install()
    if is_other_tested:
        assert set(installed) == {"fake_aiter.callee", "fake_aiter.other"}
        assert (caller(1), other_caller(1)) == ("aklr(1)", "aklr_other(1)")
    else:
        assert installed == []
        assert (caller(1), other_caller(1)) == ("aiter(1)", "other(1)")


def test_invalid_group_member_leaves_every_binding_native(fake):
    native, other_native = fake.module.callee, fake.module.other
    route = fake.declare(lambda x: f"aklr({x})", group=fake.group)
    fake.declare(lambda x, extra: x, OTHER_CALLER, ("fake_aiter.other",), group=fake.group)
    with pytest.raises(RuntimeError, match="incompatible parameters"):
        hook.install()
    assert fake.module.callee is native
    assert fake.module.other is other_native
    assert (caller(1), other_caller(1)) == ("aiter(1)", "other(1)")
    with pytest.raises(RuntimeError, match="has not been applied"):
        hook.original(route)


@pytest.fixture
def worker(monkeypatch, fake):
    """A fake vLLM module hierarchy with its ``Worker``, under the real plugin bootstrap; what ran, in order."""
    calls = []

    class Worker:
        def init_device(self):
            calls.append("device bound")
            return "bound"

        def compile_or_warm_up_model(self):
            calls.append("vllm warms up")
            return 1.25

        def execute_model(self, step):
            calls.append(step)
            return step

    for name in ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu_worker"):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, child = name.rpartition(".")
        if parent:
            monkeypatch.setattr(sys.modules[parent], child, module, raising=False)
    module.Worker = Worker
    monkeypatch.setattr(DispatcherRegistry, "init_once", lambda self: calls.append("aklr starts"))
    return Worker, calls


@pytest.mark.parametrize(
    ("env", "hooked"),
    [
        ({}, False),
        ({ENV_VLLM_PLUGIN: "0"}, False),
        ({ENV_VLLM_PLUGIN: "1"}, True),
        ({ENV_VLLM_PLUGIN: "1", ENV_DISABLE: "1"}, False),
    ],
    ids=["unset", "0", "1", "1_but_disabled"],
)
def test_only_1_turns_the_routes_on(monkeypatch, worker, fake, env, hooked):
    """The routes hook only with AKLR_VLLM_PLUGIN=1, not with AKLR_DISABLE=1, and only in a
    worker, once its device is bound; vLLM's warmup runs alone."""
    Worker, calls = worker
    fake.declare(lambda x: f"aklr({x})")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    plugin.register()
    assert calls == []
    init_device = Worker.init_device
    plugin.register()
    assert Worker.init_device is init_device
    assert Worker().init_device() == "bound"
    assert caller(1) == ("aklr(1)" if hooked else "aiter(1)")
    installed = fake.module.callee
    assert Worker().init_device() == "bound"
    assert fake.module.callee is installed
    assert Worker().compile_or_warm_up_model() == 1.25
    assert calls == ["device bound", "aklr starts", "device bound", "aklr starts", "vllm warms up"]
    assert Worker().execute_model(step="step") == "step"
    assert calls[-1] == "step"


@pytest.mark.parametrize(
    ("model", "graphs", "sequence_parallel", "left"),
    [
        ("vllm.models.kimi_k3.amd.linear", [5, 10], False, True),
        ("vllm.models.kimi_k3.amd.linear", [], False, False),
        ("vllm.models.kimi_k3.amd.linear", [5, 10], True, False),
        ("vllm.models.deepseek_v2", [5, 10], False, False),
    ],
    ids=[
        "kimi_k3_with_graphs",
        "kimi_k3_without_graphs",
        "kimi_k3_sequence_parallel_prefill",
        "another_model",
    ],
)
def test_aklr_leaves_aiters_providers_once_kimi_k3s_graphs_are_captured(
    monkeypatch, worker, model, graphs, sequence_parallel, left
):
    """vLLM's warm-up captures a worker's CUDA graphs. Kimi-K3's steps past them are bound by the host: AKLR, asked
    by aiter until then, leaves its providers, the others staying; a worker without graphs, or of another model,
    keeps it, and so does one whose vLLM runs the large prefill batches sequence-parallel (Kimi-K3.1's image):
    those eager steps are the GPU's."""
    Worker, _ = worker
    enabled = ["another"]
    if sequence_parallel:
        envs = ModuleType("vllm.envs")
        envs.VLLM_K3_SP_PREFILL = True
        monkeypatch.setitem(sys.modules, "vllm.envs", envs)

    def configure(*, source, enable=()):
        enabled[:] = enable

    aiter = ModuleType("aiter")
    aiter.plugin = SimpleNamespace(status=lambda: {"enabled": tuple(enabled)}, configure=configure)
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setenv(ENV_VLLM_PLUGIN, "1")
    monkeypatch.setenv(ENV_AITER_PLUGIN, "1")
    plugin.register()
    assert enabled == ["aklr", "another"]
    serving = Worker()
    serving.init_device()
    manager = SimpleNamespace(captured_token_counts=lambda: graphs)
    serving.model_runner = SimpleNamespace(
        model=type("Model", (), {"__module__": model})(), cudagraph_manager=manager
    )
    assert serving.compile_or_warm_up_model() == 1.25
    assert enabled == (["another"] if left else ["aklr", "another"])


def test_no_warmup_where_no_route_hooked(monkeypatch, worker, fake):
    """On a vLLM no route was tested on, AKLR leaves vLLM's model runner alone."""
    Worker, calls = worker
    fake.declare(lambda x: f"aklr({x})", versions=(UNTESTED,))
    monkeypatch.setenv(ENV_VLLM_PLUGIN, "1")
    plugin.register()
    Worker().init_device()
    assert Worker().compile_or_warm_up_model() == 1.25
    assert caller(1) == "aiter(1)"
    assert calls == ["device bound", "aklr starts", "vllm warms up"]


def test_uninstalled_routes_are_reinstalled_over_the_current_native(monkeypatch, worker, fake):
    """A new start after ``uninstall`` installs the routes and saves the native callable of then."""
    Worker, _ = worker
    monkeypatch.setenv(ENV_VLLM_PLUGIN, "1")
    route = fake.declare(lambda x: f"aklr({x})")
    native = fake.module.callee
    plugin.register()
    Worker().init_device()
    assert caller(1) == "aklr(1)"
    assert hook.original(route) is native
    hook.uninstall()
    assert fake.module.callee is native

    def next_native(x):
        return f"next_aiter({x})"

    fake.module.callee = next_native
    plugin.register()
    Worker().init_device()
    assert caller(1) == "aklr(1)"
    assert hook.original(route) is next_native
    wrapped = fake.module.callee
    assert wrapped.__wrapped__ is next_native
    Worker().init_device()
    assert fake.module.callee is wrapped


def test_any_other_switch_value_ends_the_process(monkeypatch, worker):
    monkeypatch.setenv(ENV_VLLM_PLUGIN, "true")
    with pytest.raises(SystemExit, match=ENV_VLLM_PLUGIN):
        plugin.register()


def test_capture_only_aiter_routing_ends_the_process(monkeypatch, aiter_plugin):
    """AKLR_AITER_PLUGIN=capture is the sglang plugin's (its decode graph captures): vLLM's plugin neither
    enables AKLR for every call nor leaves it off silently."""
    monkeypatch.setenv(ENV_AITER_PLUGIN, "capture")
    aiter_plugin.configure(source="framework", enable=["other"])
    with pytest.raises(SystemExit, match="no capture-only mode"):
        plugin.register()
    assert aiter_plugin.status()["enabled"] == ("other",)
