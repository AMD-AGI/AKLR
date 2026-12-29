# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The plugin switch, the routes, and falling back to aiter."""

import importlib
import importlib.metadata
import importlib.util
import inspect
import itertools
import json
import pkgutil
import sys
import threading
import tomllib
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from packaging.version import Version

import aklr.plugins.vllm as plugin
from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.platform import env
from aklr.core.runtime.dispatch import DispatcherRegistry, FallbackReason
from aklr.plugins.aiter import provider as aiter_provider
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.aside import standing_aside, vllms_own
from aklr.plugins.vllm.models.kimi_k3 import prefill_ar
from aklr.plugins.vllm.models.kimi_k3.kda_pre.contract import KIMI_K3_KDA_PRE, KIMI_K3_KDA_PRE_FP8
from aklr.plugins.vllm.models.kimi_k3.layer_post import api as layer_kernels
from aklr.plugins.vllm.models.kimi_k3.layer_post import failstop as layer_fail_stop
from aklr.plugins.vllm.models.kimi_k3.layer_post.api import (
    Plan,
    aiter_moe_choice,
    batched_referee,
    calls_of,
    check_verdict,
    first_gemm_gaps,
    graph_route,
    in_projection,
    layer_check,
    linear_by_rows,
    moe_bounds,
    reference_moe,
    reference_rows,
    reference_stream,
    repeated_layer,
    repeats,
    served_rows,
    step_reason,
    step_verdict,
    uncommitted_reason,
)
from aklr.plugins.vllm.models.kimi_k3.layer_post.contract import KIMI_K3_LAYER_POST
from aklr.plugins.vllm.models.kimi_k3.mla_front.contract import KIMI_K3_MLA_FRONT
from tests.op_case import OpCase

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
    """A new vLLM image needs the routes adapted; the routes of a build of no release stay on that build, and on
    a build of no release that a route was tested on (vLLM's Kimi-K3.1-Pro image) the routes of releases alone
    stay off: what they replace is that build's own code."""
    installed = installed_vllm()
    is_tested_build = not any(Version(installed).release) and any(installed in d.versions for d in DECLARED)
    assert [
        declared.caller
        for declared in DECLARED
        if installed not in declared.versions and not fork_only(declared) and not is_tested_build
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


@pytest.mark.parametrize(
    ("installed", "declared", "hooked"),
    [
        ("0.0.0+fork.1a2b3c4.rocm100", "0.0.0+fork.1a2b3c4.rocm100", True),
        ("0.0.0+fork.5d6e7f8.rocm100", "0.0.0+fork.3c4d5e6.rocm100", False),
        ("0.0.0+fork.9a0b1c2.rocm100", "0.0.0", False),
    ],
    ids=["its_build", "another_build", "every_unreleased_build"],
)
def test_a_build_of_no_release_is_told_apart_by_its_label(fake, monkeypatch, installed, declared, hooked):
    """A build of no release (vLLM's Kimi-K3.1-Pro image reports 0.0.0+kk31.020490a.rocm100.rocm100): its
    label names the commit, so a route tested on one such build is not hooked on another. Each case declares a
    build of its own: declarations outlive a test, and one build's two routes on a callee would conflict."""
    monkeypatch.setattr(hook, "version", lambda dist: installed)
    assert hook.vllm_version() == installed
    fake.declare(lambda x: f"aklr({x})", versions=(declared,))
    hook.install()
    assert caller(1) == ("aklr(1)" if hooked else "aiter(1)")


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
# from 0.0.1: 0.0.0 is declared by test_a_build_of_no_release_is_told_apart_by_its_label
_VERSIONS = itertools.count(1)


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


def test_in_a_block_vllm_runs_on_its_own_no_route_is_entered_or_traced(fake, monkeypatch, caplog):
    """A route that hands a whole step to vLLM opens ``standing_aside``: a hooked call made in the block on this
    thread is vLLM's own at once, its route not entered and no decision traced, whatever the trace is set to. The
    routes are asked again after the block, a nested one and one that raises, and on another thread meanwhile."""
    monkeypatch.setenv("AKLR_TRACE", "plugin")
    entered, elsewhere = [], []

    def route(x):
        entered.append(x)
        return f"aklr({x})"

    fake.declare(route)
    hook.install()
    with standing_aside():
        assert caller(1) == "aiter(1)"
        with standing_aside():
            assert caller(2) == "aiter(2)"
        assert caller(3) == "aiter(3)"
        other = threading.Thread(target=lambda: elsewhere.append(caller("another thread")))
        other.start()
        other.join()
    assert entered == ["another thread"] and elsewhere == ["aklr(another thread)"]
    assert len([r for r in caplog.records if r.name == "aklr.trace.plugin"]) == 1
    assert caller(4) == "aklr(4)"
    with pytest.raises(RuntimeError, match="in the block"), standing_aside():
        raise RuntimeError("in the block")
    assert caller(5) == "aklr(5)" and entered == ["another thread", 4, 5]


@pytest.mark.parametrize(
    ("mode", "is_traced"), [("", False), ("0", False), ("op", False), ("plugin", True), ("all", True)]
)
def test_trace_names_the_route_and_its_result_once(fake, monkeypatch, caplog, mode, is_traced):
    monkeypatch.setenv("AKLR_TRACE", mode)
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


def test_a_caller_that_does_not_call_the_callee_raises(fake):
    fake.declare(lambda x: x, f"{__name__}.test_a_route_serves")
    with pytest.raises(RuntimeError, match="does not call"):
        hook.install()


def partial_caller(x):
    """A caller that hands the callee on, bound to its first argument, as vLLM 0.35.0's ``ReplicatedLinear.forward``
    hands its linear method's ``apply`` to ``apply_flattened``."""
    import functools

    import fake_aiter

    return functools.partial(fake_aiter.callee)(x)


def test_a_caller_that_hands_the_callee_on_through_functools_partial_is_hooked(fake):
    fake.declare(lambda x: f"aklr({x})", f"{__name__}.partial_caller")
    assert hook.install() == ["fake_aiter.callee"]
    assert partial_caller(1) == "aklr(1)"


def replaced_caller(x):
    """What another package leaves under a caller's name when it wraps it without functools.wraps."""
    return caller(x)


@pytest.mark.parametrize(
    ("caller_name", "route", "refused"),
    [
        (CALLER, lambda x: FallbackReason.NO_WORKLOAD, None),
        (
            f"{__name__}.replaced_caller",
            lambda x: FallbackReason.NO_WORKLOAD,
            "replaced_caller does not call callee",
        ),
        (CALLER, lambda x, y: FallbackReason.NO_WORKLOAD, "fake_aiter.callee takes ['x'], not ['x', 'y']"),
        ("no_such_package.caller", lambda x: FallbackReason.NO_WORKLOAD, "No module named 'no_such_package'"),
    ],
    ids=[
        "a_caller_that_calls_it",
        "a_caller_another_package_replaced",
        "other_parameters",
        "a_caller_that_is_not_there",
    ],
)
def test_a_route_on_vllms_graph_machinery_the_installer_would_refuse_is_not_declared(
    fake, monkeypatch, caplog, caller_name, route, refused
):
    """The installer refuses a route whose caller's source does not call the callee by name, or whose parameters
    are not the callee's, and the worker dies of it: a served start lost all eight workers to a route declared
    on GPUModelRunner.execute_model, which a step-log patch had replaced by a closure of its own by then. The
    layer kernels' two routes on vLLM's graph machinery serve no op, and vLLM without them is a working server:
    they read what the installer will read, the same way, and a route it would refuse is not declared and says
    why. With no vLLM at all (these tests' process) the route is declared as any other, and installs by its
    versions."""
    caplog.set_level("WARNING")
    find_spec = importlib.util.find_spec
    with monkeypatch.context() as no_vllm:
        no_vllm.delitem(sys.modules, "vllm", raising=False)
        no_vllm.setattr(
            importlib.util,
            "find_spec",
            lambda name, *args: None if name == "vllm" else find_spec(name, *args),
        )
        anywhere = graph_route("no_such_package.caller", "fake_aiter.callee")(lambda x: None)
    assert anywhere in [declared.route for declared in hook.routes()]
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    assert graph_route(caller_name, "fake_aiter.callee")(route) is route
    assert (route in [declared.route for declared in hook.routes()]) is (refused is None)
    lines = [r.getMessage() for r in caplog.records if "is not declared on this vLLM" in r.getMessage()]
    assert len(lines) == (refused is not None) and all(refused in line for line in lines)
    hook.install()
    assert caller(1) == "aiter(1)"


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
    monkeypatch.setattr(plugin.compat, "apply", lambda framework: None)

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
        ({"AKLR_VLLM_PLUGIN": "0"}, False),
        ({"AKLR_VLLM_PLUGIN": "1"}, True),
        ({"AKLR_VLLM_PLUGIN": "1", "AKLR_DISABLE": "1"}, False),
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
    monkeypatch.setenv("AKLR_VLLM_PLUGIN", "1")
    monkeypatch.setenv("AKLR_AITER_PLUGIN", "1")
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
    monkeypatch.setenv("AKLR_VLLM_PLUGIN", "1")
    plugin.register()
    Worker().init_device()
    assert Worker().compile_or_warm_up_model() == 1.25
    assert caller(1) == "aiter(1)"
    assert calls == ["device bound", "aklr starts", "vllm warms up"]


def test_uninstalled_routes_are_reinstalled_over_the_current_native(monkeypatch, worker, fake):
    """A new start after ``uninstall`` installs the routes and saves the native callable of then."""
    Worker, _ = worker
    monkeypatch.setenv("AKLR_VLLM_PLUGIN", "1")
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
    monkeypatch.setenv("AKLR_VLLM_PLUGIN", "true")
    with pytest.raises(SystemExit, match="AKLR_VLLM_PLUGIN"):
        plugin.register()


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"AKLR_DISABLE": "1"},
        {"AKLR_VLLM_PLUGIN": "1", "AKLR_DISABLE": "1"},
        {"AKLR_AITER_PLUGIN": "1", "AKLR_DISABLE": "1"},
        {"AKLR_VLLM_PLUGIN": "1"},
        {"AKLR_AITER_PLUGIN": "1"},
    ],
    ids=["unset", "disabled", "plugin-disabled", "aiter-disabled", "plugin", "aiter"],
)
def test_the_compat_patches_apply_with_aklr_on_or_off(monkeypatch, worker, env):
    """The patches apply whatever the AKLR switches say; AKLR_COMPAT_PATCHES=none is the stock baseline."""
    applied = []
    monkeypatch.setattr(plugin.compat, "apply", applied.append)
    monkeypatch.setattr("aklr.plugins.aiter.provider.enable", lambda source: None)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    plugin.register()
    assert applied == ["vllm"]


def test_capture_only_aiter_routing_ends_the_process(monkeypatch, aiter_plugin):
    """AKLR_AITER_PLUGIN=capture is the sglang plugin's (its decode graph captures): vLLM's plugin neither
    enables AKLR for every call nor leaves it off silently."""
    monkeypatch.setenv("AKLR_AITER_PLUGIN", "capture")
    aiter_plugin.configure(source="framework", enable=["other"])
    with pytest.raises(SystemExit, match="no capture-only mode"):
        plugin.register()
    assert aiter_plugin.status()["enabled"] == ("other",)


# Kimi-K3's and Kimi-K3.1's decoder layers on the two layer kernels (models/kimi_k3/layer_post)


def test_the_layer_kernels_take_the_decoders_forward_on_the_vllms_their_layers_are_in():
    """The layer kernels run the decoder's layer loop, so their route is the forward vLLM's model class calls, on
    the vLLMs whose layers they are built for: the Kimi-K3.1 image, and the releases Kimi-K3's recipe runs."""
    callee = "vllm.models.kimi_k3.amd.linear.KimiLinearModel.forward"
    (declaration,) = [d for d in DECLARED if d.callee == callee]
    assert declaration.caller == "vllm.models.kimi_k3.amd.linear.KimiLinearForCausalLM.forward"
    assert declaration.versions == ("0.0.0+kk31.020490a.rocm100.rocm100", "0.34.0", "0.35.0", "0.36.0")


def test_the_layer_kernels_routes_on_vllms_graph_machinery_are_on_the_kimi_k31_image_alone():
    """The two routes on vLLM's graph machinery are there for the Kimi-K3.1 image's sequence-parallel prefill,
    which vLLM 0.34.0 has not: Kimi-K3's graphs stay vLLM's. A vLLM whose graph machinery the installer would
    refuse them on has neither declared (``graph_route``)."""
    graphs = [d for d in DECLARED if d.callee.startswith(f"{GRAPHS}.")]
    if not graphs:
        pytest.skip("no route on vLLM's graph machinery on this vLLM")
    assert all(d.versions == ("0.0.0+kk31.020490a.rocm100.rocm100",) and fork_only(d) for d in graphs)


def verify_step(requests=1, window=5, **changes):
    """vLLM's KDA metadata of a decode step of ``requests`` requests verifying ``window`` tokens each."""
    step = {
        "spec_sequence_masks": torch.ones(window * requests, dtype=torch.bool),
        "num_prefills": 0,
        "num_decodes": 0,
        "num_spec_decodes": requests,
        "spec_state_indices_tensor": torch.zeros((requests, window), dtype=torch.int32),
        "uniform_spec_sequence_length": window,
    }
    return SimpleNamespace(**(step | changes))


@pytest.mark.parametrize(
    ("metadata", "rows", "is_served"),
    [
        (verify_step(), 5, True),
        (verify_step(requests=2), 10, True),
        (None, 5, False),
        (verify_step(spec_sequence_masks=None), 5, False),
        (verify_step(num_prefills=1), 5, False),
        (verify_step(num_decodes=1), 5, False),
        (verify_step(num_spec_decodes=0), 5, False),
        (verify_step(uniform_spec_sequence_length=None), 5, False),
        (verify_step(requests=2), 5, False),
        (verify_step(), 10, False),
    ],
    ids=[
        "one_request",
        "two_requests",
        "no_kda_metadata",
        "plain_decodes",
        "with_a_prefill",
        "with_a_plain_decode",
        "no_request",
        "requests_of_different_lengths",
        "more_requests_than_rows",
        "padded_rows",
    ],
)
def test_the_layer_kernels_take_whole_requests_of_one_length_alone(metadata, rows, is_served):
    """The layer kernels' step is a speculative verify step of whole requests of one length that fill its rows
    (vLLM's own test of the steps its layer kernels serve); anything else is vLLM's forward."""
    assert (step_reason(metadata, rows) is None) is is_served


# Kimi-K3.1 on one rank of TP8 as the daily recipe served it (--max-num-seqs 48, four drafts, as Kimi-K3's recipe has):
# its shapes, and the KDA states as the first served run logged them, (48, 12, 128, 128) float32 with strides
# (5040704, 16384, 128, 1). Kimi-K3.1's recipe now has six drafts: K31_WINDOW.
HIDDEN, HEADS, HEAD_DIM, LATENT, EXPERTS, INTER, SHARED_INTER = 7168, 12, 128, 3584, 896, 384, 768
LAYERS, BLOCK_LAYERS, WINDOW, SLOTS, BLOCK_BYTES = 93, 12, 5, 48, 20162816
K31_WINDOW = 7
PROJ = HEADS * HEAD_DIM
# the layers whose attention is KDA: every layer but each fourth and the last
KDA_LAYERS = frozenset(i for i in range(LAYERS) if (i + 1) % 4 and i != LAYERS - 1)


def weight(*shape, dtype=torch.bfloat16):
    """A parameter as vLLM holds it: memory of its own, reserved and never touched."""
    return torch.nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)


def kda_states(recurrent_dtype=torch.float32, recurrent_offset=0, offset=0, window=WINDOW):
    """A KDA layer's (convolution state, recurrent states) as vLLM binds them: two views of one pool of a block row
    a slot, BLOCK_BYTES apart, a slot's convolution state (window + 2 inputs of q|k|v channels, bf16) followed by its
    recurrent states (a (128, 128) state a head), ``recurrent_offset`` bytes later than vLLM puts them; the layer's
    page ``offset`` bytes later in the block row."""
    pool = torch.empty(SLOTS * BLOCK_BYTES, dtype=torch.uint8)
    page, conv_bytes = 37 * 4096 + offset, (window + 2) * 3 * PROJ * 2
    conv = pool.view(torch.bfloat16).as_strided(
        (SLOTS, window + 2, 3 * PROJ), (BLOCK_BYTES // 2, 3 * PROJ, 1), page // 2
    )
    size = torch.empty((), dtype=recurrent_dtype).element_size()
    recurrent = pool.view(recurrent_dtype).as_strided(
        (SLOTS, HEADS, HEAD_DIM, HEAD_DIM),
        (BLOCK_BYTES // size, HEAD_DIM * HEAD_DIM, HEAD_DIM, 1),
        (page + conv_bytes + recurrent_offset) // size,
    )
    return conv, recurrent


def served_model(states, requests=1, window=WINDOW):
    """(Kimi-K3.1's decoder on one rank as the route reads it, the route's plan of it, the KDA metadata by layer
    of a verify step of ``requests`` requests of ``window`` tokens): every layer's weights at their shapes (one set
    stands for every layer's), its place in the attention-residual bank, and the KDA layers' ``states``; a
    request's slots are a row of vLLM's table."""
    experts = SimpleNamespace(
        w13_weight=weight(EXPERTS, 2 * INTER, LATENT // 2, dtype=torch.uint8),
        w2_weight=weight(EXPERTS, LATENT, INTER // 2, dtype=torch.uint8),
        w13_weight_scale=weight(EXPERTS * 2 * INTER, LATENT // 32, dtype=torch.uint8),
        # aiter's shuffle_scale pads the columns to 8
        w2_weight_scale=weight(EXPERTS * LATENT, -(-(INTER // 32) // 8) * 8, dtype=torch.uint8),
    )
    experts.w13_weight.data = experts.w13_weight.data.view(torch.float4_e2m1fn_x2)
    experts.w2_weight.data = experts.w2_weight.data.view(torch.float4_e2m1fn_x2)
    mlp = SimpleNamespace(
        gate=SimpleNamespace(
            weight=weight(EXPERTS, HIDDEN), e_score_correction_bias=weight(EXPERTS, dtype=torch.float32)
        ),
        routed_expert_down_proj=SimpleNamespace(weight=weight(LATENT, HIDDEN)),
        shared_experts=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=weight(2 * SHARED_INTER, HIDDEN)),
            down_proj=SimpleNamespace(weight=weight(HIDDEN, SHARED_INTER)),
        ),
        routed_expert_norm=SimpleNamespace(weight=weight(LATENT)),
        # replicated: the route hands this rank's rows over
        routed_expert_up_proj=SimpleNamespace(weight=weight(HIDDEN, LATENT)),
        routed_output_transform=SimpleNamespace(row_sharded=False),
        experts=experts,
    )
    kda = SimpleNamespace(
        prefix="kda",
        in_proj_qkvgfab=SimpleNamespace(weight=weight(-(-(4 * PROJ + HEAD_DIM + HEADS) // 16) * 16, HIDDEN)),
        f_b_proj=SimpleNamespace(weight=weight(PROJ, HEAD_DIM)),
        conv1d=SimpleNamespace(weight=weight(3 * PROJ, 1, 4, dtype=torch.float32)),
        A_log=weight(HEADS, dtype=torch.float32),
        dt_bias=weight(PROJ, dtype=torch.float32),
        o_norm=SimpleNamespace(weight=weight(HEAD_DIM)),
        o_proj=SimpleNamespace(weight=weight(HIDDEN, PROJ)),
        kv_cache=states,
    )
    dsa = SimpleNamespace(prefix="dsa", o_proj=kda.o_proj)

    def layer(i):
        written = -(-i // BLOCK_LAYERS)  # the bank rows written before layer i
        return SimpleNamespace(
            self_attn=kda if i in KDA_LAYERS else dsa,
            mlp=mlp,
            is_block_write_layer=i % BLOCK_LAYERS == 0,
            prev_valid_blocks=written,
            block_write_idx=written,
            self_attention_res_proj=SimpleNamespace(weight=weight(1, HIDDEN)),
            self_attention_res_norm=SimpleNamespace(weight=weight(HIDDEN)),
            input_layernorm=SimpleNamespace(weight=weight(HIDDEN)),
            mlp_res_proj=SimpleNamespace(weight=weight(1, HIDDEN)),
            mlp_res_norm=SimpleNamespace(weight=weight(HIDDEN)),
            post_attention_layernorm=SimpleNamespace(weight=weight(HIDDEN)),
        )

    model = SimpleNamespace(
        layers=[layer(i) for i in range(LAYERS)],
        end_layer=LAYERS,
        config=SimpleNamespace(hidden_size=HIDDEN, attn_res_block_size=BLOCK_LAYERS),
    )
    table = torch.zeros((SLOTS, window), dtype=torch.int32)
    table[:requests] = torch.arange(1, requests * window + 1).view(requests, window)
    step = verify_step(
        requests,
        window,
        spec_state_indices_tensor=table[:requests],
        num_accepted_tokens=torch.ones(SLOTS, dtype=torch.int32)[:requests],
    )
    return model, Plan(KDA_LAYERS - {0}, 1e-5, -5.0, kda.prefix), {kda.prefix: step}


class KeyedOp:
    """An op as its dispatcher answers one rank: the contract's own dispatch key reads the call and is matched
    against the Points of the contract's committed schemas, of which ``asked`` holds the ones served; nothing is
    launched."""

    def __init__(self, contract, name):
        self.__name__, self.asked, self.calls = name, set(), []
        codec = FastKeyCodec.from_contract(contract)
        self.key, self.match = FastKeyFnGenerator(codec, torch.device("cpu")).generate(), codec.match_key
        self.points = set()
        for path in committed_schema_paths(op_dir(contract.op_package)):
            data = json.loads(path.read_text())
            if data["contract_id"] != contract.contract_id:
                continue  # another contract of the op's
            for workload in data["workloads"]:
                point = contract.point_from_json(data, workload["axes"])
                self.points.add(codec.match_key(codec.to_fast_key(point)))

    def serving(self, **call):
        self.calls.append(call)
        key = self.key(call)
        if key is None:
            return FallbackReason.OUT_OF_CONTRACT
        if self.match(key) not in self.points:
            return FallbackReason.NO_WORKLOAD
        self.asked.add(self.match(key))
        return SimpleNamespace(misc={"module_name": f"{self.__name__}.kernel"})


@pytest.fixture
def keyed_ops(monkeypatch):
    """The two layer ops answering by their dispatch keys: (kimi_k3_kda_pre, kimi_k3_layer_post)."""
    ops = KeyedOp(KIMI_K3_KDA_PRE, "kimi_k3_kda_pre"), KeyedOp(KIMI_K3_LAYER_POST, "kimi_k3_layer_post")
    monkeypatch.setattr(layer_kernels, "kimi_k3_kda_pre", ops[0])
    monkeypatch.setattr(layer_kernels, "kimi_k3_layer_post", ops[1])
    return ops


@pytest.fixture
def keyed_fp8(monkeypatch):
    """kimi_k3_kda_pre_fp8 answering by its dispatch key."""
    op = KeyedOp(KIMI_K3_KDA_PRE_FP8, "kimi_k3_kda_pre_fp8")
    monkeypatch.setattr(layer_kernels, "kimi_k3_kda_pre_fp8", op)
    return op


# the linear method and GEMM vLLM 0.34.0 runs Kimi-K3's in_proj_qkvgfab on under the daily recipe's
# fp8_per_channel, with aiter's tuned table for its rows
PTPC, PRESHUFFLED = "Fp8PtpcOnlineLinearMethod", "AiterPreshuffledPerTokenFp8ScaledMMLinearKernel"
IN_ROWS = -(-(4 * PROJ + HEAD_DIM + HEADS) // 16) * 16


def fp8_in_projection(method=PTPC, kernel=PRESHUFFLED, scale_shape=(IN_ROWS, 1)):
    """vLLM's in_proj_qkvgfab quantized online: ``method`` holds the weight float8_e4m3fn for its GEMM ``kernel``
    (aiter's preshuffled one: in shuffle_weight's 16 x 16 tiles, which nothing on the tensor says) and a float32
    scale a row."""
    gemm = type(kernel, (), {})()
    return SimpleNamespace(
        weight=weight(IN_ROWS, HIDDEN, dtype=torch.float8_e4m3fn),
        weight_scale=weight(*scale_shape, dtype=torch.float32),
        input_scale=None,
        quant_method=type(method, (), {"fp8_linear": gemm})(),
    )


@pytest.mark.parametrize(
    ("change", "taken"),
    [
        ({}, True),
        ({"kernel": "AiterPerTokenFp8ScaledMMLinearKernel"}, False),
        ({"kernel": "ROCmFP8ScaledMMLinearKernel"}, False),
        ({"method": "Fp8PerTensorOnlineLinearMethod"}, False),
        ({"scale_shape": (1,)}, False),
    ],
    ids=["fp8_per_channel_preshuffled", "row_major_gemm", "torch_gemm", "per_tensor", "one_scale"],
)
def test_an_fp8_per_channel_in_projection_is_the_fp8_ops_as_vllm_holds_it(change, taken):
    """kimi_k3_kda_pre_fp8 takes vLLM's fp8_per_channel in-projection on aiter's preshuffled per-token GEMM (the
    daily recipe's): the weight vLLM holds, marked as shuffle_weight's tiles on a view of it (vLLM's own tensor
    is left as it is), and its row scales. Another fp8 linear (another GEMM's weight layout, another
    quantization) is neither op's: the reason names it."""
    linear = fp8_in_projection(**change)
    operands = in_projection(SimpleNamespace(in_proj_qkvgfab=linear))
    if not taken:
        assert isinstance(operands, str) and "float8_e4m3fn" in operands
        return
    assert set(operands) == {"in_weight", "in_scale"} and operands["in_scale"] is linear.weight_scale
    assert operands["in_weight"].data_ptr() == linear.weight.data_ptr() and operands["in_weight"].is_shuffled
    assert operands["in_weight"].dtype == torch.float8_e4m3fn and not hasattr(linear.weight, "is_shuffled")


def test_a_bf16_in_projection_is_the_bf16_ops():
    """vLLM's unquantized in-projection is kimi_k3_kda_pre's, its weight as vLLM holds it."""
    linear = SimpleNamespace(weight=weight(IN_ROWS, HIDDEN))
    assert in_projection(SimpleNamespace(in_proj_qkvgfab=linear)) == {"in_weight": linear.weight}


def test_an_fp8_per_channel_kda_layers_calls_are_the_fp8_ops_points(keyed_ops, keyed_fp8):
    """Kimi-K3's daily recipe has vLLM quantize every KDA layer's in-projection fp8 per channel: a one-request step,
    whose KDA layers run the KDA launch, asks kimi_k3_kda_pre_fp8 about each of them, the 15 layer variants at the
    step's rows, its committed schemas' Points, handed vLLM's own weight and scales, nothing copied;
    kimi_k3_kda_pre is asked nothing."""
    kda_pre, layer_post = keyed_ops
    model, plan, metadata = served_model(kda_states())
    linear = fp8_in_projection()
    model.layers[1].self_attn.in_proj_qkvgfab = linear
    verdict = step_verdict(model, plan, metadata, WINDOW, 3, torch.device("cpu"), torch.bfloat16)
    assert verdict == (None, "", ("kimi_k3_kda_pre_fp8", "kimi_k3_layer_post"))
    assert kda_pre.calls == [] and len(keyed_fp8.calls) == len(plan.kda)
    assert keyed_fp8.asked == keyed_fp8.points and len(keyed_fp8.asked) == 15
    call = keyed_fp8.calls[0]
    assert (
        call["in_weight"].data_ptr() == linear.weight.data_ptr() and call["in_scale"] is linear.weight_scale
    )


@pytest.mark.parametrize("window", [WINDOW, K31_WINDOW], ids=["four_drafts", "six_drafts"])
def test_every_layers_calls_are_points_at_the_served_arms_states(keyed_ops, window):
    """vLLM binds a KDA layer its convolution state and its recurrent states as two views of one pool, a slot's
    convolution state right before its recurrent states, and AKLR's dispatch key declines a call whose written
    tensor shares its bytes' range with another tensor, whatever their strides (the first served run handed every
    step back for it). kimi_k3_kda_pre takes the pool's rows as one tensor: at the logged layouts every layer's
    calls of a one-request verify step are Points of the committed schemas, the 15 layer variants of each op at
    the step's rows (Kimi-K3's recipe's four drafts, and Kimi-K3.1's six), and the op is handed vLLM's own memory,
    nothing copied."""
    kda_pre, layer_post = keyed_ops
    conv, recurrent = kda_states(window=window)
    model, plan, metadata = served_model((conv, recurrent), window=window)
    reason, why, packages = step_verdict(
        model, plan, metadata, window, 3, torch.device("cpu"), torch.bfloat16
    )
    assert (reason, why, packages) == (None, "", ("kimi_k3_kda_pre", "kimi_k3_layer_post"))
    assert kda_pre.asked < kda_pre.points and len(kda_pre.asked) == 15
    assert layer_post.asked < layer_post.points and len(layer_post.asked) == 15
    states = kda_pre.calls[0]["states"]
    slot_rows = HEADS * (3 * (window + 2) + 2 * HEAD_DIM)
    assert states.data_ptr() == conv.data_ptr() and states.dtype == torch.bfloat16
    assert (tuple(states.shape), states.stride()) == (
        (SLOTS, slot_rows, HEAD_DIM),
        (BLOCK_BYTES // 2, HEAD_DIM, 1),
    )


@pytest.mark.parametrize(
    ("window", "kda_pre", "packages", "kda_calls"),
    [
        (WINDOW, False, ("kimi_k3_layer_post",), 0),
        (K31_WINDOW, False, ("kimi_k3_layer_post",), 0),
        (K31_WINDOW, True, ("kimi_k3_kda_pre", "kimi_k3_layer_post"), len(KDA_LAYERS - {0})),
    ],
    ids=[
        "after_vllms_own_kda_attention",
        "six_drafts_after_vllms_own_kda_attention",
        "six_drafts_after_the_kda_launch",
    ],
)
def test_a_two_request_steps_calls_are_points_at_twice_its_window(
    keyed_ops, window, kda_pre, packages, kda_calls
):
    """A verify step of two requests is twice the window's rows: ten at Kimi-K3's recipe's four drafts, fourteen at
    Kimi-K3.1's six. Its layers' calls are fifteen other Points of each op: kimi_k3_layer_post's alone where a KDA
    layer's attention stays vLLM's own at those rows (no call of kimi_k3_kda_pre is asked about, nor are the
    layer's states read), both ops' where the KDA launch runs there too (Kimi-K3.1's 14 rows; Kimi-K3 has no 10-row
    KDA launch)."""
    kda, post = keyed_ops
    model, plan, metadata = served_model(kda_states(window=window), window=window, requests=2)
    step_verdict(
        *served_model(kda_states(window=window), window=window),
        window,
        3,
        torch.device("cpu"),
        torch.bfloat16,
    )
    one_request = {op: set(op.asked) for op in keyed_ops}
    for op in keyed_ops:
        op.asked.clear(), op.calls.clear()
    verdict = step_verdict(
        model, plan, metadata, 2 * window, 3, torch.device("cpu"), torch.bfloat16, kda_pre=kda_pre
    )
    assert verdict == (None, "", packages)
    assert len(post.asked) == 15 and not post.asked & one_request[post]
    assert len(kda.calls) == kda_calls
    assert len(kda.asked) == (15 if kda_pre else 0) and not kda.asked & one_request[kda]


@pytest.mark.parametrize(
    ("requests", "kda_pre"),
    [(1, True), (2, False), (2, True)],
    ids=["one_request", "two_requests", "two_requests_with_the_kda_launch_on"],
)
def test_a_kda_layer_whose_in_projection_the_kernel_does_not_take_is_asked_of_the_layer_kernel_alone(
    keyed_ops, requests, kda_pre
):
    """A KDA layer whose in-projection neither KDA op computes (an fp8 linear on another GEMM than aiter's
    preshuffled per-token one, ``in_projection``) runs vLLM's own attention up to o_proj's input and then
    kimi_k3_layer_post, as an MLA layer does, at every step the route takes. Its step's calls are
    kimi_k3_layer_post's alone, the 15 layer variants at the step's rows among them, whatever the layer's states
    and in-projection are and whether the step runs the KDA launch where it can."""
    kda_pre_op, layer_post = keyed_ops
    conv, recurrent = kda_states()
    model, plan, metadata = served_model((conv, recurrent.clone()), requests=requests)
    model.layers[1].self_attn.in_proj_qkvgfab.weight = weight(8, HIDDEN, dtype=torch.float8_e4m3fn)
    plan = Plan(frozenset(), plan.eps, 0.0, plan.kda_prefix, "MLA", plan.kda, "float8_e4m3fn")
    verdict = step_verdict(
        model, plan, metadata, requests * WINDOW, 3, torch.device("cpu"), torch.bfloat16, kda_pre=kda_pre
    )
    assert verdict == (None, "", ("kimi_k3_layer_post",))
    assert kda_pre_op.calls == [] and kda_pre_op.asked == set()
    assert layer_post.asked < layer_post.points and len(layer_post.asked) == 15


def test_the_checks_line_counts_a_kda_layer_on_vllms_own_attention_as_kda():
    """A KDA layer is one in the check's line whichever way its attention runs."""
    stream, bank = torch.ones(WINDOW, 8), torch.ones(WINDOW, 2, 8)
    checks = [layer_check(2, [stream, bank, stream], [2 * stream, bank, stream])]
    plan = Plan(frozenset(), 1e-5, 0.0, "layers.1.self_attn", "MLA", frozenset({1, 2}))
    is_passed, measured = check_verdict(checks, plan)
    assert not is_passed and "1 of 1 layers (1 KDA, 0 MLA) apart" in measured
    assert "the first layer 2 (KDA): the stream " in measured


def test_the_route_takes_the_committed_rows_and_runs_the_kda_launch_where_its_schemas_hold_the_rows():
    """The route takes the verify steps of the rows kimi_k3_layer_post's schemas hold: one request's and two
    requests', 5 and 10 with Kimi-K3's recipe's four drafts, 7 and 14 with Kimi-K3.1's six, and one request's 8 with
    Kimi-K3's seven DSpark drafts. A KDA layer's attention runs on kimi_k3_kda_pre at the taken rows its schemas hold
    too (Kimi-K3's one request at 5 and 8, Kimi-K3.1's one and two), behind vLLM's own KDA attention at the others: a
    step of those rows is still the route's."""
    assert served_rows() == (frozenset({5, 7, 8, 10, 14}), frozenset({5, 7, 8, 14}))


def test_kimi_k3s_eight_row_kda_launch_is_the_five_row_kernel_at_seven_drafts_slot_width():
    """With seven drafts vLLM keeps 10 rows of convolution state a slot (two, then the step's eight) where four drafts
    keep 7, so a slot is 3432 words, not 3324: each 8-row kimi_k3_kda_pre scenario is of 3432 words, its one file the
    kernel of the 5-row scenario of 3324."""
    scenarios = {}
    for path in committed_schema_paths(op_dir(KIMI_K3_KDA_PRE.op_package)):
        scenarios.setdefault(path.parent.name, []).append(json.loads(path.read_text()))
    eight = {name: schemas for name, schemas in scenarios.items() if "slot_rows3432" in name}
    assert len(eight) == 15
    for name, schemas in eight.items():
        [schema] = schemas
        [five] = scenarios[name.replace("slot_rows3432", "slot_rows3324")]
        assert [workload["axes"]["n_tokens"] for workload in schema["workloads"]] == [8], name
        assert (schema["contract_id"], schema["kernel"]) == (five["contract_id"], five["kernel"]), name


@pytest.mark.parametrize("contract", [KIMI_K3_LAYER_POST, KIMI_K3_MLA_FRONT], ids=["layer_post", "mla_front"])
def test_kimi_k3s_eight_row_steps_run_the_five_row_kernels_from_files_of_their_own(contract):
    """Kimi-K3 with seven DSpark drafts verifies 8 rows a step. Each scenario's 8-row schema is a file of its own with
    the kernel of the schema holding 5 and 10 rows: a schema file's name hashes its workloads with its kernel, so a
    workload added to that file would rename it and drop its measurements."""
    scenarios = {}
    for path in committed_schema_paths(op_dir(contract.op_package)):
        schema = json.loads(path.read_text())
        rows = [workload["axes"]["n_tokens"] for workload in schema["workloads"]]
        scenarios.setdefault(path.parent.name, []).append((rows, schema["kernel"]))
    eight = {name: files for name, files in scenarios.items() if any(8 in rows for rows, _ in files)}
    assert len(eight) == 15
    for name, files in eight.items():
        [(rows, kernel)] = [file for file in files if 8 in file[0]]
        [(five_rows, five_kernel)] = [file for file in files if 5 in file[0]]
        assert (rows, five_rows) == ([8], [5, 10]) and kernel == five_kernel, name


@pytest.mark.parametrize(
    ("attn_metadata", "rows", "said"),
    [
        ({"layers.0.self_attn": verify_step(window=6)}, 6, "a verify step of 6 rows"),
        ({"layers.0.self_attn": verify_step(window=6)}, 8, None),
        ({"layers.0.self_attn": verify_step(window=8)}, 8, None),
        ({"layers.0.self_attn": verify_step(window=6, num_prefills=1)}, 6, None),
        ({"layers.0.self_attn": verify_step(window=6, spec_sequence_masks=None)}, 6, None),
        ({"layers.0.self_attn": SimpleNamespace()}, 6, None),
        (None, 6, None),
    ],
    ids=[
        "rows_no_schema_holds",
        "a_step_of_other_rows_than_its_metadata",
        "rows_a_schema_holds",
        "with_a_prefill",
        "plain_decodes",
        "no_kda_metadata",
        "no_metadata_by_layer",
    ],
)
def test_the_route_says_the_rows_of_a_verify_step_it_has_no_schema_of(attn_metadata, rows, said):
    """A verify step of whole requests at rows no layer schema holds goes back to vLLM before anything is agreed, so
    the route names its rows once; a step that is not such a step, or one of held rows, gets no line."""
    line = uncommitted_reason(attn_metadata, rows, frozenset({5, 7, 8, 10, 14}))
    assert line is None if said is None else said in line


@pytest.mark.parametrize(
    ("states", "said"),
    [
        (
            {"offset": 8},
            "kimi_k3_kda_pre would not serve layer 1: out_of_contract (states's first byte is 8 past a multiple of "
            "16): prefix (5, 7168)/",
        ),
        (
            {"recurrent_offset": 8},
            "kimi_k3_kda_pre would not serve layer 1: its two states are not the rows of one pool: the recurrent "
            "states lie 64520 bytes after the convolution state's first, not at its end (64512)",
        ),
        (
            {"recurrent_dtype": torch.bfloat16},
            "kimi_k3_kda_pre would not serve layer 1: its two states are not the rows of one pool: the recurrent "
            "states are (48, 12, 128, 128) bfloat16, not float32 states of 128 by 128 a head",
        ),
    ],
    ids=["off_the_alignment", "recurrent_states_apart", "bf16_recurrent_states"],
)
def test_a_declined_step_names_what_declines_it(keyed_ops, states, said):
    """A step the route cannot hand the kernels goes back to vLLM with one line. Where the dispatcher declines a
    call: the op and layer, its reason, the rule of its key the call breaks, and every operand as the key reads it
    (a tensor's shape, strides, dtype and its first byte past the alignment, a scalar's value). Where a KDA
    layer's two states are not the rows of one pool, which is how the op takes them: what is in the way."""
    model, plan, metadata = served_model(kda_states(**states))
    reason, why, packages = step_verdict(
        model, plan, metadata, WINDOW, 3, torch.device("cpu"), torch.bfloat16
    )
    assert reason is FallbackReason.OUT_OF_CONTRACT and packages == () and why.startswith(said)
    if "out_of_contract" in why:
        assert "states (48, 3324, 128)/(10081408, 128, 1) bfloat16 +8" in why
        assert (
            "state_indices (5,)/(1,) int32 +0" in why
            and "storage='strided_rows'" in why
            and "n_blocks=1" in why
        )


def scale_row_3(tensor):
    tensor[3] *= 0.25


def scale_every_row(tensor):
    tensor *= 1.1


def nudge_every_row(tensor):
    tensor *= 1.03


def lose_row_1(tensor):
    tensor[1, 0] = float("nan")


EQUAL = (
    "the stream equal, the bank equal, the MoE's output equal, the hidden states the draft reads equal, the "
    "convolution state equal, the recurrent states equal"
)


@pytest.mark.parametrize(
    ("layer", "tensor", "change", "is_ok", "said"),
    [
        (
            None,
            None,
            None,
            True,
            "every one of 2 layers within its bounds of vLLM's own on the same inputs; the least over the layers: "
            + EQUAL,
        ),
        (
            2,
            2,
            scale_row_3,
            False,
            "1 of 2 layers (0 KDA, 1 DSA) apart from vLLM's own on the same inputs, the first layer 2 (DSA): the "
            "stream equal, the bank equal, the MoE's output 9.5 dB of 15 (worst row 3: 2.5 dB; norm 5.701, vLLM's "
            "6.325); the least over the layers: the stream equal, the bank equal, the MoE's output 9.5 dB of 15 "
            "(layer 2, worst row 3: 2.5 dB), the hidden states the draft reads 15.5 dB (layer 2, worst row 3: 8.5 "
            "dB), the convolution state equal, the recurrent states equal",
        ),
        (
            1,
            2,
            scale_every_row,
            True,
            "the MoE's output 20.0 dB of 15 (layer 1, worst row 0: 20.0 dB), the hidden states",
        ),
        (2, 1, scale_every_row, False, "the first layer 2 (DSA): the stream equal, the bank 20.0 dB of 40 ("),
        (
            1,
            0,
            lose_row_1,
            False,
            "the first layer 1 (KDA): the stream not finite (row 1; norm nan, vLLM's 6.325), the bank equal, the "
            "MoE's output equal, the convolution state equal, the recurrent states equal; the least over the "
            "layers: the stream not finite (layer 1), the bank equal",
        ),
        (
            1,
            4,
            scale_row_3,
            False,
            "the first layer 1 (KDA): the stream equal, the bank equal, the MoE's output equal, the convolution "
            "state equal, the recurrent states 9.5 dB of 30 (worst row 3: 2.5 dB; norm 8.062, vLLM's 8.944); the",
        ),
        (2, 0, nudge_every_row, False, "the first layer 2 (DSA): the stream 30.5 dB of 40 ("),
        (
            1,
            0,
            nudge_every_row,
            True,
            "the least over the layers: the stream 30.5 dB of 25 (layer 1, worst row 0: 30.5 dB), the",
        ),
    ],
    ids=[
        "equal",
        "one_row_of_a_moe_output",
        "a_moe_output_within_its_bound",
        "a_bank_under_its_bound",
        "a_value_that_is_not_finite",
        "a_state_the_kernels_leave_apart",
        "a_dsa_layers_stream_under_its_bound",
        "a_kda_layers_stream_within_its_attentions_bound",
    ],
)
def test_the_first_steps_check_says_which_layer_and_tensor_is_how_far_from_vllms(
    layer, tensor, change, is_ok, said
):
    """The route checks its first step's layers against vLLM's own on the same inputs, and says what it measured
    whatever the verdict: the layers apart and the first of them with every tensor's figure against its bound,
    its worst row and the two norms; each tensor's lowest figure over the layers with its worst row (one row far
    under the others is a routing tie's mark), the hidden states the draft reads and the KDA layers' states at the
    step's slots among them. A value that is not finite is apart; a KDA
    layer's stream, which carries its attention's output, is held to the attention's bound."""
    plan = Plan(frozenset({1}), 1e-5, -5.0, "layers.1.self_attn")
    checks = []
    for i in (1, 2):
        ours, theirs = (
            [
                torch.ones(WINDOW, 8),
                torch.ones(WINDOW, 2, 8),
                torch.ones(WINDOW, 8),
                torch.ones(WINDOW, 7, 8),
                torch.ones(WINDOW, 2, 8),
            ]
            for _ in range(2)
        )
        if i == layer and change is not None:
            change(ours[tensor])
        states = tuple(zip(ours[3:], theirs[3:])) if i == 1 else ()
        checks.append(layer_check(i, ours[:3], theirs[:3], is_kda=i == 1, reads_draft=i == 2, states=states))
    is_passed, measured = check_verdict(checks, plan)
    assert is_passed is is_ok and said in measured


def toy_moe(gap, tied=(2,)):
    """A toy MoE layer of 18 experts of which a row takes 16, on a step's five rows: (vLLM's output, the gate's
    input, weight and bias). The gate reads a row's logits off its input, and every row scores experts 0 to 14
    highest and expert 15 sixteenth, at 0.5; in the ``tied`` rows expert 16 follows ``gap`` under it, in the others
    far under. An expert's output is its own unit column, a row's the sum of its sixteen, row 2's twice that."""
    x = torch.full((WINDOW, 18), 3.0, dtype=torch.bfloat16)
    x[:, 15] = 0.0
    x[:, 16:] = -3.0
    x[list(tied), 16] = 0.0
    bias = torch.zeros(18)
    bias[16] = -gap
    out = torch.zeros(WINDOW, 18)
    out[:, :16] = 1.0
    out[2] *= 2.0
    return out, (x, torch.eye(18, dtype=torch.bfloat16), bias)


def swap_row_2(out):
    """Row 2 with expert 16 in expert 15's place."""
    out[2, 15], out[2, 16] = 0.0, 2.0


def swap_row_2_and_scale_row_4(out):
    swap_row_2(out)
    out[4] *= 1.5


def halve_row_2(out):
    out[2] *= 0.5


def lose_row_2(out):
    out[2] = 0.0


def quadruple_row_2(out):
    out[2] *= 4.0


def scale_by(factor):
    def scale(out):
        out *= factor

    return scale


def move_row_0(db):
    """Row 0 that far from itself, in one value."""

    def move(out):
        out[0, 0] += 4.0 * 10 ** (-db / 20)

    return move


SAME = "the MoE's output on the kernels' own input"
TIE = "vLLM's 16th and 17th scores 0.500000 (expert 15) and 0.499990 (expert 16) are 1.0e-05 apart"
CLEAR = "vLLM's 16th and 17th scores 0.500000 (expert 15) and 0.490000 (expert 16) are 1.0e-02 apart"
FAR = "vLLM's 16th and 17th scores 0.500000 (expert 15) and 0.047426 (expert 17) are 4.5e-01 apart"
SWAPPED = "12.0 dB of 21 (worst row 2: 9.0 dB of 17; norm 11.31, vLLM's 11.31)"
MISSED = (
    f"the first layer 2 (DSA): the stream equal, the bank equal, {SAME} {SWAPPED}, the MoE's output 12.0 dB of 10 "
    "(worst row 2: 9.0 dB; norm 11.31, vLLM's 11.31), its worst row "
)


@pytest.mark.parametrize(
    ("gap", "change", "own", "layers", "is_ok", "said"),
    [
        (
            1e-5,
            swap_row_2,
            None,
            (2,),
            True,
            "every one of 2 layers within its bounds of vLLM's own on the same inputs, 1 of them with a row at a "
            f"routing near-tie excused; the least over the layers: the stream equal, the bank equal, {SAME} 12.0 dB "
            f"of 21 (layer 2, worst row 2: 9.0 dB of 17, where {TIE}; against vLLM's own step 12.0 dB), the MoE's output "
            "12.0 dB of 10 (layer 2, worst row 2: 9.0 dB; on the kernels' own input 12.0 dB); excused: layer 2 row "
            f"2, a routing near-tie: {TIE}, within 1.2e-04; the row 9.0 dB, the other rows equal",
        ),
        (
            1e-2,
            swap_row_2,
            None,
            (2,),
            False,
            "1 of 2 layers (0 KDA, 1 DSA) apart from vLLM's own on the same inputs, "
            + MISSED
            + f"no routing near-tie: {CLEAR}, not within 1.2e-04; the least",
        ),
        (
            1e-5,
            swap_row_2_and_scale_row_4,
            None,
            (2,),
            False,
            f"{SAME} 10.3 dB of 21 (worst row 4: 6.0 dB of 17; norm 12.17, vLLM's 11.31), the MoE's output 10.3 dB of 10 "
            f"(worst row 4: 6.0 dB; norm 12.17, vLLM's 11.31), its worst row no routing near-tie: {FAR}, not within "
            "1.2e-04; the least",
        ),
        (
            1e-2,
            halve_row_2,
            None,
            (2,),
            False,
            f"{SAME} 9.0 dB of 21 (worst row 2: 6.0 dB of 17; norm 8.944, vLLM's 11.31), the MoE's output 9.0 dB of 10 "
            "(worst row 2: 6.0 dB; norm 8.944, vLLM's 11.31), its worst row no routing near-tie: ",
        ),
        (
            1e-5,
            lose_row_2,
            None,
            (2,),
            False,
            f"{SAME} 3.0 dB of 21 (worst row 2: 0.0 dB of 17; norm 8, vLLM's 11.31), the MoE's output 3.0 dB of 10 (worst "
            f"row 2: 0.0 dB; norm 8, vLLM's 11.31), its worst row at a routing near-tie ({TIE}) but off by as much "
            "as the row itself; the least",
        ),
        (
            1e-5,
            scale_by(1.1),
            None,
            (2,),
            False,
            f"{SAME} 20.0 dB of 21 (worst row 0: 20.0 dB of 17; norm 12.45, vLLM's 11.31), the MoE's output 20.0 dB of 10 "
            f"(worst row 0: 20.0 dB; norm 12.45, vLLM's 11.31), its worst row no routing near-tie: {FAR}, not within "
            "1.2e-04; the least",
        ),
        (
            1e-5,
            scale_by(1.07),
            None,
            (2,),
            True,
            "every one of 2 layers within its bounds of vLLM's own on the same inputs; the least over the layers: "
            f"the stream equal, the bank equal, {SAME} 23.1 dB of 21 (layer 2, worst row 0: 23.1 dB of 17; against "
            "vLLM's own step 23.1 dB), the MoE's output 23.1 dB of 10 (",
        ),
        (
            1e-5,
            move_row_0(16.0),
            None,
            (2,),
            False,
            f"{SAME} 25.0 dB of 21 (worst row 0: 16.0 dB of 17; norm 11.39, vLLM's 11.31), the MoE's output 25.0 dB "
            f"of 10 (worst row 0: 16.0 dB; norm 11.39, vLLM's 11.31), its worst row no routing near-tie: {FAR}, not "
            "within 1.2e-04; the least",
        ),
        (
            1e-5,
            {2: scale_by(1.07), 3: move_row_0(18.0)},
            None,
            (2, 3),
            True,
            f"{SAME} 23.1 dB of 21 (layer 2, worst row 0: 23.1 dB of 17; against vLLM's own step 23.1 dB; the "
            "layers' least row 18.0 dB, layer 3 row 0), the MoE's output 23.1 dB of 10 (",
        ),
        (
            1e-5,
            None,
            swap_row_2,
            (2,),
            True,
            "every one of 2 layers within its bounds of vLLM's own on the same inputs; the least over the layers: "
            f"the stream equal, the bank equal, {SAME} equal, the MoE's output 12.0 dB of 10 (layer 2, worst row 2: "
            "9.0 dB; on the kernels' own input equal)",
        ),
        (
            1e-5,
            None,
            quadruple_row_2,
            (2,),
            False,
            f"the first layer 2 (DSA): the stream equal, the bank equal, {SAME} equal, the MoE's output 2.8 dB of 10 "
            "(worst row 2: 2.5 dB; norm 11.31, vLLM's 32.98); the least",
        ),
        (
            1e-5,
            swap_row_2,
            halve_row_2,
            (2,),
            False,
            f"{SAME} {SWAPPED}, the MoE's output 6.0 dB of 10 (worst row 2: -1.0 dB; norm 11.31, vLLM's 8.944), its "
            f"worst row at a routing near-tie ({TIE}), which excuses no other figure; the least",
        ),
        (
            1e-5,
            swap_row_2,
            None,
            (2, 3, 4, 5),
            True,
            "every one of 5 layers within its bounds of vLLM's own on the same inputs, 4 of them with a row at a "
            "routing near-tie excused; ",
        ),
        (
            1e-5,
            swap_row_2,
            None,
            (2, 3, 4, 5, 6),
            False,
            "5 of 6 layers (0 KDA, 5 DSA) apart from vLLM's own on the same inputs, "
            + MISSED
            + f"at a routing near-tie ({TIE}), as 5 layers' are, more than the 4 a step may hold; the least",
        ),
    ],
    ids=[
        "a_swap_at_a_near_tie",
        "the_swap_at_a_clear_gap",
        "a_second_row_off",
        "a_wrong_output_of_the_right_experts",
        "a_row_lost_at_a_near_tie",
        "an_output_a_tenth_large",
        "an_output_inside_the_bound",
        "one_row_under_its_own_bound",
        "the_least_row_in_another_layer",
        "vllms_own_step_apart_by_its_own_input",
        "vllms_own_step_far_apart",
        "a_near_tie_row_with_the_step_under_its_floor",
        "four_layers_with_a_near_tie_row",
        "five_layers_with_a_near_tie_row",
    ],
)
def test_the_check_holds_the_moe_to_vllms_on_the_kernels_own_input(gap, change, own, layers, is_ok, said):
    """The kernels' MoE reads a gate input made of the kernels' own stream, a rounding from vLLM's, and experts on
    4-bit activations turn a rounding of their input into a difference of the output that no bound can tell from
    a fault. So the MoE's output is held to vLLM's MoE run on the kernels' own gate input (21 dB on all rows
    together, 17 dB on each), and against vLLM's own step only to what a gross error trips (10 dB); the line gives
    both for the least layer, and the least row of all layers.

    Two correct routers may still rank a row's 16th and 17th experts either way where vLLM's scores for them, by
    that input, are within the route's slack (2**-13): such a row is excused, one a layer and four layers a step, where
    the layer's other rows meet the bound together and the row is off by less than itself, and is named with its
    two scores and their gap. A swap at a clear gap, a second row off, a wrong output of the right experts, a
    lost row, an output a tenth large, one row under its own bound in a layer within the bound on all rows
    together, and a fifth layer with a near-tie row fail the check; and a near-tie excuses the figure it
    is read for alone, not a step under its floor against vLLM's own."""
    plan = Plan(frozenset({1}), 1e-5, -5.0, "layers.1.self_attn")
    stream, bank = torch.ones(WINDOW, 8), torch.ones(WINDOW, 2, 8)
    checks = [layer_check(1, [stream, bank, stream], [stream, bank, stream], same_input=stream)]
    changes = change if isinstance(change, dict) else dict.fromkeys(layers, change)
    for i in layers:
        same, router = toy_moe(gap)
        ours, theirs = same.clone(), same.clone()
        if changes[i] is not None:
            changes[i](ours)
        if own is not None:
            own(theirs)
        checks.append(
            layer_check(i, [stream, bank, ours], [stream, bank, theirs], router=router, same_input=same)
        )
    is_passed, measured = check_verdict(checks, plan)
    assert is_passed is is_ok and said in measured


REFEREED_ROWS = 7


def refereed_step(
    monkeypatch,
    in_fives,
    at_step_noise=0.15,
    routes_change=None,
    other="DSA",
    times=1,
    cpu_group=None,
    routes_read=True,
    stream_off=0.0,
):
    """A Kimi-K3.1 layer's check of a 7-row step (``times`` times over) whose MoE output is ``at_step_noise`` off
    vLLM's MoE at the step's rows (0.15: about 16 dB, under its bound), and what ``batched_referee`` makes of it where
    vLLM's MoE 5 rows a call gives ``in_fives`` of the kernels' rows. Returns (the check's verdict, the row counts
    of the calls of that MoE)."""
    forward_context = ModuleType("vllm.forward_context")
    forward_context.get_forward_context = lambda: SimpleNamespace()  # marks no row as padding
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", forward_context)
    generator = torch.Generator().manual_seed(7)
    kernels = torch.randn(REFEREED_ROWS, 64, generator=generator)
    at_step = kernels + at_step_noise * torch.randn(REFEREED_ROWS, 64, generator=generator)
    gate_input = torch.randn(REFEREED_ROWS, 64, generator=generator)
    gate_input[:, 0] = torch.arange(REFEREED_ROWS)  # a row names itself to the toy MoE
    outputs, calls = in_fives(kernels, at_step, generator), []
    kernels, at_step, gate_input = (tensor.repeat(times, 1) for tensor in (kernels, at_step, gate_input))
    weight, bias = torch.randn(32, 64, generator=generator), torch.zeros(32)
    experts = torch.topk(torch.sigmoid(gate_input.double() @ weight.double().T), 16, dim=-1).indices
    if routes_change is not None:
        routes_change(experts)
    routes = (experts, torch.full(experts.shape, 1 / 16)) if routes_read else ()

    def mlp(batch):
        calls.append(batch.shape[0])
        return outputs[batch[:, 0].long()]

    rows, unique = REFEREED_ROWS * times, REFEREED_ROWS if times > 1 else 0
    stream, bank = torch.ones(rows, 8), torch.ones(rows, 2, 8)
    router = (gate_input, weight, bias)
    plan = Plan(frozenset({1}), 1e-5, -5.0, "layers.1.self_attn", other)
    check = layer_check(
        1, [stream, bank, kernels], [stream + stream_off, bank, at_step], router=router, same_input=at_step, routes=routes,
        same_db=18.0, row_db=15.0, unique=unique,
    )  # fmt: skip
    check = batched_referee(
        plan, SimpleNamespace(mlp=mlp), check, kernels, router, routes, unique, times, cpu_group
    )
    return check_verdict([check], plan), calls


def off_by(db):
    """vLLM's MoE 5 rows a call with each row ``db[row]`` dB of its own from the kernels'."""

    def in_fives(kernels, at_step, generator):
        noise = torch.randn(kernels.shape, generator=generator)
        size = kernels.norm(dim=-1) * 10 ** (-torch.tensor(db, dtype=torch.float32) / 20)
        return kernels + noise * (size / noise.norm(dim=-1))[:, None]

    return in_fives


close_in_fives = off_by([60.0] * REFEREED_ROWS)


@pytest.mark.parametrize("times", [1, 2], ids=["7_rows", "14_rows_of_7"])
def test_a_moe_output_under_its_bound_passes_where_vllms_moe_five_rows_a_call_holds_it(monkeypatch, times):
    (is_passed, measured), calls = refereed_step(monkeypatch, close_in_fives, times=times)
    assert is_passed and calls == [5, 5]
    assert (
        "1 of them by vLLM's MoE 5 rows a call" in measured and "its experts vLLM's rule's: held" in measured
    )


def test_a_moe_output_within_its_bound_is_not_run_again(monkeypatch):
    (is_passed, measured), calls = refereed_step(monkeypatch, close_in_fives, at_step_noise=0.01)
    assert is_passed and calls == [] and "rows a call" not in measured


@pytest.mark.parametrize(
    "in_fives",
    [
        # vLLM's MoE 5 rows a call is as far from the kernels' as at the step's rows
        lambda kernels, at_step, generator: at_step,
        # one row under its line, all rows together well above theirs
        off_by([60.0, 60.0, 60.0, 28.0, 60.0, 60.0, 60.0]),
        # every row above its line, all rows together under theirs
        off_by([31.5] * REFEREED_ROWS),
    ],
    ids=["every_row_apart", "one_row_apart", "all_rows_apart"],
)
def test_a_moe_output_vllms_moe_five_rows_a_call_does_not_hold_stays_apart(monkeypatch, in_fives):
    (is_passed, measured), _ = refereed_step(monkeypatch, in_fives)
    assert not is_passed and measured.startswith("1 of 1 layers") and ": apart" in measured


@pytest.mark.parametrize("routes_are", ["another_expert_in_a_row", "not_read"])
def test_other_experts_than_vllms_rules_are_not_held_however_close_five_rows_a_call_is(
    monkeypatch, routes_are
):
    def another_expert(experts):
        experts[2, 0] = next(e for e in range(32) if e not in experts[2].tolist())

    how = (
        {"routes_change": another_expert}
        if routes_are == "another_expert_in_a_row"
        else {"routes_read": False}
    )
    (is_passed, measured), _ = refereed_step(monkeypatch, close_in_fives, **how)
    assert not is_passed and "its experts not vLLM's rule's: apart" in measured


def test_a_rank_that_does_not_hold_the_layer_keeps_every_rank_from_it(monkeypatch):
    def all_gather_object(flags, ok, group):
        flags[:] = [ok, False]  # the other rank of the group says no

    monkeypatch.setattr(layer_kernels.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(layer_kernels.dist, "all_gather_object", all_gather_object)
    (is_passed, measured), calls = refereed_step(monkeypatch, close_in_fives, cpu_group="tp")
    assert not is_passed and calls == [5, 5] and ": apart" in measured


def test_five_rows_a_call_holds_the_moes_output_and_nothing_else_of_the_layer(monkeypatch):
    (is_passed, measured), _ = refereed_step(monkeypatch, close_in_fives, stream_off=0.5)
    assert not is_passed and measured.startswith("1 of 1 layers") and "rule's: held" in measured


def test_kimi_k3s_layers_get_no_second_look(monkeypatch):
    (is_passed, measured), calls = refereed_step(monkeypatch, close_in_fives, other="MLA")
    assert not is_passed and calls == [] and "rows a call" not in measured


def test_the_check_runs_vllms_moe_on_the_launchs_own_rows_and_says_how_far_vllms_ops_are():
    """The layer kernel computes the MoE's input inside its launch and leaves the rows in its rank's scratch. The
    check runs vLLM's MoE on exactly those rows, so that the two MoEs are held together on one input: the same
    stream through vLLM's attention-residual op gives rows a bf16 step from the launch's in some elements, which
    4-bit activations turn into a difference of the MoE's output as large as a fault's. How far vLLM's op's rows
    are from the launch's is in the line, for the layer where they are furthest: their SQNR and the elements of
    the worst row that differ. It has no bound: the op is not the kernels'."""
    plan = Plan(frozenset({1}), 1e-5, -5.0, "layers.1.self_attn")
    stream, bank = torch.ones(WINDOW, 8), torch.ones(WINDOW, 2, 8)
    own = torch.ones(WINDOW, 8)
    by_op = own.clone()
    by_op[3, :2] += 0.5
    outputs = ([stream, bank, stream], [stream, bank, stream])
    checks = [
        layer_check(1, *outputs, same_input=stream, gate_inputs=(own, own)),
        layer_check(2, *outputs, same_input=stream, gate_inputs=(by_op, own)),
    ]
    is_passed, measured = check_verdict(checks, plan)
    assert is_passed
    assert (
        "the MoE's output equal, vLLM's op's MoE input against the launch's own 19.0 dB (layer 2, worst row 3: "
        "12.0 dB, 2 of its 8 elements apart)" in measured
    )
    assert "not read" not in measured
    is_passed, measured = check_verdict(checks[:1], plan)
    assert is_passed and "vLLM's op's MoE input against the launch's own equal" in measured


def launchs_route(picks_of_row_2, sigmoid_of_its_last=0.5):
    """What a launch leaves of its routing, as the check reads it: each row's sixteen experts and their weights,
    the pre-bias sigmoids over their sum. Every row takes experts 0 to 15 of ``toy_moe``; row 2 takes
    ``picks_of_row_2``, the last of them with ``sigmoid_of_its_last`` for its sigmoid."""
    ids = torch.arange(16).repeat(WINDOW, 1)
    ids[2] = torch.tensor(picks_of_row_2)
    sigmoids = torch.full((WINDOW, 16), float(torch.sigmoid(torch.tensor(3.0))))
    sigmoids[:, 15] = 0.5
    sigmoids[2, 15] = sigmoid_of_its_last
    return ids, sigmoids / sigmoids.sum(-1, keepdim=True)


@pytest.mark.parametrize(
    ("routes", "said"),
    [
        (
            launchs_route([*range(15), 16]),
            f"{CLEAR}, not within 1.2e-04; the launch chose 15 of vLLM's 16 experts there: not expert 15 (0.500000) but expert 16 "
            "(0.490000 by vLLM's rule, 0.490000 by the launch's own weight for it)",
        ),
        (
            launchs_route([*range(15), 16], sigmoid_of_its_last=0.52),
            f"{CLEAR}, not within 1.2e-04; the launch chose 15 of vLLM's 16 experts there: not expert 15 (0.500000) but expert 16 "
            "(0.490000 by vLLM's rule, 0.510000 by the launch's own weight for it)",
        ),
        (
            launchs_route([*range(16)]),
            f"{CLEAR}, not within 1.2e-04; the launch chose the same 16 experts there, its weights within ",
        ),
        ((), f"{CLEAR}, not within 1.2e-04; the launch's choice of experts there was not read"),
        (None, f"{CLEAR}, not within 1.2e-04; the least"),
    ],
    ids=[
        "another_expert_by_the_same_scores",
        "another_expert_the_launch_scored_higher",
        "the_same_experts",
        "a_launch_whose_choice_is_not_read",
        "no_launch_to_read",
    ],
)
def test_the_check_says_whether_the_launch_chose_vllms_experts_in_the_row_under_its_bound(routes, said):
    """A row of the MoE's output far under its bound with no routing near-tie is one expert of the row's sixteen
    taken differently, or a fault after the routing: the output alone cannot tell. The layer kernel leaves each
    row's sixteen experts and their weights in its rank's scratch, and where the MoE's output is under its bound
    the line says, for the worst row, whether the launch chose the sixteen experts vLLM's rule gives on the same
    rows (the 16 highest of sigmoid(x . w) + bias, in exact sums), and if not which differ, with their scores by
    the rule and, for an expert the launch took, the score its own weight for it stands for (the launch's
    weights are its sigmoids over their sum, and the experts both chose give the sum)."""
    plan = Plan(frozenset({1}), 1e-5, -5.0, "layers.1.self_attn")
    stream, bank = torch.ones(WINDOW, 8), torch.ones(WINDOW, 2, 8)
    same, router = toy_moe(1e-2)
    ours = same.clone()
    swap_row_2(ours)
    checks = [
        layer_check(1, [stream, bank, stream], [stream, bank, stream], same_input=stream),
        layer_check(
            2, [stream, bank, ours], [stream, bank, same], router=router, same_input=same, routes=routes
        ),
    ]
    is_passed, measured = check_verdict(checks, plan)
    assert not is_passed and said in measured


def test_the_check_says_where_vllms_moe_ran_on_the_ops_rows():
    """A kernel of other sources may keep no such rows, or keep them elsewhere: rows that were not read, or that
    are not within 30 dB of vLLM's op's (the launch's own are within a bf16 step an element of them), are not
    taken for the launch's gate input. vLLM's MoE then runs on the rows vLLM's op makes of the kernels' stream,
    as before, and the line says at how many layers, with what was read against the op's rows."""
    plan = Plan(frozenset({1}), 1e-5, -5.0, "layers.1.self_attn")
    stream, bank = torch.ones(WINDOW, 8), torch.ones(WINDOW, 2, 8)
    outputs = ([stream, bank, stream], [stream, bank, stream])
    elsewhere = torch.zeros(WINDOW, 8)
    elsewhere[:, 0] = 1.0
    checks = [
        layer_check(1, *outputs, same_input=stream, gate_inputs=(stream, stream)),
        layer_check(2, *outputs, same_input=stream),
        layer_check(3, *outputs, same_input=stream, gate_inputs=(stream, elsewhere), is_on_ops_rows=True),
    ]
    is_passed, measured = check_verdict(checks, plan)
    assert is_passed
    assert (
        "vLLM's op's MoE input against the launch's own -8.5 dB (layer 3, worst row 0: -8.5 dB, 7 of its 8 "
        in measured
    )
    assert measured.endswith(
        "; the launch's own MoE input was not read, or is not within 30 dB of vLLM's op's rows, at 2 of 3 layers: "
        "vLLM's MoE ran on the rows vLLM's op makes of the kernels' stream there"
    )


def test_the_checks_line_names_the_other_layers_by_the_models_attention():
    """Kimi-K3's layers that are not KDA are MLA, Kimi-K3.1's DSA: the check's line names a layer by the
    attention the model has there."""
    stream, bank = torch.ones(WINDOW, 8), torch.ones(WINDOW, 2, 8)
    checks = [layer_check(2, [stream, bank, stream], [2 * stream, bank, stream])]
    for other in ("MLA", "DSA"):
        plan = Plan(frozenset({1}), 1e-5, -5.0, "layers.1.self_attn", other)
        is_passed, measured = check_verdict(checks, plan)
        assert not is_passed
        assert (
            f"1 of 1 layers (0 KDA, 1 {other}) apart" in measured
            and f"the first layer 2 ({other}):" in measured
        )


def moe_output_at(total_db, worst_db, rows=5):
    """(the kernels', vLLM's) MoE output of ``rows`` rows of 8 ones, ``total_db`` apart on all rows together and
    ``worst_db`` on row 0, the worst."""
    theirs = torch.ones(rows, 8, dtype=torch.float64)
    errors = 8.0 * rows / 10 ** (total_db / 10)
    worst = 8.0 / 10 ** (worst_db / 10)
    other = (errors - worst) / (rows - 1)
    assert 0.0 < other < worst
    ours = theirs.clone()
    ours[0, 0] += worst**0.5
    ours[1:, 0] += other**0.5
    return ours, theirs


def check_of_moe(plan, ours, theirs):
    """``check_verdict`` of one layer whose MoE output is ``ours`` and vLLM's MoE's on the kernels' own input
    ``theirs``, held to the bounds of ``plan`` at their rows."""
    rows = theirs.shape[0]
    stream, bank = torch.ones(rows, 8), torch.ones(rows, 2, 8)
    same_db, row_db = moe_bounds(plan, rows)
    checks = [
        layer_check(
            2, [stream, bank, ours], [stream, bank, theirs], same_input=theirs, same_db=same_db, row_db=row_db
        )
    ]
    return check_verdict(checks, plan)


def check_of_moe_at(plan, total_db, worst_db, rows=5):
    """``check_of_moe`` of an output of ``rows`` rows as ``moe_output_at``."""
    return check_of_moe(plan, *moe_output_at(total_db, worst_db, rows))


MLA, DSA = (Plan(frozenset({1}), 1e-5, -5.0, "layers.1.self_attn", other) for other in ("MLA", "DSA"))


@pytest.mark.parametrize(
    ("total_db", "worst_db", "is_ok_at_10", "is_ok"),
    [
        (19.0, 16.0, True, False),
        (17.5, 16.0, False, False),
        (19.0, 14.5, False, False),
        (21.5, 17.5, True, True),
    ],
    ids=["between_the_two", "under_mlas_on_all_rows", "under_mlas_on_a_row", "within_both"],
)
def test_kimi_k3s_moe_output_is_held_to_bounds_of_its_own_at_10_rows(total_db, worst_db, is_ok_at_10, is_ok):
    """Kimi-K3's reference MoE sits further from the layer kernel at 10 rows than at 5, so Kimi-K3's plan (MLA)
    holds the MoE's output on the kernels' own input at 10 rows to 18 dB on all rows together and 15 dB on each,
    and at 5 rows to 21 and 17, as Kimi-K3.1's (DSA) at 5 and at 10 as Kimi-K3's; the line says the bounds the
    check's are."""
    for plan, rows, is_held, bounds in (
        (MLA, 10, is_ok_at_10, (18, 15)),
        (MLA, 5, is_ok, (21, 17)),
        (DSA, 10, is_ok_at_10, (18, 15)),
        (DSA, 5, is_ok, (21, 17)),
    ):
        is_passed, measured = check_of_moe_at(plan, total_db, worst_db, rows)
        assert is_passed is is_held
        if not is_held:
            assert (
                f"the MoE's output on the kernels' own input {total_db:.1f} dB of {bounds[0]} (worst row 0: "
                f"{worst_db:.1f} dB of {bounds[1]};" in measured
            )


ROWS = torch.arange(15.0).view(5, 3)


@pytest.mark.parametrize(
    ("rows", "unique", "says"),
    [
        (ROWS.repeat(2, 1), 5, 5),
        (torch.cat((ROWS, ROWS + 1)), 5, 0),
        (ROWS.repeat(2, 1)[:9], 5, 0),
        (ROWS.repeat(2, 1), 0, 0),
    ],
    ids=["twice_over", "not_the_same_rows", "not_a_multiple", "no_unique"],
)
def test_rows_repeat_their_first_rows_only_when_every_copy_is_the_same(rows, unique, says):
    """A step's rows are their first ``unique`` rows over and over only where their count is a multiple of it and
    every copy is those rows; else they are held as rows of their own (0)."""
    assert repeats(rows, unique) == says


@pytest.mark.parametrize(
    ("second", "is_ok", "said"),
    [
        (swap_row_2, True, "1 of them with a row at a routing near-tie excused"),
        (swap_row_2_and_scale_row_4, False, "(worst row 9: 6.0 dB of 17;"),
    ],
    ids=["the_near_tie_row_off_in_both", "a_row_off_in_the_second_alone"],
)
def test_a_steps_rows_over_again_hold_a_rows_copies_as_that_row(second, is_ok, said):
    """A step made of a five-row step's rows twice over is held as those five rows (``unique``): a row at a routing
    near-tie off the same way in both copies is that one row, excused as at five rows, not a second row off; a row
    off in the second copy alone is under its bound."""
    same, (x, weight, bias) = toy_moe(1e-5)
    first, again = same.clone(), same.clone()
    swap_row_2(first)
    second(again)
    stream, bank = torch.ones(2 * WINDOW, 8), torch.ones(2 * WINDOW, 2, 8)
    same_db, row_db = moe_bounds(MLA, WINDOW)
    checks = [
        layer_check(
            2,
            [stream, bank, torch.cat((first, again))],
            [stream, bank, same.repeat(2, 1)],
            router=(x.repeat(2, 1), weight, bias),
            same_input=same.repeat(2, 1),
            same_db=same_db,
            row_db=row_db,
            unique=WINDOW,
        )
    ]
    is_passed, measured = check_verdict(checks, MLA)
    assert is_passed is is_ok and said in measured


@pytest.mark.parametrize(
    ("rows", "times", "ran_on", "repeated"),
    [
        (ROWS.repeat(2, 1), 2, 5, 5),
        (torch.cat((ROWS, ROWS + 1)), 2, 10, 0),
        (ROWS, 1, 5, 0),
    ],
    ids=["the_checked_rows_twice_over", "rows_of_their_own", "the_checked_step"],
)
def test_the_reference_of_copied_rows_is_vllms_moe_on_the_rows_copied(
    rows, times, ran_on, repeated, monkeypatch
):
    """vLLM's MoE at twice the rows can sit much further from the layer kernel on identical rows than at the checked
    step's rows (Kimi-K3 at 10 rows, Kimi-K3.1 at 14), so a step that is the checked step's rows over again runs it
    on those rows alone, repeated, whichever the model; a step with rows of its own runs it on every row."""
    ran = []
    context = ModuleType("vllm.forward_context")
    context.get_forward_context = lambda: SimpleNamespace(is_padding=None)
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, context.__name__, context)
    layer = SimpleNamespace(mlp=lambda x: ran.append(x.shape[0]) or 2 * x)
    out, said = reference_moe(layer, rows, times, None)
    assert ran == [ran_on] and said == repeated and torch.equal(out, 2 * rows)


class _CountingMoe(SimpleNamespace):
    """A layer's ``mlp``: its weights, and the rows of each run."""

    def __call__(self, rows):
        self.ran.append(rows.shape[0])
        return 2 * rows


@pytest.mark.parametrize(
    ("plan", "rows", "times", "ran", "repeated", "projected"),
    [
        (MLA, 5, 2, [5], 5, []),
        (DSA, 5, 2, [5], 5, []),
        (MLA, 8, 1, [5, 5], 0, [5, 5, 8]),
        (DSA, 8, 1, [8, 5, 5], 0, []),
        (MLA, 8, 2, [5, 5], 8, [5, 5, 8]),
    ],
    ids=["kimi_k3_5_twice", "kimi_k3_1_5_twice", "kimi_k3_8", "kimi_k3_1_8", "kimi_k3_8_twice"],
)
def test_a_layers_check_runs_vllms_moe_on_the_rows_it_tells_its_reference(
    plan, rows, times, ran, repeated, projected, monkeypatch
):
    """A layer's check tells its reference which rows to run: of a step that is the checked step's rows twice over,
    for either model, those rows alone, repeated; of Kimi-K3's 8 rows, in calls of 5 rows. Where the MoE's reference
    is split, the stream is also measured against vLLM's o_proj of the checked step's rows, in the same calls and in
    one call. This stand-in kernel's MoE output is under its bound, so Kimi-K3.1's layer of 8 rows is looked at again
    in calls of 5 rows (``batched_referee``)."""
    hidden, experts, i = 8, 32, 2
    ran_o_proj = []

    class OProj:
        weight = torch.ones(hidden, hidden)

        def __call__(self, x):
            ran_o_proj.append(x.shape[0])
            return x, None

    def weight(*shape):
        return SimpleNamespace(weight=torch.ones(*shape))

    mlp = _CountingMoe(
        ran=[],
        gate=SimpleNamespace(
            weight=torch.ones(experts, hidden), e_score_correction_bias=torch.zeros(experts)
        ),
        experts=SimpleNamespace(
            w13_weight=torch.ones(experts, 4),
            w2_weight=torch.ones(experts, 4),
            w13_weight_scale=torch.ones(experts),
            w2_weight_scale=torch.ones(experts),
        ),
        shared_experts=SimpleNamespace(gate_up_proj=weight(4, hidden), down_proj=weight(hidden, 4)),
        routed_expert_down_proj=weight(4, hidden),
        routed_expert_up_proj=weight(hidden, 4),
        routed_expert_norm=weight(4),
        routed_output_transform=SimpleNamespace(row_sharded=True),
    )
    layer = SimpleNamespace(
        mlp=mlp,
        self_attn=SimpleNamespace(o_proj=OProj()),
        mlp_res_proj=weight(1, hidden),
        mlp_res_norm=weight(hidden),
        post_attention_layernorm=weight(hidden),
        is_block_write_layer=False,
        prev_valid_blocks=1,
    )
    model = SimpleNamespace(layers=[None, None, layer], aux_hidden_state_layers=())

    class Kernel:
        def __call__(self, **call):
            return call["out"].copy_(call["prefix"])

        def serving(self, **call):
            return FallbackReason.NO_SCHEMA  # the launch's rows and route are not read

    linear = ModuleType("vllm.models.kimi_k3.amd.linear")
    vars(linear)["_apply_attn_res"] = lambda stream, *args, **kwargs: stream
    distributed = ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: SimpleNamespace(rank_in_group=0, cpu_group=None)
    context = ModuleType("vllm.forward_context")
    context.get_forward_context = lambda: SimpleNamespace(is_padding=None)
    packages = ("vllm", "vllm.models", "vllm.models.kimi_k3", "vllm.models.kimi_k3.amd")
    for module in (*map(ModuleType, packages), linear, distributed, context):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(layer_kernels, "kimi_k3_layer_post", Kernel())
    stream = torch.arange(rows * hidden, dtype=torch.float32).view(rows, hidden) + 1
    bank = torch.ones(rows, 2, hidden)
    record = SimpleNamespace(
        layer=i,
        handed={True: (torch.ones(rows, hidden), stream, bank)},
        theirs=(stream, bank[:, :1], 2 * stream),
        states=(),
    )
    layer_kernels.forget()
    check = repeated_layer(model, plan, record, times, True)
    layer_kernels.forget()
    assert mlp.ran == ran and check.repeated == repeated and ran_o_proj == projected
    measured = [
        (what, bound) for what, bound, _ in check.gaps if what.startswith("the stream on the kernels'")
    ]
    assert measured == (
        [
            ("the stream on the kernels' own input", None),
            ("the stream on the kernels' own input, vLLM's o_proj in one call", 40.0),
        ]
        if projected
        else []
    )


@pytest.mark.parametrize(
    ("count", "times", "at_once", "ran", "repeated"),
    [
        (8, 1, 5, [5, 5], 0),
        (9, 1, 5, [5, 5], 0),
        (5, 1, 5, [5], 0),
        (16, 2, 5, [5, 5], 8),
        (8, 1, 0, [8], 0),
    ],
    ids=["eight_rows", "nine_rows", "five_rows", "eight_rows_twice_over", "one_call"],
)
def test_the_reference_runs_vllms_moe_a_few_rows_a_call(count, times, at_once, ran, repeated, monkeypatch):
    """Told how many rows a call takes, the reference runs vLLM's MoE on that many at a time, every call full, and
    returns every row's own output in the rows' order."""
    calls = []
    context = ModuleType("vllm.forward_context")
    context.get_forward_context = lambda: SimpleNamespace(is_padding=None)
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, context.__name__, context)
    layer = SimpleNamespace(mlp=lambda x: calls.append(x.shape[0]) or 2 * x)
    first = torch.arange(count // times * 4, dtype=torch.float32).view(count // times, 4)
    rows = first.repeat(times, 1)
    out, said = reference_moe(layer, rows, times, None, at_once)
    assert calls == ran and said == repeated and torch.equal(out, 2 * rows)


@pytest.mark.parametrize("new_block", [False, True], ids=["inside_a_block", "new_block"])
def test_the_reference_stream_is_vllms_o_proj_a_few_rows_a_call_on_the_handed_stream(new_block):
    """The reference stream is vLLM's o_proj of the handed o_proj input, every call full, added to the handed stream;
    where the layer starts a block it is o_proj's output alone and the handed stream is not read."""
    calls = []
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(o_proj=lambda x: (calls.append(x.shape[0]) or 3 * x, None)),
        is_block_write_layer=new_block,
    )
    core = torch.arange(32, dtype=torch.float32).view(8, 4)
    stream = torch.full((8, 4), float("nan")) if new_block else torch.ones(8, 4)
    got = reference_stream(layer, core, stream, 5)
    assert calls == [5, 5] and torch.equal(got, 3 * core if new_block else 1 + 3 * core)


@pytest.mark.parametrize(
    ("step_off", "same_off", "whole_off", "is_ok"),
    [
        (0.005, 0.1, 0.0001, True),
        (0.005, 0.0001, 0.1, False),
        (0.03, 0.0001, 0.0001, False),
        (0.005, None, None, True),
        (0.03, None, None, False),
    ],
    ids=["split_apart", "one_call_apart", "step_apart", "no_reference_within", "no_reference_apart"],
)
def test_the_stream_is_held_to_vllms_o_proj_in_one_call_on_the_kernels_input(
    step_off, same_off, whole_off, is_ok
):
    """The stream is held by its bound to vLLM's own step's and to vLLM's o_proj in one call on the kernels' own
    input; how far it is from that o_proj a few rows a call is reported beside them and decides nothing."""
    stream = torch.arange(1.0, 65.0).view(8, 8)
    bank = torch.ones(8, 1, 8)
    ours, theirs = [stream, bank, stream], [stream * (1 + step_off), bank, stream]
    same = None if same_off is None else stream * (1 + same_off)
    whole = None if whole_off is None else stream * (1 + whole_off)
    check = layer_check(1, ours, theirs, same_input=stream, same_stream=same, whole_stream=whole)
    ok, measured = check_verdict([check], MLA)
    assert ok is is_ok
    assert ("the stream on the kernels' own input" in measured) is (same_off is not None)
    assert ("vLLM's o_proj in one call" in measured) is (whole_off is not None)


@pytest.mark.parametrize(("at_once", "ran"), [(5, [5, 5]), (0, [8])], ids=["split", "as_it_is"])
def test_o_proj_runs_a_few_rows_a_call_for_the_block_whoever_calls_it(at_once, ran):
    """For the block o_proj runs a few rows a call through every module that holds it, returns every row's own
    output, and is as it was after the block, one that raised too."""
    calls = []

    class OProj(torch.nn.Module):
        def forward(self, x):
            calls.append(x.shape[0])
            return 3 * x, None

    o_proj = OProj()
    holder = torch.nn.Module()
    holder.o_proj = o_proj
    rows = torch.arange(32, dtype=torch.float32).view(8, 4)
    with pytest.raises(KeyError), linear_by_rows(o_proj, at_once):
        assert torch.equal(holder.o_proj(rows)[0], 3 * rows)
        raise KeyError
    assert calls == ran
    calls.clear()
    holder.o_proj(rows)
    assert calls == [8] and "forward" not in vars(o_proj)


@pytest.mark.parametrize(
    ("scale", "is_ok"),
    [(1.0, True), (1.001, True), (1.1, False)],
    ids=["equal", "a_thousandth_off", "a_tenth_large"],
)
def test_the_first_gemm_in_one_call_is_held_to_the_streams_bound_and_the_layer_with_it_to_none(scale, is_ok):
    """What an MLA layer of 6 to 9 rows adds: its first GEMM's output on the kernels' side against vLLM's in one call
    is held to 40 dB; the kernels' stream against vLLM's layer with that GEMM in one call is only measured."""
    stream, bank = torch.ones(8, 8), torch.ones(8, 2, 8)
    check = layer_check(1, [stream, bank, stream], [stream, bank, stream])
    added = first_gemm_gaps(scale * stream, stream, stream, 2 * stream)
    check = type(check)(check.layer, (*check.gaps, *added), *check[2:])
    plan = Plan(frozenset(), 1e-5, 0.0, "layers.1.self_attn", "MLA", frozenset({2}))
    is_passed, measured = check_verdict([check], plan)
    assert is_passed == is_ok
    assert "the first GEMM on the kernels' own input, vLLM's in one call " in measured
    if is_ok:
        assert "the stream against vLLM's layer with its first GEMM in one call 6.0 dB" in measured


def test_calls_of_keeps_copies_of_every_call_for_the_block_alone():
    """The check reads the attention's GEMM as the last of the kernels' side's calls of it: every call's input and
    first output are copied, in order, and none after the block."""

    class Linear(torch.nn.Module):
        def forward(self, x):
            return 3 * x, None

    linear, rows = Linear(), torch.ones(2, 4)
    with calls_of(linear) as calls:
        linear(rows)
        rows.mul_(2)
        linear(rows)
    linear(rows)
    assert [(x[0, 0].item(), y[0, 0].item()) for x, y in calls] == [(1.0, 3.0), (2.0, 6.0)]


@pytest.mark.parametrize(
    ("plan", "count", "at_once"),
    [(MLA, 5, 0), (MLA, 6, 5), (MLA, 8, 5), (MLA, 9, 5), (MLA, 10, 0), (DSA, 7, 0), (DSA, 8, 0)],
    ids=["k3_5", "k3_6", "k3_8", "k3_9", "k3_10", "k3_1_7", "k3_1_8"],
)
def test_only_kimi_k3s_reference_between_5_and_10_rows_is_split(plan, count, at_once):
    """Kimi-K3's check of 6 to 9 rows runs vLLM's MoE 5 rows a call; every other step's runs it in one call."""
    assert reference_rows(plan, count) == at_once


@pytest.mark.parametrize(
    "fault",
    [lambda out: 1.1 * out, lambda out: torch.cat((torch.zeros_like(out[:1]), out[1:]))],
    ids=["a_tenth_large", "a_row_lost"],
)
def test_kimi_k3s_check_of_a_one_request_step_fails_a_wrong_moe_output(fault):
    """At a one-request step's 5 rows Kimi-K3's plan holds the MoE's output to Kimi-K3.1's bounds: an output a
    tenth large (20 dB on every row) fails it, as one with a row lost does."""
    theirs = torch.ones(5, 8, dtype=torch.float64)
    assert not check_of_moe(MLA, fault(theirs), theirs)[0]


@pytest.mark.parametrize(
    ("total_db", "worst_db", "is_ok"),
    [(21.5, 17.5, True), (20.5, 17.5, False), (21.5, 16.5, False)],
    ids=["within", "under_on_all_rows", "under_on_a_row"],
)
def test_kimi_k3_1s_moe_bounds_under_7_rows_are_unchanged(total_db, worst_db, is_ok):
    """Under 7 rows Kimi-K3.1 keeps 21 dB on all rows together and 17 dB on each, as Kimi-K3 does under 10 rows;
    these are also ``layer_check``'s without bounds given."""
    assert moe_bounds(DSA, 5) == moe_bounds(DSA, 6) == moe_bounds(MLA, 5) == (21.0, 17.0)
    assert check_of_moe_at(DSA, total_db, worst_db)[0] is is_ok
    ours, theirs = moe_output_at(total_db, worst_db)
    stream, bank = torch.ones(5, 8), torch.ones(5, 2, 8)
    checks = [layer_check(2, [stream, bank, ours], [stream, bank, theirs], same_input=theirs)]
    assert check_verdict(checks, DSA)[0] is is_ok


@pytest.mark.parametrize(
    ("total_db", "worst_db", "is_ok"),
    [(20.1, 16.2, True), (17.5, 16.2, False), (20.1, 14.5, False)],
    ids=["its_first_check_on_vllm_0_35", "under_on_all_rows", "under_on_a_row"],
)
def test_kimi_k3_1s_one_request_step_of_7_rows_has_kimi_k3s_lower_bounds(total_db, worst_db, is_ok):
    """Kimi-K3.1's one-request step of 7 rows (8 tokens to aiter) and more have Kimi-K3's bounds at 10 rows, 18 and
    15 dB: the 20.1 dB on all rows and 16.2 dB on the worst row its first check on vLLM 0.35.0 measured pass."""
    assert moe_bounds(DSA, 7) == moe_bounds(DSA, 14) == moe_bounds(MLA, 10) == (18.0, 15.0)
    assert check_of_moe_at(DSA, total_db, worst_db, rows=7)[0] is is_ok


K3_MOE = SimpleNamespace(
    experts=SimpleNamespace(
        moe_config=SimpleNamespace(
            hidden_dim=3584, intermediate_size_per_partition=384, num_local_experts=896, experts_per_token=16
        )
    )
)


def tuned_key(token, q_dtype_a="torch.float4_e2m1fn_x2", cu_num=256, model_dim=3584):
    return ("gfx950", cu_num, token, model_dim, 384, 896, 16, "ActivationType.Situv2", "torch.bfloat16",
            q_dtype_a, "torch.float4_e2m1fn_x2", "QuantType.per_1x32", True, False)  # fmt: skip


def tuned_row(block_m, first, second):
    return {"block_m": block_m, "kernelName1": first, "kernelName2": second}


def test_the_checks_line_says_aiters_tuned_row_for_vllms_moe(monkeypatch):
    """The check's line says what aiter's fused MoE has for vLLM's MoE at the step's rows, the reference's:
    the block_m and the two stage kernels of its tuned row, read from the tables aiter has loaded under the
    tokens rounded as aiter rounds them, of the MoE's shape on this device."""
    fused = ModuleType("aiter.fused_moe")
    fused.get_padded_M = lambda m: 1 << (m - 1).bit_length()
    fused.get_cu_num = lambda: 256
    fused.cfg_2stages = (
        {
            tuned_key(16): tuned_row(16, "g1_16", "g2_16"),
            tuned_key(8): tuned_row(16, "g1_8", "g2_8"),
            tuned_key(16, cu_num=304): tuned_row(32, "other_device", "other_device"),
            tuned_key(16, model_dim=7168): tuned_row(32, "other_shape", "other_shape"),
        },
        {},
    )
    fused.cfg_2stages_by_file = {}
    monkeypatch.setitem(sys.modules, "aiter.fused_moe", fused)
    assert aiter_moe_choice(K3_MOE, 10) == (
        "; aiter's tuned row for vLLM's MoE at 10 rows (16 tokens): block_m 16, stage 1 g1_16, stage 2 g2_16"
    )
    fused.cfg_2stages[0][tuned_key(16, "torch.float8_e4m3fn")] = tuned_row(32, "moe1", "moe2")
    assert aiter_moe_choice(K3_MOE, 10).endswith(
        "block_m 16, stage 1 g1_16, stage 2 g2_16 (torch.float4_e2m1fn_x2 in) or block_m 32, stage 1 moe1, "
        "stage 2 moe2 (torch.float8_e4m3fn in)"
    )
    assert aiter_moe_choice(K3_MOE, 64) == ""


@pytest.mark.parametrize(
    "aiter",
    [None, ModuleType("aiter.fused_moe"), SimpleNamespace(get_padded_M=lambda m: m, cfg_2stages=None)],
    ids=["not_loaded", "without_tables", "no_table_loaded"],
)
def test_the_checks_line_says_nothing_of_aiters_choice_without_aiter(monkeypatch, aiter):
    """Where aiter's fused MoE is not loaded, or has no table or names of the kind read, the line says nothing of
    aiter's choice, and nothing raises."""
    if aiter is None:
        monkeypatch.delitem(sys.modules, "aiter.fused_moe", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "aiter.fused_moe", aiter)
    assert aiter_moe_choice(K3_MOE, 10) == ""
    assert aiter_moe_choice(SimpleNamespace(), 10) == ""
    assert aiter_moe_choice(None, 10) == ""


@pytest.fixture
def decoder(monkeypatch, fake):
    """The layer kernels' route as vLLM's decoder reaches it, vLLM stood in: (the route's entry; vLLM's forward
    context; what a run of vLLM's own forward saw of AKLR, once a run: what AKLR's aiter provider answered a call
    made inside it, and what a callee another route of AKLR's is hooked on returned there, ``aklr(inside)`` from
    the route and ``aiter(inside)`` from vLLM's own; vLLM's own forward, which the hook runs for a step the route
    hands back, and which stands in for vLLM's own run of a PIECEWISE graph as well)."""
    context = SimpleNamespace(
        is_padding=None, attn_metadata=None, cudagraph_runtime_mode="NONE", ubatch_slices=None
    )
    answers = []
    layer_kernels.forget()
    monkeypatch.setitem(aiter_provider.SELECTORS, "rmsnorm", (2, lambda args, kwargs: "aklr's"))
    monkeypatch.setattr(aiter_provider, "ready", lambda: True)
    fake.declare(lambda x: f"aklr({x})")
    hook.install()

    def vllms_forward(self, *args, **kwargs):
        asked = aiter_provider.provider.select(SimpleNamespace(name="rmsnorm"), (), {})
        answers.append((asked, caller("inside")))
        if self == "a model whose forward fails":
            raise RuntimeError("vLLM's forward failed")
        return "vLLM's"

    vllm = ModuleType("vllm")
    vllm.envs = ModuleType("vllm.envs")
    vllm.envs.VLLM_K3_SP_PREFILL_MIN_TOKENS = 4096
    vllm.config = ModuleType("vllm.config")
    vllm.config.CUDAGraphMode = SimpleNamespace(PIECEWISE="PIECEWISE")
    vllm.forward_context = ModuleType("vllm.forward_context")
    vllm.forward_context.get_forward_context = lambda: context
    vllm.forward_context.is_forward_context_available = lambda: True
    for module in (vllm, vllm.envs, vllm.config, vllm.forward_context):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(layer_kernels, "original", lambda route: vllms_forward)
    yield route_of("vllm.models.kimi_k3.amd.linear.KimiLinearModel.forward"), context, answers, vllms_forward
    layer_kernels.forget()


@pytest.mark.parametrize("micro", [False, True])
def test_the_layer_kernels_leave_a_step_run_as_micro_batches_to_vllm(decoder, monkeypatch, micro):
    route = decoder[0]
    read = []

    class Context:
        """A step of a PIECEWISE graph, which the route leaves once it is past the micro-batch check."""

        attn_metadata = {}
        ubatch_slices = [slice(0, 5)] if micro else None

        @property
        def cudagraph_runtime_mode(self):
            read.append(True)
            return "PIECEWISE"

    monkeypatch.setattr(sys.modules["vllm.forward_context"], "get_forward_context", Context)
    rows = torch.arange(5)  # one request's verify step, which the committed schemas hold
    assert route(SimpleNamespace(), rows, rows, None) is FallbackReason.OUT_OF_CONTRACT
    # one buffer a card: a step run as micro-batches is vLLM's before the route reads the step's graph mode
    assert bool(read) is not micro


def route_of(callee):
    """The route AKLR declares on vLLM's ``callee``; a test of one this vLLM's declares none on is skipped (a
    route on vLLM's graph machinery is declared only where the installer would take it, ``graph_route``)."""
    routes = [declared.route for declared in DECLARED if declared.callee == callee]
    if not routes:
        pytest.skip(f"no route on {callee} on this vLLM")
    (route,) = routes
    return route


GRAPHS = "vllm.v1.worker.gpu.cudagraph_utils"
# vLLM's decoder as the worker holds it, and another model of the worker's (the draft)
DECODER = type("KimiLinearForCausalLM", (), {"__module__": "vllm.models.kimi_k3.amd.linear"})()
DRAFT = type("DSparkDraftModel", (), {"__module__": "vllm.models.kimi_k3.amd.akr_draft"})()
# the model the engine loads on the Kimi-K3.1 image and its graph manager runs: the decoder is its language model
LOADED = type("KimiK3ForConditionalGeneration", (), {"__module__": "vllm.models.kimi_k3.amd.model"})()
LOADED.language_model = DECODER
# a wrapper of the same kind around the draft
LOADED_DRAFT = type("DraftForConditionalGeneration", (), {"__module__": "vllm.models.kimi_k3.amd.model"})()
LOADED_DRAFT.language_model = DRAFT


def asks_aklr():
    """What AKLR's aiter provider answers a call made now."""
    return aiter_provider.provider.select(SimpleNamespace(name="rmsnorm"), (), {})


def capture_window(tokens, is_full):
    """vLLM prepares a capture window's dummy batch for a graph of ``tokens`` tokens, FULL or PIECEWISE: the
    route on it hands the call back, vLLM's own prepares the batch."""
    prepare = route_of(f"{GRAPHS}.prepare_inputs_to_capture")
    assert isinstance(prepare(48, tokens, None, None, None, None, None, is_full), FallbackReason)


def route_lines(caplog, kind):
    """The layer kernels' route's lines of one kind, as logged."""
    start = f"aklr layer kernels route {kind}"
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(start)]


@pytest.mark.parametrize(
    ("rows", "marked", "is_capturing", "window", "is_own"),
    [
        (128, [False] * 128, False, None, True),
        (4095, [False] * 4095, False, None, True),
        (5, [False] * 5, False, None, True),
        (4096, [False] * 4096, False, None, False),
        (128, [True] * 128, False, None, False),
        (135, [True] * 135, False, (135, True), False),
        (135, [True] * 135, False, (135, False), True),
        (135, [True] * 135, False, (140, False), False),
        (4096, [True] * 4096, False, (4096, False), False),
        (128, None, False, None, False),
        (128, [False] * 128, True, None, False),
    ],
    ids=[
        "a_small_eager_step",
        "the_largest_small_step",
        "five_rows_that_are_no_verify_step",
        "a_step_vllm_may_run_sequence_parallel",
        "a_dummy_pass_outside_a_capture_window",
        "the_warm_up_pass_of_a_full_graph",
        "the_warm_up_pass_of_a_small_piecewise_graph",
        "a_dummy_pass_of_another_size_than_the_windows",
        "the_warm_up_pass_of_a_piecewise_graph_vllm_may_run_sequence_parallel",
        "rows_vllm_does_not_mark",
        "inside_a_graph_capture",
    ],
)
def test_a_small_eager_step_the_kernels_leave_is_vllms_own_forward_with_aklr_standing_aside(
    decoder, monkeypatch, rows, marked, is_capturing, window, is_own
):
    """A small eager step is bound by the host, and being asked costs AKLR more there than its kernels win: its
    aiter provider at every aiter call, and every route of the vLLM plugin at every hooked call (some thousand a
    step, each running the route and AKLR's dispatch to hand the call back). Where the layer kernels do not take
    such a step (real rows, fewer than vLLM's sequence-parallel prefill takes, outside a graph capture), the
    route runs vLLM's own forward with the provider declining and the routes standing aside inside it: a hooked
    callee is vLLM's own there, its route not entered. A larger step, a FULL graph's capture and the eager pass
    of its window (a dummy batch, every row marked as padding: the kernels the graph records are warmed there) go
    back to vLLM, whose forward the hook then runs with the provider and the routes asked, as before. The eager
    pass of a small PIECEWISE graph's window is vLLM's own too: that graph is captured with AKLR standing aside,
    and what it records is warmed on the pass before."""
    route, context, answers, vllms_forward = decoder
    if window is not None:
        capture_window(*window)
    context.is_padding = None if marked is None else torch.tensor(marked)
    context.cudagraph_runtime_mode, context.attn_metadata = "FULL", None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: is_capturing)
    positions = SimpleNamespace(size=lambda dim: rows, is_cuda=is_capturing)
    step = ("a model", torch.zeros(rows, dtype=torch.long), positions, None)
    result = route(*step)
    if is_own:
        assert (result, answers) == ("vLLM's", [(None, "aiter(inside)")])
    else:
        assert (result, answers) == (FallbackReason.NO_WORKLOAD, [])
        assert vllms_forward(*step) == "vLLM's" and answers == [("aklr's", "aklr(inside)")]
    assert (asks_aklr(), caller("after")) == ("aklr's", "aklr(after)")


def test_on_a_vllm_without_sequence_parallel_prefill_a_step_the_kernels_leave_goes_back_as_it_is(
    decoder, monkeypatch
):
    """vLLM 0.34.0, which Kimi-K3 runs on, has no sequence-parallel prefill and no token count it starts at: the
    route knows no small eager step there, and a step the layer kernels do not take goes back to vLLM with the
    provider asked."""
    route, context, answers, vllms_forward = decoder
    monkeypatch.delattr(sys.modules["vllm.envs"], "VLLM_K3_SP_PREFILL_MIN_TOKENS")
    context.is_padding = torch.zeros(128, dtype=torch.bool)
    context.cudagraph_runtime_mode, context.attn_metadata = "FULL", None
    positions = SimpleNamespace(size=lambda dim: 128, is_cuda=False)
    step = ("a model", torch.zeros(128, dtype=torch.long), positions, None)
    assert (route(*step), answers) == (FallbackReason.NO_WORKLOAD, [])
    assert vllms_forward(*step) == "vLLM's" and answers == [("aklr's", "aklr(inside)")]


@pytest.mark.parametrize(
    ("model", "rows", "is_own"),
    [
        (DECODER, 135, True),
        (LOADED, 135, True),
        (DECODER, 4095, True),
        (DECODER, 4096, False),
        (LOADED, 4096, False),
        (DRAFT, 135, False),
        (LOADED_DRAFT, 135, False),
    ],
    ids=[
        "a_mixed_steps_graph",
        "the_graph_of_the_model_that_holds_the_decoder",
        "the_largest_small_graph",
        "a_graph_vllm_may_run_sequence_parallel",
        "such_a_graph_of_the_model_that_holds_the_decoder",
        "another_models_graph",
        "the_graph_of_a_model_that_holds_another",
    ],
)
def test_a_small_piecewise_graph_of_the_decoder_is_captured_and_replayed_with_aklr_standing_aside(
    decoder, caplog, model, rows, is_own
):
    """With vLLM's breakable CUDA graphs and capture sizes up to its largest step, a step with a prefill in it is
    no eager step: it replays the PIECEWISE graph of the next size, and vLLM's model forward does not run. What
    runs is what the capture recorded, and between the recorded segments vLLM's attention functions, in Python
    at every replay. So the decoder's PIECEWISE graphs of fewer tokens than vLLM's sequence-parallel prefill
    takes are run with AKLR's aiter provider declining and its vLLM routes standing aside, capture and replay
    alike (one decision by the graph's size): the capture records vLLM's own kernels, and a replay's Python is
    vLLM's own. The graph manager runs the model the engine loaded, which on the image holds the decoder as its
    language model: its graphs are the decoder's. Larger graphs and another model's go back to vLLM as they are;
    of another model's small graphs
    the route says once that AKLR stays in them, naming the model."""
    _, _, answers, _ = decoder
    run = route_of(f"{GRAPHS}.CudaGraphManager.run_pw_graph")
    caplog.set_level("WARNING")
    for _ in range(2):
        result = run("a graph manager", model, {"positions": torch.zeros(rows, dtype=torch.long)})
    if is_own:
        assert (result, answers) == ("vLLM's", [(None, "aiter(inside)")] * 2)
    else:
        assert (result, answers) == (FallbackReason.NO_WORKLOAD, [])
    assert (asks_aklr(), caller("after")) == ("aklr's", "aklr(after)")
    kept = route_lines(caplog, "keeps AKLR in")
    named = {DRAFT: "DSparkDraftModel", LOADED_DRAFT: "DraftForConditionalGeneration"}.get(model)
    assert len(kept) == (named is not None) and all(named in line and "135" in line for line in kept)


def test_the_route_says_once_which_served_step_replayed_a_small_piecewise_graph(decoder, caplog):
    """A server's log has to tell that its mixed steps were run aside: the route says once that it captures the
    small PIECEWISE graphs so (at the first of them, a dummy batch), and once what the first served step that
    replayed one was: its real rows, its requests as vLLM's KDA metadata counts them, the graph's size."""
    _, context, _, _ = decoder
    run = route_of(f"{GRAPHS}.CudaGraphManager.run_pw_graph")
    kind = "runs vLLM's own PIECEWISE graph for"
    caplog.set_level("WARNING")
    for size in (140, 135):
        context.is_padding = torch.ones(size, dtype=torch.bool)
        run("a graph manager", DECODER, {"positions": torch.zeros(size, dtype=torch.long)})
    assert len(route_lines(caplog, kind)) == 1 and "140 tokens" in route_lines(caplog, kind)[0]
    for real, verifying in ((133, 1), (138, 2)):
        context.is_padding = torch.arange(140) >= real
        context.attn_metadata = {
            "layers.0.attn": SimpleNamespace(num_prefills=1, num_decodes=0, num_spec_decodes=verifying)
        }
        run("a graph manager", DECODER, {"positions": torch.zeros(140, dtype=torch.long)})
    captured, replayed = route_lines(caplog, kind)
    assert "captured and replayed" in captured
    assert "133 real rows" in replayed and "the graph of 140 tokens" in replayed
    assert "1 prefilling, 0 decoding, 1 verifying drafts" in replayed


def test_the_route_says_once_a_reason_why_a_step_under_the_sequence_parallel_size_keeps_aklr(
    decoder, monkeypatch, caplog
):
    """A step under vLLM's sequence-parallel size that the kernels leave and that is not run aside keeps AKLR's
    provider and routes: the route says why, once per reason, with the first such step's rows and requests. A
    larger step is none of them and gets no line."""
    route, context, _, _ = decoder
    context.attn_metadata = {
        "layers.0.attn": SimpleNamespace(num_prefills=1, num_decodes=0, num_spec_decodes=15)
    }

    def step(rows, marked, is_capturing=False):
        context.is_padding = marked
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: is_capturing)
        positions = SimpleNamespace(size=lambda dim: rows, is_cuda=is_capturing)
        taken = route("a model", torch.zeros(rows, dtype=torch.long), positions, None)
        assert taken == FallbackReason.NO_WORKLOAD

    caplog.set_level("WARNING")
    for rows in (203, 133):
        step(rows, None)
        step(rows, torch.ones(rows, dtype=torch.bool))
        step(rows, torch.zeros(rows, dtype=torch.bool), is_capturing=True)
    step(4096, None)
    lines = route_lines(caplog, "keeps AKLR in")
    assert len(lines) == 3 and all("203 rows" in line for line in lines)
    assert all("1 prefilling, 0 decoding, 15 verifying drafts" in line for line in lines)
    reasons = ("no padding marks", "every row is padding", "inside a graph capture")
    assert [next(why for why in reasons if why in line) for line in lines] == list(reasons)


def test_what_vllm_runs_on_its_own_is_asked_of_neither_the_provider_nor_a_route(decoder):
    """ "vLLM's own" has to mean vLLM's own: the reference side of the layer kernels' first-step check (vLLM's
    layer, its attention-residual op on the kernels' stream, its MoE on the launch's rows) and a step the route
    hands back whole run in one block, in which AKLR's aiter provider declines every aiter call and every route
    of the vLLM plugin stands aside. Otherwise the kernels are held to whatever kernel of AKLR's the provider or
    a route happens to serve there. The block ends with what it found, after an exception too, and inside a
    block that already declines."""
    assert (asks_aklr(), caller("before")) == ("aklr's", "aklr(before)")
    with vllms_own():
        assert (asks_aklr(), caller("inside")) == (None, "aiter(inside)")
        with vllms_own():
            assert (asks_aklr(), caller("nested")) == (None, "aiter(nested)")
        assert (asks_aklr(), caller("inside")) == (None, "aiter(inside)")
    assert (asks_aklr(), caller("after")) == ("aklr's", "aklr(after)")
    with pytest.raises(RuntimeError, match="vLLM's layer failed"), vllms_own():
        raise RuntimeError("vLLM's layer failed")
    assert (asks_aklr(), caller("after")) == ("aklr's", "aklr(after)")
    with aiter_provider.declining():
        with vllms_own():
            assert asks_aklr() is None
        assert asks_aklr() is None and caller("in the outer block") == "aklr(in the outer block)"
    assert asks_aklr() == "aklr's"


def test_the_provider_answers_again_after_a_small_eager_step_that_raises_or_was_inside_a_declining_block(
    decoder,
):
    """The provider declines and the routes stand aside for the length of vLLM's forward and no longer: after a
    forward that raises they answer again, and a step inside a block that already declines leaves the block
    declining."""
    route, context, answers, _ = decoder
    context.is_padding = torch.zeros(128, dtype=torch.bool)
    positions = SimpleNamespace(size=lambda dim: 128, is_cuda=False)
    with pytest.raises(RuntimeError, match="vLLM's forward failed"):
        route("a model whose forward fails", torch.zeros(128, dtype=torch.long), positions, None)
    assert answers == [(None, "aiter(inside)")]
    assert (asks_aklr(), caller("after")) == ("aklr's", "aklr(after)")
    with aiter_provider.declining():
        assert route("a model", torch.zeros(128, dtype=torch.long), positions, None) == "vLLM's"
        assert asks_aklr() is None and caller("in the outer block") == "aklr(in the outer block)"
    assert asks_aklr() == "aklr's"


@pytest.fixture
def step_watches(monkeypatch):
    """The plugin's step watches, none of them the layer kernels' fail-stop before the test or after it."""
    monkeypatch.setattr(plugin, "AFTER_STEP", [])
    layer_fail_stop.unwatch()
    yield plugin.AFTER_STEP
    layer_fail_stop.unwatch()


def after_steps(watches, steps):
    """What the plugin's hook does after each of ``steps`` steps of a worker."""
    for _ in range(steps):
        for watch in list(watches):
            watch()


def test_a_route_that_will_serve_no_step_leaves_no_watch_after_a_step(step_watches):
    """The layer kernels' fail-stop is watched from the kernels' first launch on. Once the route has said that
    every step stays with vLLM there is nothing to check after a step: the watch is gone from the plugin's hook,
    whatever a kernel's FAILED word holds."""
    health = torch.ones(4, dtype=torch.int32)
    layer_fail_stop.watch(SimpleNamespace(health=health), None, 0, 1)
    assert step_watches == [layer_fail_stop.after_step]
    layer_fail_stop.unwatch()
    assert step_watches == []
    after_steps([layer_fail_stop.after_step], 2 * layer_fail_stop.CHECK_EVERY)


def test_a_fail_stop_set_up_inside_inference_mode_goes_on_outside_it(step_watches):
    """vLLM's kernel warm-up runs the worker's steps, and the plugin's hook after each, inside
    torch.inference_mode; the engine's steps run the hook outside it. A watch set up and first run in a warm-up
    step goes on after the engine's steps, and stops the engine once a kernel's FAILED word is set."""
    with torch.inference_mode():
        health = torch.zeros(4, dtype=torch.int32)
        layer_fail_stop.watch(SimpleNamespace(health=health), None, 0, 1)
        after_steps(step_watches, 1)
    after_steps(step_watches, 2 * layer_fail_stop.CHECK_EVERY)
    with torch.inference_mode():
        health[0] = 1
    with pytest.raises(RuntimeError, match=r"TP ranks \[0\] gave up an in-kernel wait"):
        after_steps(step_watches, 2 * layer_fail_stop.CHECK_EVERY)


@pytest.mark.parametrize(("step_seconds", "waits"), [(300, 300), (1200, 1200), (5, 10)])
def test_the_layer_kernels_waits_last_as_long_as_vllm_lets_a_step_run(
    step_watches, monkeypatch, step_seconds, waits
):
    """kimi_k3_layer_post's launch waits in the kernel on every other rank, and a wait that gives up stops the
    engine. A TP rank late to a step delays vLLM's own layers as long, and stops the server only at vLLM's timeout
    on the step: from the watch on the group's waits give up no sooner, and never sooner than the kernel's own
    timeout; so do kimi_k3_kda_pre's, one card's, whose state keeps the same ``wait_seconds``. A group that keeps
    none is left as it is."""
    vllm = ModuleType("vllm")
    vllm.envs = ModuleType("vllm.envs")
    vllm.envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS = step_seconds
    for module in (vllm, vllm.envs):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    health = torch.zeros(4, dtype=torch.int32)
    group, one_cards = SimpleNamespace(health=health, wait_seconds=10), SimpleNamespace(health=health)
    layer_fail_stop.watch(group, None, 0, 1)
    layer_fail_stop.watch(one_cards, None, 0, 1)
    assert group.wait_seconds == waits and vars(one_cards) == {"health": health}


def test_the_layer_kernels_fail_stop_checks_the_failed_word_of_every_group_it_watches(step_watches):
    """The route sets up and watches one group state a kernel package it serves (kimi_k3_layer_post's and
    kimi_k3_kda_pre's: a package a kernel's sources), however many, some from a later step than the first launch's:
    a wait that gave up in the last group watched stops the engine as one in the first does."""
    healths = [torch.zeros(4, dtype=torch.int32) for _ in range(12)]
    for health in healths[:3]:
        layer_fail_stop.watch(SimpleNamespace(health=health), None, 0, 1)
    after_steps(step_watches, 2 * layer_fail_stop.CHECK_EVERY)
    for health in healths[3:]:
        layer_fail_stop.watch(SimpleNamespace(health=health), None, 0, 1)
    after_steps(step_watches, 2 * layer_fail_stop.CHECK_EVERY)
    healths[-1][0] = 1
    with pytest.raises(RuntimeError, match=r"TP ranks \[0\] gave up an in-kernel wait"):
        after_steps(step_watches, 2 * layer_fail_stop.CHECK_EVERY)


# An MLA layer's front in the layer route on kimi_k3_mla_front (models/kimi_k3/mla_front)


def test_the_mla_front_writes_the_stream_and_the_bank_in_place_as_vllms_attention_residual():
    """vLLM's attn_res stores the stream with the delta back and banks it where the layer starts a block: the op
    says so, so that vLLM's ops are its baseline as the layer route calls them."""
    from aklr.plugins.vllm.models.kimi_k3.mla_front.contract import KIMI_K3_MLA_FRONT

    assert KIMI_K3_MLA_FRONT.mutable_inputs == ("prefix", "bank")
    assert KIMI_K3_MLA_FRONT.ranks == "tp_size"


def test_a_layer_without_mla_attention_or_first_reached_inside_a_capture_keeps_vllms_front(monkeypatch):
    """A layer whose attention is not vLLM's MLA wrapper is never the op's; an MLA layer first reached inside a graph
    capture is not set up there (its peer memory and its check are an eager call's), and stays vLLM's."""
    from aklr.plugins.vllm.models.kimi_k3.mla_front.api import front

    kda = SimpleNamespace(self_attn=SimpleNamespace())
    mla = SimpleNamespace(self_attn=SimpleNamespace(mla_attn=object()))
    model = SimpleNamespace(layers=[kda, mla])
    rows = torch.zeros(5, 8)
    assert front(model, 0, None, rows, rows, rows) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert front(model, 1, None, rows, rows, rows) is None


def test_each_kimi_k3_op_waiting_across_ranks_keeps_one_runtime_a_group_and_each_runtime_set_up_is_watched(
    monkeypatch,
):
    """kimi_k3_mla_front's launches wait on the other ranks and keep their runtime (the scratch, the peer buffer, the
    words a failed wait leaves) in their kernel's sources, one a kernel package. The op's committed schemas share one
    kernel (one content hash, which aklr builds once), so a TP group holds one runtime however many of its schemas a
    process loads. A runtime of another package is set up and watched on its own: a wait that gave up in the second
    runtime watched stops the step as one in the first."""
    from aklr.core.contract.registry import ContractRegistry
    from aklr.plugins.vllm.models.kimi_k3.mla_front import failstop
    from aklr.plugins.vllm.models.kimi_k3.mla_front.contract import KIMI_K3_MLA_FRONT

    schemas, errors = ContractRegistry.default().read_schemas(KIMI_K3_MLA_FRONT.op_package)
    assert len(schemas) > 1 and not errors
    assert len({schema.kernel.content_hash for _, schema in schemas}) == 1
    monkeypatch.setattr(plugin, "AFTER_STEP", [])
    # steps outside a graph capture, with no GPU to ask
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # two runtimes' words: the guard's error words and the peers' flags
    words = [[torch.zeros(3, dtype=torch.int32), torch.zeros(8, dtype=torch.int32)] for _ in range(2)]
    try:
        # set up and first run inside inference mode (vLLM's kernel warm-up), then the engine's steps outside it
        with torch.inference_mode():
            for each in words:
                failstop.watch(each)
            failstop.after_step()()
        assert plugin.AFTER_STEP == [failstop.after_step]
        failstop.after_step()()
        words[1][1][5] = 1
        with pytest.raises(RuntimeError, match="gave up an in-kernel wait"):
            failstop.after_step()()
    finally:
        for each in words:
            for word in each:
                word.zero_()


def test_below_8_rows_the_mla_fronts_value_projection_and_gate_are_a_point_of_sglangs_kimi_k3_op():
    """Below 8 rows vLLM 0.34.0 merges every DCP rank's latent of this rank's 12 heads first, then projects them by
    W_UV (its [96, 512, 128] of every rank's heads), then its MLA wrapper gates them. Where the MLA front serves such
    a step (one request's 5 rows) the projection and the gate are kimi_k3_mla_vc_output_gate, SGLang's Kimi-K3 op,
    which AKLR loads in a vLLM process as it is. Its committed schemas run 1, 2, 4, 8, .. rows: the front hands it the
    step's 5 rows in 8 (the latent's and the gate's), and this rank's heads of W_UV dense as the op takes them; the 5
    rows alone, or the heads as a view of vLLM's W_UV, are not a Point of them. 8 rows are a Point both with the
    sigmoid rounded to bf16 and left in float32 (``fp32_sigmoid``, vLLM's gate with its AITER ops)."""
    from aklr.plugins.sglang.models.kimi_k3.contract import KIMI_K3_MLA_VC_OUTPUT_GATE

    op = KeyedOp(KIMI_K3_MLA_VC_OUTPUT_GATE, "kimi_k3_mla_vc_output_gate")
    rank = 3
    heads = torch.randn(96, 512, 128).bfloat16()[rank * 12 : (rank + 1) * 12]

    def call(rows, vc_weight, fp32_sigmoid=False):
        return {
            "latent": torch.empty(rows, 12, 512, dtype=torch.bfloat16),
            "vc_weight": vc_weight,
            "gate": torch.empty(rows, 12 * 128, dtype=torch.bfloat16),
            "output": None,
            "fp32_sigmoid": fp32_sigmoid,
        }

    assert not isinstance(op.serving(**call(8, heads.transpose(1, 2).contiguous())), FallbackReason)
    assert not isinstance(op.serving(**call(8, heads.transpose(1, 2).contiguous(), True)), FallbackReason)
    assert op.serving(**call(5, heads.transpose(1, 2).contiguous())) is FallbackReason.NO_WORKLOAD
    assert op.serving(**call(8, heads.transpose(1, 2))) is FallbackReason.OUT_OF_CONTRACT


# A Kimi-K3.1 DSA layer's front in the layer route on kimi_k3_dsa_front (models/kimi_k3/dsa_front)


def test_the_dsa_front_hands_on_what_vllms_sparse_attention_and_its_indexer_read():
    """vLLM 0.35.0's DSA layer reads its front beside the KV write's rows and the gate as three things: the query of
    every rank's heads in bf16 (ROCM_AITER_MLA_SPARSE's, gathered over the DCP group, which is the TP group), and its
    indexer's two inputs, the normed q latent and the layer's mixed rows. The op writes the stream and the bank in
    place as vLLM's attention residual does, and every rank of the TP group calls it."""
    from aklr.plugins.vllm.models.kimi_k3.dsa_front.contract import KIMI_K3_DSA_FRONT

    assert KIMI_K3_DSA_FRONT.mutable_inputs == ("prefix", "bank")
    assert KIMI_K3_DSA_FRONT.ranks == "tp_size"
    assert set(KIMI_K3_DSA_FRONT.outputs) == {"q", "q_c", "x", "k_nope", "k_pe", "gate"}
    assert KIMI_K3_DSA_FRONT.outputs["q"].shape == ("n_tokens", "group_heads", "packed_dim")
    point = OpCase.of(KIMI_K3_DSA_FRONT.contract_id).point
    assert KIMI_K3_DSA_FRONT.domain.contains(point)
    heads = point.axes["n_heads"] * point.attrs["tp_size"]
    for group_heads in (heads - 1, heads + 1):
        other = point.model_copy(update={"axes": point.axes | {"group_heads": group_heads}})
        assert not KIMI_K3_DSA_FRONT.domain.contains(other)


def test_a_layer_without_dsa_attention_or_first_reached_inside_a_capture_keeps_vllms_dsa_front(monkeypatch):
    """A layer whose attention is not vLLM's DSA attention (its MLA wrapper with an indexer) is never the op's; a DSA
    layer first reached inside a graph capture is not set up there (its peer memory and its check are an eager
    call's), and stays vLLM's."""
    from aklr.plugins.vllm.models.kimi_k3.dsa_front.api import front

    kda = SimpleNamespace(self_attn=SimpleNamespace())
    mla = SimpleNamespace(self_attn=SimpleNamespace(mla_attn=SimpleNamespace(indexer=None)))
    dsa = SimpleNamespace(self_attn=SimpleNamespace(mla_attn=SimpleNamespace(indexer=object())))
    model = SimpleNamespace(layers=[kda, mla, dsa])
    rows = torch.zeros(7, 8)
    assert front(model, 0, None, rows, rows, rows) is None
    assert front(model, 1, None, rows, rows, rows) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert front(model, 2, None, rows, rows, rows) is None


def test_the_dsa_fronts_schemas_serve_kimi_k3_1s_verify_steps_on_one_kernel():
    """Kimi-K3.1's daily recipe verifies 7 tokens a request: the op's committed schemas serve one request's 7 rows
    and two requests' 14, on one kernel (one content hash, one runtime a TP group), with the layer's weights as vLLM
    0.35.0 holds them (fused_qkv_a's query, KV and rope rows, the gate's own projection) and W_UK_T made dense with
    its last two dimensions swapped. Kimi-K3's 5 rows are no Point of them."""
    from aklr.core.contract.registry import ContractRegistry
    from aklr.plugins.vllm.models.kimi_k3.dsa_front.contract import KIMI_K3_DSA_FRONT

    schemas, errors = ContractRegistry.default().read_schemas(KIMI_K3_DSA_FRONT.op_package)
    assert len(schemas) > 1 and not errors
    assert len({schema.kernel.content_hash for _, schema in schemas}) == 1
    op = KeyedOp(KIMI_K3_DSA_FRONT, "kimi_k3_dsa_front")
    bf16 = {"dtype": torch.bfloat16}
    weights = {
        "res_proj_weight": torch.empty(7168, **bf16),
        "res_norm_weight": torch.empty(7168, **bf16),
        "in_norm_weight": torch.empty(7168, **bf16),
        "qkv_a_weight": torch.empty(2112, 7168, **bf16),
        "q_a_norm_weight": torch.empty(1536, **bf16),
        "kv_a_norm_weight": torch.empty(512, **bf16),
        "q_b_weight": torch.empty(2304, 1536, **bf16),
        "kc_weight": torch.empty(12, 128, 512, **bf16).transpose(1, 2).contiguous(),
        "g_weight": torch.empty(1536, 7168, **bf16),
    }

    def call(rows):
        return {
            "prefix": torch.empty(rows, 7168, **bf16),
            "delta": torch.empty(rows, 7168, **bf16),
            "bank": torch.empty(rows, 8, 7168, **bf16),
            **weights,
            "eps": 1e-5,
            "tp_size": 8,
            "n_blocks": 3,
            "write_bank": False,
            "q": torch.empty(rows, 96, 576, **bf16),
            "q_c": torch.empty(rows, 1536, **bf16),
            "x": torch.empty(rows, 7168, **bf16),
            "k_nope": torch.empty(rows, 512, **bf16),
            "k_pe": torch.empty(rows, 64, **bf16),
            "gate": torch.empty(rows, 1536, **bf16),
        }

    for rows in (7, 14):
        assert not isinstance(op.serving(**call(rows)), FallbackReason)
    assert op.serving(**call(5)) is FallbackReason.NO_WORKLOAD


def test_a_failed_wait_of_the_dsa_fronts_runtime_stops_the_step_naming_its_op(monkeypatch):
    """The DSA front's runtime is watched as the MLA front's: a wait that gave up stops the step, and the stop says
    which op's switch hands the layers back to vLLM."""
    from aklr.plugins.vllm.models.kimi_k3.mla_front import failstop

    monkeypatch.setattr(plugin, "AFTER_STEP", [])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    words = [torch.zeros(3, dtype=torch.int32), torch.zeros(8, dtype=torch.int32)]
    try:
        failstop.watch(words, "kimi_k3_dsa_front@1.0")
        failstop.after_step()()
        words[1][2] = 1
        with pytest.raises(
            RuntimeError, match=r"gave up an in-kernel wait.*AKLR_DISABLE=kimi_k3_dsa_front@1\.0"
        ):
            failstop.after_step()()
    finally:
        for word in words:
            word.zero_()


# Kimi-K3's prefill all-reduces through one codec entry (models/kimi_k3/prefill_ar): o_proj's here, the latent-MoE
# tail's two in test_latent_moe_tail.py

RUN_SELF_ATTN = "vllm.models.kimi_k3.amd.linear.KimiDecoderLayer._run_self_attn"


def o_proj_layer(**o_proj_changes):
    """A decoder layer as the o_proj route reads it: its attention's o_proj, RowParallelLinear's switches of a TP 8
    o_proj of 64 bf16 columns without a bias."""
    o_proj = SimpleNamespace(
        reduce_results=True,
        tp_size=8,
        skip_bias_add=False,
        bias=None,
        output_size=64,
        params_dtype=torch.bfloat16,
    )
    vars(o_proj).update(o_proj_changes)
    return SimpleNamespace(self_attn=SimpleNamespace(o_proj=o_proj))


@pytest.fixture
def o_proj_route(monkeypatch):
    """The route of a decoder layer's attention, its all-reduces from 4 rows of 64 bf16 columns (512 bytes), no graph
    being captured; vLLM's attention (``seen``: o_proj's reduce switch at each call) hands back its input plus one,
    or raises on rows that are no tensor, and the entry's all-reduce hands back (its site, the partial sum)."""
    (route,) = (declared.route for declared in hook.routes() if declared.callee == RUN_SELF_ATTN)
    seen = []

    def attention(self, positions, hidden_states):
        seen.append(self.self_attn.o_proj.reduce_results)
        if not isinstance(hidden_states, torch.Tensor):
            raise RuntimeError("vLLM's attention failed")
        return hidden_states + 1

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(prefill_ar, "CODEC", "int4")
    monkeypatch.setattr(prefill_ar, "MIN_BYTES", 4 * 64 * 2)
    monkeypatch.setattr(prefill_ar, "original", lambda declared: attention)
    monkeypatch.setattr(prefill_ar, "all_reduce", lambda partial, site: (site, partial))
    return route, seen


def test_the_o_proj_route_is_on_vllm_0_34_0_to_0_36_0_where_the_decoder_layer_calls_its_attention():
    declared = [d for d in hook.routes() if d.callee == RUN_SELF_ATTN]
    assert [(d.caller.rsplit(".", 1)[-1], d.versions) for d in declared] == [
        ("forward_attn_residual", ("0.34.0", "0.35.0", "0.36.0"))
    ]


def test_a_prefill_o_proj_all_reduce_goes_through_the_codec_entry(o_proj_route):
    """From MIN_BYTES of o_proj's output: vLLM's attention runs as it is with its o_proj unreduced for the length of
    the call, then the partial sum goes through the entry; the switch is back on after."""
    route, seen = o_proj_route
    layer, rows = o_proj_layer(), torch.zeros(4, 64, dtype=torch.bfloat16)
    site, partial = route(layer, None, rows)
    assert site == "o_proj" and torch.equal(partial, rows + 1)
    assert seen == [False] and layer.self_attn.o_proj.reduce_results is True


def test_o_proj_reduces_again_after_an_attention_that_failed(o_proj_route):
    route, seen = o_proj_route
    layer = o_proj_layer()
    with pytest.raises(RuntimeError, match="vLLM's attention failed"):
        route(layer, None, SimpleNamespace(orig_shape=(4, 64)))  # an fp8 QuantizedActivation's rows
    assert seen == [False] and layer.self_attn.o_proj.reduce_results is True


@pytest.mark.parametrize(
    ("rows", "changes", "capturing", "reason"),
    [
        (3, {}, False, FallbackReason.NO_WORKLOAD),
        (4, {}, True, FallbackReason.NO_WORKLOAD),
        (4, {"params_dtype": torch.float16}, False, FallbackReason.NO_WORKLOAD),
        (4, {"reduce_results": False}, False, FallbackReason.OUT_OF_CONTRACT),
        (4, {"tp_size": 1}, False, FallbackReason.OUT_OF_CONTRACT),
        (4, {"bias": torch.zeros(64)}, False, FallbackReason.OUT_OF_CONTRACT),
    ],
    ids=["under_min_bytes", "inside_a_capture", "fp16", "o_proj_not_reduced", "one_rank", "a_bias"],
)
def test_an_attention_whose_o_proj_all_reduce_is_not_the_entrys_is_vllms(
    o_proj_route, monkeypatch, rows, changes, capturing, reason
):
    """Under MIN_BYTES, inside a graph capture, of another dtype, or an o_proj vLLM does not reduce (or with a bias
    rank 0 alone adds): back to vLLM before its attention runs."""
    route, seen = o_proj_route
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    layer = o_proj_layer(**changes)
    assert route(layer, None, torch.zeros(rows, 64, dtype=torch.bfloat16)) is reason
    assert seen == []


@pytest.fixture
def tp_all_reduce(monkeypatch):
    """vLLM's TP group of 8 ranks as the entry reads it (no CPU group: ``agreed`` is what every rank's setup said)
    and its own all-reduce (``own``: the sums it made, of each input times 8)."""
    tp = SimpleNamespace(rank_in_group=0, world_size=8, cpu_group=None, agreed=True, own=[])
    distributed = ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp
    distributed.tensor_model_parallel_all_reduce = lambda x: tp.own.append(x) or x * 8
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)

    def agree(flags, flag, group):
        flags[:] = [flag and tp.agreed] * len(flags)

    monkeypatch.setattr(prefill_ar.dist, "all_gather_object", agree)
    return tp


def test_the_bf16_codec_is_the_tp_groups_own_all_reduce(tp_all_reduce, monkeypatch):
    monkeypatch.setattr(prefill_ar, "CODEC", "bf16")
    x = torch.ones(4, 64, dtype=torch.bfloat16)
    assert torch.equal(prefill_ar.all_reduce(x, "latent"), x * 8) and tp_all_reduce.own == [x]


@pytest.fixture
def int8_op(tp_all_reduce, monkeypatch, request):
    """AKLR's kimi_k3_all_reduce as the entry calls it, its kernel in a package of this test's own: ``serving``
    answers ``verdict`` on this rank (the other ranks' answers are ``others``) and keeps the rows it was asked about
    (``asked``), each call (``calls``) writes 8 times its input, or answers ``late`` once the verdict is agreed; the
    kernel's runtime sets its group up (``setups``) or not (``group`` None), its fail-stop watch (``watched``) by
    contract id. vLLM's step timeout is 600 s, one pipeline stage."""
    package = f"tests_int8_kernel_{request.node.name}"
    state = SimpleNamespace(
        verdict=None, others=None, late=None, calls=[], asked=[], setups=[], watched=[],
        group=SimpleNamespace(wait_seconds=10.0),
    )  # fmt: skip

    def op(inp, tp_size=8, codec="bf16", out=None):
        state.calls.append((inp, tp_size, codec))
        return state.late if state.late is not None else inp * 8

    def serving(inp, tp_size=8, codec="bf16", out=None):
        state.asked.append(inp.shape[0])
        if state.verdict is not None:
            return state.verdict
        return SimpleNamespace(misc={"module_name": f"{package}.kernel"})

    op.serving = serving
    all_reduce = ModuleType("aklr.plugins.vllm.models.kimi_k3.all_reduce")
    all_reduce.kimi_k3_all_reduce = op
    runtime = ModuleType(f"{package}.runtime")
    runtime.setup = lambda cpu_group, rank, world, device: (
        state.setups.append((rank, world, device)) or state.group
    )
    envs = ModuleType("vllm.envs")
    envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS = 600
    sys.modules["vllm.distributed"].get_pp_group = lambda: SimpleNamespace(world_size=1)
    for name, module in ((all_reduce.__name__, all_reduce), (runtime.__name__, runtime), ("vllm.envs", envs)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys.modules["vllm"], "envs", envs, raising=False)
    monkeypatch.setattr(
        prefill_ar.ranks, "watch", lambda group, what, contract_id: state.watched.append(contract_id)
    )
    tp_all_reduce.cpu_group = object()

    def gather(reasons, reason, group):
        reasons[:] = [reason] + [state.others] * (len(reasons) - 1)

    monkeypatch.setattr(prefill_ar.dist, "all_gather_object", gather)
    monkeypatch.setattr(prefill_ar, "CODEC", "int8")
    prefill_ar.kernel_group.cache_clear()
    yield state
    prefill_ar.kernel_group.cache_clear()


def test_the_int8_codec_runs_kimi_k3_all_reduce_on_a_group_set_up_once(tp_all_reduce, int8_op):
    """Every rank's dispatcher serves both widths: the kernel's group is set up once over the TP group, its waits as
    long as vLLM's step, its FAILED word watched; each call is the op's, at the int8 codec."""
    latent, moe_out = torch.ones(4, 64, dtype=torch.bfloat16), torch.ones(4, 128, dtype=torch.bfloat16)
    for x, site in ((latent, "latent"), (moe_out, "moe out"), (latent, "latent")):
        assert torch.equal(prefill_ar.all_reduce(x, site), x * 8)
    assert [(tp_size, codec) for _, tp_size, codec in int8_op.calls] == [(8, "int8")] * 3
    assert int8_op.setups == [(0, 8, latent.device)] and int8_op.watched == ["kimi_k3_all_reduce@1.0"]
    assert int8_op.group.wait_seconds == 600 and tp_all_reduce.own == []


def test_the_int4_codec_runs_kimi_k3_all_reduce_at_int4(tp_all_reduce, int8_op, monkeypatch):
    monkeypatch.setattr(prefill_ar, "CODEC", "int4")
    x = torch.ones(4, 64, dtype=torch.bfloat16)
    assert torch.equal(prefill_ar.all_reduce(x, "o_proj"), x * 8)
    assert [(tp_size, codec) for _, tp_size, codec in int8_op.calls] == [(8, "int4")]
    assert int8_op.setups == [(0, 8, x.device)] and tp_all_reduce.own == []


def test_the_int8_codec_takes_an_unaligned_input_as_an_aligned_copy(tp_all_reduce, int8_op):
    storage = torch.ones(4 * 64 + 1, dtype=torch.bfloat16)
    x = storage[1:].view(4, 64)
    assert x.data_ptr() % 16
    assert torch.equal(prefill_ar.all_reduce(x, "o_proj"), x * 8)
    ((given, _, _),) = int8_op.calls
    assert given.data_ptr() % 16 == 0 and torch.equal(given, x)


@pytest.mark.parametrize(
    ("verdict", "others", "group"),
    [
        (FallbackReason.NO_WORKLOAD, None, True),
        (None, "not_qualified", True),
        (None, None, False),
    ],
    ids=["declined_here", "declined_on_another_rank", "group_not_set_up"],
)
def test_the_int8_codec_leaves_a_width_any_rank_cannot_run_to_the_tp_groups_own(
    tp_all_reduce, int8_op, verdict, others, group
):
    int8_op.verdict, int8_op.others = verdict, others
    if not group:
        int8_op.group = None
    x = torch.ones(4, 64, dtype=torch.bfloat16)
    for _ in range(2):
        assert torch.equal(prefill_ar.all_reduce(x, "latent"), x * 8)
    assert int8_op.calls == [] and len(tp_all_reduce.own) == 2
    assert int8_op.setups == ([] if verdict or others else [(0, 8, x.device)]) and int8_op.watched == []


def test_the_int8_codec_leaves_a_pipeline_parallel_model_to_the_tp_groups_own(
    tp_all_reduce, int8_op, monkeypatch
):
    """Only the last pipeline stage's output passes the fail-stop check: with two stages no kernel is set up."""
    monkeypatch.setattr(
        sys.modules["vllm.distributed"], "get_pp_group", lambda: SimpleNamespace(world_size=2)
    )
    x = torch.ones(4, 64, dtype=torch.bfloat16)
    assert torch.equal(prefill_ar.all_reduce(x, "latent"), x * 8)
    assert int8_op.calls == [] and tp_all_reduce.own == [x]
    assert int8_op.setups == [] and int8_op.watched == []


def test_while_exporting_the_dispatcher_sees_every_call_of_a_declined_width_as_it_is(
    tp_all_reduce, int8_op, monkeypatch
):
    """The export counts the model's all-reduces: the width's probe is its first call's rows, each later call is
    asked too."""
    monkeypatch.setenv("AKLR_EXPORT", "1")
    env.reset_cache("AKLR_EXPORT")
    int8_op.verdict = FallbackReason.NO_SCHEMA
    for rows in (4, 4, 6):
        x = torch.ones(rows, 64, dtype=torch.bfloat16)
        assert torch.equal(prefill_ar.all_reduce(x, "latent"), x * 8)
    assert int8_op.asked == [4, 4, 6] and int8_op.calls == []


def test_a_declined_width_is_asked_once_when_not_exporting(tp_all_reduce, int8_op):
    int8_op.verdict = FallbackReason.NO_SCHEMA
    for _ in range(3):
        prefill_ar.all_reduce(torch.ones(4, 64, dtype=torch.bfloat16), "latent")
    assert int8_op.asked == [1]


@pytest.mark.parametrize(("rows", "taken"), [(65536, True), (65537, False)])
def test_the_entry_takes_no_more_rows_than_kimi_k3_all_reduce(monkeypatch, rows, taken):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(prefill_ar, "CODEC", "int4")
    assert prefill_ar.takes(rows, 7168, torch.bfloat16) is taken


def test_disabling_kimi_k3_all_reduce_leaves_every_prefill_all_reduce_to_vllm(monkeypatch):
    monkeypatch.setattr(prefill_ar, "CODEC", "int4")
    monkeypatch.setenv("AKLR_DISABLE", "kimi_k3_all_reduce@1.0")
    env.reset_cache("AKLR_DISABLE")
    assert not prefill_ar.takes(8192, 7168, torch.bfloat16)


def test_the_int8_codec_raises_where_this_rank_declines_a_call_every_rank_agreed_to_serve(
    tp_all_reduce, int8_op
):
    """The other ranks have launched the kernel and wait in it: falling back here would leave them waiting."""
    int8_op.late = FallbackReason.NOT_WARMED
    with pytest.raises(RuntimeError, match="declines"):
        prefill_ar.all_reduce(torch.ones(4, 64, dtype=torch.bfloat16), "latent")
