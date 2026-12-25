# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's SGLang monokernel build readies every launch on every rank before any of them runs: ``prepare`` on each
rank, then ``connect`` across them, and an op some rank cannot ready is left to SGLang by all of them."""

import ast
import importlib
import importlib.util
import json
import pathlib
import sys
from types import ModuleType, SimpleNamespace

import pytest

_SPEC_MODULE = "sglang.kernels.plugin_kernels.amd.spec"
TP = 8


@pytest.fixture
def spec(monkeypatch):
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


def op(monkeypatch, name, log, *, prepare_raises=None, connect_raises=None):
    """A served op whose kernel module records what ``prepare`` and ``connect`` were asked for."""
    module = ModuleType(f"kernel_{name}")

    def prepare(**call):
        log.append(("prepare", name, call["rows"]))
        if prepare_raises:
            raise prepare_raises
        return f"offer of {name}"

    def connect(device, tp_size, offers):
        log.append(("connect", name, tp_size, list(offers)))
        if connect_raises:
            raise connect_raises

    module.prepare, module.connect = prepare, connect
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return SimpleNamespace(serving=lambda **call: SimpleNamespace(misc={"module_name": module.__name__}))


def calls(rows):
    return lambda: ({"rows": n} for n in rows)


def all_ranks_alike(state):
    return [state] * TP


def test_every_launch_is_prepared_before_any_rank_connects(spec, monkeypatch):
    log, gathered = [], []

    def gather(state):
        gathered.append(len(log))
        return [state] * TP

    launches = {n: (op(monkeypatch, n, log), calls((8, 16))) for n in ("post", "front")}

    assert spec.prepare_everywhere(launches, "device", TP, gather) == {}
    assert [entry[0] for entry in log] == ["prepare"] * 4 + ["connect"] * 2
    assert log[4] == ("connect", "post", TP, ["offer of post"] * TP)
    assert gathered == [4, 6], "one gather after every prepare, one after every connect"


@pytest.mark.parametrize("stage", ["prepare", "connect"])
@pytest.mark.parametrize("failing_rank", [0, 5])
def test_an_op_one_rank_cannot_ready_is_left_to_sglang_by_every_rank(spec, monkeypatch, stage, failing_rank):
    """This rank is fine; what another rank reports makes it decline the op too, and only that op."""
    log = []
    launches = {n: (op(monkeypatch, n, log), calls((8,))) for n in ("post", "front", "mla")}
    rounds = []

    def gather(state):
        rounds.append(state)
        states = [state] * TP
        if len(rounds) == (1 if stage == "prepare" else 2):
            if stage == "prepare":
                failed, offers = state
                states[failing_rank] = ({**failed, "front": "RuntimeError('out of memory')"}, offers)
            else:
                states[failing_rank] = {**state, "front": "RuntimeError('no handle')"}
        return states

    declined = spec.prepare_everywhere(launches, "device", TP, gather)

    assert list(declined) == ["front"] and f"rank {failing_rank}" in declined["front"]
    connected = [entry[1] for entry in log if entry[0] == "connect"]
    assert connected == (["post", "mla"] if stage == "prepare" else ["post", "front", "mla"])
    assert len(rounds) == 2, "every rank reaches both gathers"


@pytest.mark.parametrize("where", ["prepare_raises", "connect_raises"])
def test_a_rank_that_raises_still_reaches_the_gathers_and_says_why(spec, monkeypatch, where):
    log = []
    launches = {
        "post": (op(monkeypatch, "post", log), calls((8,))),
        "mla": (op(monkeypatch, "mla", log, **{where: RuntimeError("this rank's own")}), calls((8, 16))),
    }

    declined = spec.prepare_everywhere(launches, "device", TP, all_ranks_alike)

    assert list(declined) == ["mla"] and "this rank's own" in declined["mla"]
    assert ("connect", "post", TP, ["offer of post"] * TP) in log


def test_a_kernel_without_prepare_is_left_to_its_first_launch_and_not_declined(spec, monkeypatch):
    """A kernel module without ``prepare`` builds as it is first launched."""
    log = []
    module = ModuleType("kernel_without_prepare")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    old = SimpleNamespace(serving=lambda **call: SimpleNamespace(misc={"module_name": module.__name__}))
    launches = {"post": (old, calls((5, 10))), "front": (op(monkeypatch, "front", log), calls((8,)))}

    assert spec.prepare_everywhere(launches, "device", TP, all_ranks_alike) == {}
    assert [entry[:2] for entry in log] == [("prepare", "front"), ("connect", "front")]


def test_every_post_attn_launcher_of_the_monokernel_has_prepare_and_connect():
    """Kimi-K3.1's 5 and 10 row launches are readied on every rank before any runs, as Kimi-K3's 8 and 16 row ones
    are: each schema carries a launcher with ``prepare`` and ``connect``."""
    spec_dir = pathlib.Path(importlib.util.find_spec("aklr.plugins.sglang.monokernels.kimik3").origin).parent
    rows = set()
    for path in (spec_dir / "impls" / "flydsl").glob("kimik3_post_attn_*/*.json"):
        schema = json.loads(path.read_text())
        entry = schema["kernel"]["entry_point"].split("::")[0]
        launcher = next(s["content"] for s in schema["kernel"]["sources"] if s["path"] == entry)
        defined = {node.name for node in ast.parse(launcher).body if isinstance(node, ast.FunctionDef)}
        assert {"prepare", "connect"} <= defined, path
        rows |= {workload["axes"]["n_tokens"] for workload in schema["workloads"]}
    assert rows == {5, 8, 10, 16}
