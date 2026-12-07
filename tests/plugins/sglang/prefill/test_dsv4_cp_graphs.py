# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's interleave prefill CP on breakable CUDA graphs (dsv4_cp_graphs, sglang 0.5.23, sglang#43819): the
support only where a recipe asks for it, the prefill metadata of a CP graph, and the WAR barrier after extends."""

import importlib.util
import pathlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.plugins.sglang.prefill import dsv4_cp_graphs as cp_graphs


@pytest.fixture(autouse=True)
def off(monkeypatch):
    monkeypatch.setattr(cp_graphs, "on", False)


SUPPORTED = dict(
    cuda_graph_backend_prefill="breakable",
    hip=True,
    enable_prefill_cp=True,
    cp_strategy="interleave",
    pp_size=1,
    dp_size=1,
    ep_size=1,
    tp_size=8,
    attn_cp_size=8,
    prefill_backend="dsv4",
    architectures=["DeepseekV4ForCausalLM"],
)
CFG = (
    "cuda_graph_backend_prefill",
    "enable_prefill_cp",
    "cp_strategy",
    "pp_size",
    "dp_size",
    "ep_size",
    "tp_size",
)


@pytest.fixture
def server(monkeypatch):
    """SGLang's config views as ``requested`` reads them, for a server built from a case."""

    def build(**case):
        case = {**SUPPORTED, **case}
        cfg = SimpleNamespace(**{k: case[k] for k in CFG})
        view = SimpleNamespace(attn_cp_size=case["attn_cp_size"])
        overrides = ModuleType("sglang.srt.arg_groups.overrides")
        overrides.resolving_view = lambda server_args: cfg
        overrides.resolved_view = lambda server_args: view
        overrides.attention_backends_of = lambda v: (case["prefill_backend"], "dsv4")
        overrides.model_config_of = lambda server_args: SimpleNamespace(
            hf_config=SimpleNamespace(architectures=case["architectures"])
        )
        graphs = ModuleType("sglang.srt.model_executor.cuda_graph_config")
        graphs.Backend = SimpleNamespace(BREAKABLE="breakable")
        utils = ModuleType("sglang.srt.utils")
        utils.is_hip = lambda: case["hip"]
        for module in (overrides, graphs, utils):
            monkeypatch.setitem(sys.modules, module.__name__, module)
        return SimpleNamespace()

    return build


def test_a_recipe_asks_for_deepseek_v4s_cp_prefill_graphs(server):
    assert cp_graphs.requested(server())


@pytest.mark.parametrize(
    "case",
    [
        # no backend given: SGLang would turn CP prefill graphs on by default wherever it supports them
        dict(cuda_graph_backend_prefill=None),
        dict(cuda_graph_backend_prefill="full"),
        dict(hip=False),
        dict(enable_prefill_cp=False),
        dict(cp_strategy="zigzag"),
        dict(pp_size=2),
        dict(dp_size=2),
        dict(ep_size=8),
        dict(attn_cp_size=4),
        dict(attn_cp_size=1, tp_size=1),
        dict(prefill_backend="dsa"),
        dict(architectures=["Glm5NextForConditionalGeneration"]),
    ],
    ids=lambda case: ",".join(f"{k}={v}" for k, v in case.items()),
)
def test_any_other_server_is_sglangs(server, case):
    assert not cp_graphs.requested(server(**case))


@pytest.mark.parametrize(("sglangs", "asked"), [(True, False), (False, True), (False, False)])
def test_support_adds_deepseek_v4_where_asked(monkeypatch, sglangs, asked):
    monkeypatch.setattr(cp_graphs, "requested", lambda server_args: asked)
    assert cp_graphs.supports_prefill_cp_bcg(lambda server_args: sglangs, None) is (sglangs or asked)
    assert cp_graphs.on is asked


@pytest.fixture
def cp(monkeypatch):
    """SGLang's ``is_cp_active``, answering ``cp.active``."""
    utils = ModuleType("sglang.srt.layers.cp.utils")
    utils.active = True
    utils.is_cp_active = lambda forward_batch: utils.active
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    return utils


class RocmBackend:
    """SGLang's ROCm backend as the steps see it: the prefill metadata build calls ``make_core_attn_metadata``, then
    the CP reindex on the metadata it made."""

    def __init__(self):
        self.core, self.reindex = [], []

    def make_core(self, kwargs):
        self.core.append(kwargs)
        return SimpleNamespace(apply_cp_reindex=lambda **kwargs: self.reindex.append(kwargs))

    def make_core_attn_metadata(self, out_loc, *, num_tokens, swa_replay_start):
        return cp_graphs.make_core_attn_metadata(
            lambda **kwargs: self.make_core(kwargs),
            self,
            None,
            None,
            None,
            0,
            out_loc,
            is_prefill=True,
            num_tokens=num_tokens,
            swa_replay_start=swa_replay_start,
        )

    def build(self, *, out_cache_loc, num_tokens, swa_replay_start, **_):
        core = self.make_core_attn_metadata(
            out_cache_loc, num_tokens=num_tokens, swa_replay_start=swa_replay_start
        )
        cp_graphs.apply_cp_reindex(
            lambda meta, **kwargs: meta.apply_cp_reindex(**kwargs), core, num_tokens=num_tokens
        )
        return "metadata"

    def prefill(self, *, graph, live=3, bucket=4, local_index=None):
        batch = SimpleNamespace(
            attn_cp_metadata=SimpleNamespace(per_rank_actual_token=[2, 2, 2, 2], local_index=local_index)
        )
        return cp_graphs.init_forward_metadata_prefill(
            lambda self, **kwargs: self.build(**kwargs),
            self,
            0,
            None,
            None,
            None,
            torch.zeros(bucket, dtype=torch.int64),
            live,
            None,
            None,
            use_prefill_cuda_graph=graph,
            swa_replay_start=torch.ones(live, dtype=torch.int32),
            forward_batch=batch,
        )


def test_a_cp_graph_writes_the_buckets_tokens_in_cps_rows(monkeypatch, cp):
    monkeypatch.setattr(cp_graphs, "on", True)
    backend, local_index = RocmBackend(), torch.tensor([1, 3])
    assert backend.prefill(graph=True, local_index=local_index) == "metadata"
    (core,) = backend.core
    assert core["num_tokens"] == 4
    assert core["swa_replay_start"].tolist() == [1, 1, 1, 0, 0, 0, 0, 0]
    (reindex,) = backend.reindex
    assert reindex["num_tokens"] == 4 and reindex["local_index"] is local_index
    # past the graph's metadata build, SGLang's calls are its own
    backend.make_core_attn_metadata(torch.zeros(4), num_tokens=3, swa_replay_start=None)
    assert backend.core[-1]["num_tokens"] == 3


@pytest.mark.parametrize(
    ("on", "graph", "active"),
    [(False, True, True), (True, False, True), (True, True, False)],
    ids=["not_asked", "eager", "no_cp"],
)
def test_any_other_prefill_is_sglangs(monkeypatch, cp, on, graph, active):
    monkeypatch.setattr(cp_graphs, "on", on)
    cp.active = active
    backend = RocmBackend()
    backend.prefill(graph=graph, local_index=torch.tensor([1, 3]))
    (core,) = backend.core
    assert core["num_tokens"] == 3 and core["swa_replay_start"].tolist() == [1, 1, 1]
    assert backend.reindex == [{"num_tokens": 3, "local_index": None}]


class Stream:
    def __init__(self):
        self.waited = []

    def wait_event(self, event):
        self.waited.append(("event", event))

    def wait_stream(self, stream):
        self.waited.append(("stream", stream))


def scheduler(event=None):
    return SimpleNamespace(
        model_worker=SimpleNamespace(last_shared_read_runner=SimpleNamespace(shared_read_done_event=event)),
        schedule_stream=Stream(),
        forward_stream="forward",
    )


def step(s, *, extend):
    """A step of SGLang's overlap loop: the batch, then the WAR barrier; returns the schedulers SGLang's own
    barrier saw."""
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: extend))
    assert cp_graphs.run_batch(lambda self, batch, pp_proxy_tensors=None: "result", s, batch) == "result"
    sglangs = []
    cp_graphs.apply_war_barrier(sglangs.append, s)
    return sglangs


@pytest.fixture
def envs(monkeypatch):
    environ = ModuleType("sglang.srt.environ")
    environ.envs = SimpleNamespace(SGLANG_FORCE_COARSE_WAR_BARRIER=SimpleNamespace(get=lambda: False))
    monkeypatch.setitem(sys.modules, environ.__name__, environ)


@pytest.mark.parametrize(
    ("event", "waited"),
    [(None, ("stream", "forward")), ("reads done", ("event", "reads done"))],
    ids=["coarse", "event"],
)
def test_the_barrier_follows_an_extend(monkeypatch, envs, event, waited):
    monkeypatch.setattr(cp_graphs, "on", True)
    s = scheduler(event)
    assert step(s, extend=True) == []
    assert s.schedule_stream.waited == [waited]
    assert s.model_worker.last_shared_read_runner.shared_read_done_event is None


@pytest.mark.parametrize(("on", "extend"), [(True, False), (False, True)], ids=["decode", "not_asked"])
def test_any_other_barrier_is_sglangs(monkeypatch, envs, on, extend):
    monkeypatch.setattr(cp_graphs, "on", on)
    s = scheduler()
    assert step(s, extend=extend) == [s]
    assert s.schedule_stream.waited == []


def test_the_installed_sglang_has_what_the_steps_read():
    spec = importlib.util.find_spec("sglang")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("sglang is not installed")
    root = pathlib.Path(next(iter(spec.submodule_search_locations)))
    missing = [
        f"{file}: {name}"
        for file, names in cp_graphs.SGLANG_READS.items()
        for name in names
        if name not in (root / file).read_text()
    ]
    assert missing == []
