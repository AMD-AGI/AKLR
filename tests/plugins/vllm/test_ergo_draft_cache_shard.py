# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's FP32 draft-logits cache left as each rank's shard (CPU): where vLLM's binding bound the FP32 Markov chain,
the cache becomes the shard and the chain gathers nothing; turned off, or with no chain bound, both are vLLM's."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import draft_cache_shard

_ROUTES = {declared.callee.rsplit(".", 1)[-1]: declared.route for declared in hook.routes()}
BIND = _ROUTES["_bind_fp32_markov"]
GATHER = _ROUTES["tensor_model_parallel_all_gather"]

V, VS = 64, 8


@pytest.fixture
def spec(monkeypatch):
    """A speculator with a replicated cache; vLLM's binding binds a chain (``bind``) and its ``draft_cache_sharded``
    narrows the cache to a shard, as the image's do."""
    spec = SimpleNamespace(draft_logits=SimpleNamespace(values=torch.zeros(4, 6, V)), akr_sharded_markov=None)
    chain = SimpleNamespace(vocab=V, vocab_local=VS)
    akr_spec = ModuleType("vllm.models.ergo.amd.akr_spec")
    akr_spec._SPECULATOR = spec
    akr_spec.draft_cache_sharded = lambda s: setattr(
        s, "draft_logits", SimpleNamespace(values=torch.zeros(4, 6, VS))
    )
    for name in ("vllm", "vllm.models", "vllm.models.ergo"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    amd = ModuleType("vllm.models.ergo.amd")
    amd.akr_spec = akr_spec
    monkeypatch.setitem(sys.modules, "vllm.models.ergo.amd", amd)
    monkeypatch.setitem(sys.modules, "vllm.models.ergo.amd.akr_spec", akr_spec)
    spec.bind = True

    def bind(s, model, sharded):
        s.akr_sharded_markov = chain if s.bind else None

    monkeypatch.setattr(draft_cache_shard, "original", lambda route: bind)
    yield spec
    env.reset_cache("AKLR_DISABLE")


def test_a_bound_chain_keeps_the_cache_a_shard_and_gathers_nothing(spec):
    assert BIND(spec, None, True) is None
    assert spec.draft_logits.values.shape[-1] == VS and spec.akr_sharded_markov.vocab == VS
    local = torch.randn(12, VS)
    assert GATHER(local, -1) is local


@pytest.mark.parametrize("case", ["turned off", "no chain bound"])
def test_otherwise_the_cache_stays_replicated_and_the_chain_gathers(spec, monkeypatch, case):
    if case == "turned off":
        monkeypatch.setenv("AKLR_DISABLE", draft_cache_shard.ROUTE_ID)
        env.reset_cache("AKLR_DISABLE")
        assert BIND(spec, None, True) is FallbackReason.DISABLED
    else:
        spec.bind = False
        assert BIND(spec, None, True) is None
    assert spec.draft_logits.values.shape[-1] == V
    assert GATHER(torch.randn(12, VS), -1) is FallbackReason.OUT_OF_CONTRACT
