# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""ergo_expert_relabel@1.0: Ergo's experts renumbered as vLLM loads them."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import expert_relabel, expert_relabel_table, expert_relabel_table_blend075

E, H, TOPK, RANKS = 256, 16, 8, 8


def test_the_route_is_declared_on_the_ergo_nightly():
    (route,) = [r for r in hook.routes() if r.route.__module__ == expert_relabel.__name__]
    assert route.callee == "vllm.models.ergo.amd.moe.ErgoMoE.load_weights"
    assert route.caller == "vllm.model_executor.models.utils.AutoWeightsLoader._load_module"
    assert route.versions == ("0.35.0rc1.dev928",)


@pytest.mark.parametrize("placement", [expert_relabel_table, expert_relabel_table_blend075])
def test_the_table_is_whole(placement):
    layers = placement.NEW_OF_OLD
    assert sorted(layers) == list(range(1, 64))
    canon = json.dumps({str(k): list(layers[k]) for k in sorted(layers)}, separators=(",", ":")).encode()
    assert hashlib.md5(canon).hexdigest() == placement.LAYERS_MD5
    orders = expert_relabel.whole(placement)
    for layer, new_of_old in layers.items():
        assert sorted(new_of_old) == list(range(E))
        assert [new_of_old[e] for e in orders[layer].tolist()] == list(range(E))


def test_the_served_table_evens_prefill_and_decode():
    assert expert_relabel.table is expert_relabel_table_blend075
    assert expert_relabel_table_blend075.SOURCE_MD5 == "06b9d99c93c43324a659bc795a124906"
    assert expert_relabel_table.SOURCE_MD5 == "4fce33407b14fa0a387532c85d0ab855"
    assert (
        expert_relabel.old_of_new(5).tolist()
        == expert_relabel.whole(expert_relabel_table_blend075)[5].tolist()
    )


class _Experts:
    """vLLM's routed experts as far as loading goes: a rank keeps its 32 rows of a stacked tensor (all 256 without
    EP: no expert map)."""

    def __init__(self, rank, ep=True):
        self.rank, self.held = rank, {}
        expert_map = torch.full((E,), -1, dtype=torch.int32)
        expert_map[32 * rank : 32 * rank + 32] = torch.arange(32, dtype=torch.int32)
        self.routed_experts = SimpleNamespace(_expert_map=expert_map if ep else None)

    def load_weights(self, weights):
        for name, weight in weights:
            rows = (
                slice(32 * self.rank, 32 * self.rank + 32)
                if self.routed_experts._expert_map is not None
                else slice(None)
            )
            self.held[name] = weight[rows].clone()
            yield name


class _Moe:
    """vLLM's ErgoMoE.load_weights (0.35.0rc1.dev928) on stand-in modules."""

    def __init__(self, layer, rank=0, redundant=0, ep=True):
        self.gate = SimpleNamespace(prefix=f"model.layers.{layer}.feed_forward.gate")
        self.n_redundant_experts, self.n_physical_experts = redundant, E + redundant
        self.experts, self.params = _Experts(rank, ep), {}

    def load_weights(self, weights):
        loaded = set()
        for name, weight in weights:
            if name.startswith(("up_proj", "down_proj")):
                loaded.update(f"experts.{n}" for n in self.experts.load_weights([(name, weight)]))
                continue
            self.params[name] = weight.clone()
            loaded.add(name)
        return loaded


@pytest.fixture(autouse=True)
def _vllms_own(monkeypatch):
    monkeypatch.setattr(expert_relabel, "original", lambda route: _Moe.load_weights)


def _checkpoint():
    """A layer's tensors as ErgoMoE.load_weights is handed them, every per-expert row holding its expert's number."""
    marked = lambda *shape: (
        torch.arange(E, dtype=torch.float32).reshape(E, *[1] * len(shape)).expand(E, *shape)
    )  # noqa: E731
    return [
        ("gate.weight", marked(H).to(torch.bfloat16)),
        ("router_bias", torch.arange(E, dtype=torch.float32)),
        ("up_proj", marked(4, 2).to(torch.uint8)),
        ("up_proj_scale", marked(4, 1).to(torch.uint8)),
        ("down_proj", marked(2, 2).to(torch.uint8)),
        ("down_proj_scale", marked(2, 1).to(torch.uint8)),
        ("experts.routed_experts.expert_output_norm_scale", marked(H)),
        ("shared_up_proj.weight", torch.full((H, H), 7.0)),
    ]


@pytest.mark.parametrize("layer", [1, 31, 63])
@pytest.mark.parametrize("rank", [0, 5])
def test_every_per_expert_tensor_is_renumbered_alike(layer, rank):
    moe = _Moe(layer, rank)
    loaded = expert_relabel._load_weights(moe, iter(_checkpoint()))
    assert loaded == _Moe(layer, rank).load_weights(iter(_checkpoint()))
    new_of_old = expert_relabel.table.NEW_OF_OLD[layer]
    order = torch.tensor([e for _, e in sorted((n, e) for e, n in enumerate(new_of_old))])
    # the gate's row n, the bias' n and the norm scale's row n are the checkpoint's expert at new number n
    assert torch.equal(moe.params["gate.weight"][:, 0].float(), order.float())
    assert torch.equal(moe.params["router_bias"], order.float())
    assert torch.equal(moe.params["experts.routed_experts.expert_output_norm_scale"][:, 0], order.float())
    # the rank's 32 stacked experts are the ones the table puts on it, at their new numbers
    mine = order[32 * rank : 32 * rank + 32]
    for name in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
        assert torch.equal(moe.experts.held[name].flatten(1)[:, 0].long(), mine)
    assert sorted(new_of_old[e] // 32 for e in mine.tolist()) == [rank] * 32
    assert torch.equal(moe.params["shared_up_proj.weight"], torch.full((H, H), 7.0))


def test_without_ep_every_stacked_expert_is_renumbered():
    moe = _Moe(9, ep=False)
    expert_relabel._load_weights(moe, iter(_checkpoint()))
    order = expert_relabel.old_of_new(9)
    for name in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
        assert torch.equal(moe.experts.held[name].flatten(1)[:, 0].long(), order)


def test_a_rank_gathers_its_own_experts_rows_alone(monkeypatch):
    gathered = []
    real = torch.Tensor.index_select
    monkeypatch.setattr(
        torch.Tensor, "index_select", lambda t, d, i: gathered.append(len(i)) or real(t, d, i)
    )
    expert_relabel._load_weights(_Moe(4, rank=3), iter(_checkpoint()))
    # gate, bias and norm scale whole; the four stacked tensors the rank's 32 rows each
    assert sorted(gathered) == [32] * 4 + [E] * 3


def _layer_out(x, gate, bias, experts):
    """A MoE layer's routed output: sigmoid scores, top-8 by the biased score, weights renormalized, each expert's
    output (a matrix) weighted in slot order."""
    scores = torch.sigmoid(x @ gate.t())
    _, ids = torch.topk(scores + bias, TOPK, dim=1)
    w = scores.gather(1, ids)
    w = w / w.sum(1, keepdim=True)
    out = torch.zeros_like(x)
    for k in range(TOPK):
        out += w[:, k : k + 1] * torch.einsum("nh,nhg->ng", x, experts[ids[:, k]])
    return ids, out


def test_the_renumbered_layer_routes_to_the_same_experts_and_computes_the_same():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, H, generator=g)
    gate, bias = torch.randn(E, H, generator=g), torch.randn(E, generator=g) * 0.1
    experts = torch.randn(E, H, H, generator=g)
    moe = _Moe(7)
    expert_relabel._load_weights(
        moe,
        iter(
            [
                ("gate.weight", gate),
                ("router_bias", bias),
                ("experts.routed_experts.expert_output_norm_scale", experts),
            ]
        ),
    )
    ids, out = _layer_out(x, gate, bias, experts)
    new_ids, new_out = _layer_out(
        x,
        moe.params["gate.weight"],
        moe.params["router_bias"],
        moe.params["experts.routed_experts.expert_output_norm_scale"],
    )
    new_of_old = torch.tensor(expert_relabel.table.NEW_OF_OLD[7])
    assert torch.equal(new_of_old[ids], new_ids)
    # one rank, the same slots in the same order: the same bits (ranks' bf16 partials group experts otherwise)
    assert torch.equal(out, new_out)


@pytest.mark.parametrize("case", ["disabled", "redundant", "dense_layer", "unknown_layer"])
def test_otherwise_the_checkpoints_numbering(monkeypatch, case):
    moe = _Moe(
        {"dense_layer": 0, "unknown_layer": 99}.get(case, 3), redundant=8 if case == "redundant" else 0
    )
    if case == "disabled":
        monkeypatch.setenv("AKLR_DISABLE", expert_relabel.ROUTE_ID)
    assert expert_relabel._load_weights(moe, iter(_checkpoint())) is FallbackReason.OUT_OF_CONTRACT
    assert moe.params == {} and moe.experts.held == {}


def test_a_per_expert_tensor_of_another_expert_count_fails():
    moe = _Moe(2)
    with pytest.raises(RuntimeError, match="experts, not 256"):
        expert_relabel._load_weights(moe, iter([("router_bias", torch.zeros(128))]))
