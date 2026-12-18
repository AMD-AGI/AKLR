# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sampled DSpark draft's Markov block offered through SGLang's draft sampler entry (``draft.py``), on CPU
stand-ins of the draft model, its TP group of four and the op: the draft setups that keep SGLang's block, the batch
sizes the ranks agree on and the op's first calls there, and a step's call of the op on the draft block."""

import importlib
import importlib.util
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from aklr.core.runtime.dispatch import FallbackReason

GAMMA, PART, TP, RANK, DIM = 5, 8, 4, 1, 4
NOISE_KEY = 0x2D2A9C317E44B1F3


class Anything:
    """Whatever SGLang's monokernel spec interface hands draft.py at import, where SGLang is not installed."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return Anything()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Anything()


def spec_interface(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return Anything()


@pytest.fixture
def draft(monkeypatch):
    """draft.py, on a stand-in of SGLang's spec interface where SGLang is not installed."""
    if importlib.util.find_spec("sglang") is None:
        for name in (
            "sglang",
            "sglang.kernels",
            "sglang.kernels.plugin_kernels",
            "sglang.kernels.plugin_kernels.amd",
        ):
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
        interface = ModuleType("sglang.kernels.plugin_kernels.amd.spec")
        interface.__getattr__ = spec_interface
        monkeypatch.setitem(sys.modules, interface.__name__, interface)
    return importlib.import_module("aklr.plugins.sglang.monokernels.deepseek_v41_flash.draft")


class DSparkV4MarkovHead:
    """SGLang's Markov head as rank RANK of TP4 holds it: markov_w2 sharded with an unpadded vocabulary, bf16."""

    def __init__(self, *, padded=False, w2_dtype=torch.bfloat16):
        vocab = PART * TP
        self.vocab_size = vocab - 2 if padded else vocab
        self.markov_w1 = SimpleNamespace(weight=torch.ones(vocab, DIM, dtype=torch.bfloat16))
        self.markov_w2 = SimpleNamespace(weight=torch.arange(vocab * DIM).view(vocab, DIM).to(w2_dtype))
        self._tp_shard = SimpleNamespace(org_vocab_start=RANK * PART, org_vocab_end=RANK * PART + PART)
        self._shard_group = SimpleNamespace(
            world_size=TP, rank_in_group=RANK, cpu_group="the group's gloo group"
        )
        self.vocab_shard = SimpleNamespace(start=RANK * PART, width=PART)


class VanillaMarkov(DSparkV4MarkovHead):
    """Another Markov head."""


class Draft:
    """The DSpark draft model: its Markov head, the target's lm_head shard, the base logits of a block."""

    def __init__(self, head=None, *, fp32_head=False):
        self.markov_head = DSparkV4MarkovHead() if head is None else head
        self.sample_from_anchor = True
        self._use_fp32_lm_head = fp32_head
        self._opt_markov_w2_tp_shard = True
        self.lm_head = SimpleNamespace(
            weight=torch.zeros(PART, DIM, dtype=torch.bfloat16), num_embeddings_per_partition=PART
        )
        self.hidden = []

    def compute_base_logits(self, hidden):
        self.hidden.append(hidden)
        return torch.full((hidden.shape[0], PART), 2.0, dtype=torch.bfloat16), hidden + 1


class Op:
    """deepseek_v41_flash_markov_block as the api serves it, at the batch sizes ``served``."""

    def __init__(self, served):
        self.served, self.calls, self.reason = served, [], None

    def fallback_reason(self, **call):
        return None if call["base_logits"].shape[0] in self.served else FallbackReason.NO_WORKLOAD

    def __call__(self, **call):
        self.calls.append(call)
        if self.reason is not None:
            return self.reason
        call["tokens"].fill_(9)
        call["noise_offset"].add_(1)
        return call["tokens"], call["step_logits"]


@pytest.fixture
def op(monkeypatch):
    from aklr.plugins.sglang.monokernels.deepseek_v41_flash import api

    served = Op({1, 2, 3, 4})
    monkeypatch.setattr(api, "deepseek_v41_flash_markov_block", served)
    return served


@pytest.fixture
def group(monkeypatch):
    """torch.distributed's default group, the draft's TP group of four (rank RANK): each all_reduce's group, and
    the batch sizes its peers serve (``peers``, None: those this rank serves)."""
    seen = SimpleNamespace(groups=[], peers=None)

    def all_reduce(tensor, op=None, group=None):
        assert op == dist.ReduceOp.MIN
        seen.groups.append(group)
        if seen.peers is not None:
            tensor.copy_(torch.minimum(tensor, torch.tensor(seen.peers, dtype=tensor.dtype)))

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: TP)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: RANK)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    return seen


def bind(model, **changes):
    """SGLang's bind_dspark_draft_strategy's call of the draft sampler factory: (steps, its arguments)."""
    max_bs = changes.get("max_bs", 6)
    args = {
        "gamma": GAMMA,
        "max_bs": max_bs,
        "greedy_draft": False,
        "noise": SimpleNamespace(key=NOISE_KEY, offset=torch.zeros(1, dtype=torch.int64)),
        "draft_tokens": torch.zeros(max_bs * GAMMA, dtype=torch.int64),
        "step_logits": torch.zeros(max_bs, GAMMA, PART),
        "step_temperatures": torch.ones(max_bs),
    } | changes
    return model.__dict__["_megakernel"].built.draft_sampler(**args), args


def test_the_entry_is_offered_where_nothing_holds_it(draft):
    model = Draft()
    draft.install_markov_block(model)
    entry = model.__dict__["_megakernel"]
    assert entry.built is entry and callable(entry.draft_sampler)
    assert entry.widths == () and entry.graph_variants is None and entry.tensor_entry is None
    assert (entry.draft_loop, entry.draft_extend, entry.begin_draft_round, entry.prepare) == (None,) * 4
    draft.install_markov_block(model)
    assert model.__dict__["_megakernel"] is entry
    other = Draft()
    other.__dict__["_megakernel"] = "another plugin's"
    draft.install_markov_block(other)
    assert other.__dict__["_megakernel"] == "another plugin's"


@pytest.mark.parametrize(
    ("model", "changes"),
    [
        (lambda: Draft(), {"greedy_draft": True}),
        (lambda: Draft(VanillaMarkov()), {}),
        (lambda: Draft(fp32_head=True), {}),
        (lambda: Draft(DSparkV4MarkovHead(padded=True)), {}),
        (lambda: Draft(DSparkV4MarkovHead(w2_dtype=torch.float32)), {}),
        # the step logits gathered whole: no sharded accept
        (lambda: Draft(), {"step_logits": torch.zeros(6, GAMMA, PART * TP)}),
        (lambda: Draft(), {"step_logits": None}),
    ],
    ids=[
        "greedy",
        "another_head",
        "fp32_head",
        "padded_vocab",
        "fp32_markov_w2",
        "whole_step_logits",
        "no_logits",
    ],
)
def test_a_draft_the_op_does_not_take_keeps_sglang_s_block(draft, op, group, model, changes):
    model = model()
    draft.install_markov_block(model)
    steps, _ = bind(model, **changes)
    assert [steps(bs) for bs in range(1, 7)] == [None] * 6
    assert op.calls == []


def test_another_group_than_the_default_one_keeps_sglang_s_block(draft, op, group, monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2 * TP)
    model = Draft()
    draft.install_markov_block(model)
    steps, _ = bind(model)
    assert steps(1) is None and op.calls == []


def test_the_ranks_agree_on_the_batch_sizes_and_call_the_op_once_at_each(draft, op, group):
    group.peers = [1, 1, 0, 1, 1, 1]  # a peer's op does not serve 3
    model = Draft()
    draft.install_markov_block(model)
    steps, args = bind(model)
    assert [steps(bs) is not None for bs in range(1, 7)] == [True, True, False, True, False, False]
    assert group.groups == ["the group's gloo group"]
    # once each, on scratch buffers: the server's noise counter, tokens and step logits untouched
    assert [call["base_logits"].shape for call in op.calls] == [(bs, GAMMA, PART) for bs in (1, 2, 4)]
    assert (
        args["noise"].offset.item() == 0 and not args["draft_tokens"].any() and not args["step_logits"].any()
    )
    assert all(call["tp_size"] == TP and call["noise_key"] == NOISE_KEY for call in op.calls)


def test_a_step_runs_the_op_on_the_draft_block(draft, op, group):
    model = Draft()
    draft.install_markov_block(model)
    steps, args = bind(model)
    op.calls.clear()
    input_ids = torch.arange(10, dtype=torch.int64) + 100
    hidden = torch.zeros(2 * GAMMA, 3)
    tokens, features = steps(2)(hidden, input_ids.view(2, GAMMA)[:, 0])
    assert model.hidden == [hidden] and torch.equal(features, hidden + 1)
    (call,) = op.calls
    assert call["base_logits"].shape == (2, GAMMA, PART)
    # the block itself, its anchors at column 0
    assert call["draft_block_ids"].data_ptr() == input_ids.data_ptr()
    assert torch.equal(call["draft_block_ids"], input_ids.view(2, GAMMA))
    assert torch.equal(
        call["markov_w2"], model.markov_head.markov_w2.weight[RANK * PART : RANK * PART + PART]
    )
    assert call["markov_w1"] is model.markov_head.markov_w1.weight
    assert call["noise_offset"] is args["noise"].offset and args["noise"].offset.item() == 1
    assert call["temperatures"].data_ptr() == args["step_temperatures"].data_ptr()
    assert call["step_logits"].shape == (2, GAMMA, PART)
    assert call["step_logits"].data_ptr() == args["step_logits"].data_ptr()
    assert tokens.shape == (2, GAMMA) and tokens.data_ptr() == args["draft_tokens"].data_ptr()
    assert (args["draft_tokens"][: 2 * GAMMA] == 9).all() and not args["draft_tokens"][2 * GAMMA :].any()


def test_anchors_that_are_not_a_view_of_the_block_are_copied_into_it(draft, op, group):
    model = Draft()
    draft.install_markov_block(model)
    steps, _ = bind(model)
    op.calls.clear()
    steps(2)(torch.zeros(2 * GAMMA, 3), torch.tensor([7, 8]))
    ids = op.calls[0]["draft_block_ids"]
    assert ids.shape == (2, GAMMA) and ids[:, 0].tolist() == [7, 8]


def test_a_step_the_op_falls_back_on_raises(draft, op, group):
    model = Draft()
    draft.install_markov_block(model)
    steps, _ = bind(model)
    op.reason = FallbackReason.OUT_OF_CONTRACT
    with pytest.raises(RuntimeError, match="deepseek_v41_flash_markov_block fell back"):
        steps(1)(torch.zeros(GAMMA, 3), torch.tensor([7]))
