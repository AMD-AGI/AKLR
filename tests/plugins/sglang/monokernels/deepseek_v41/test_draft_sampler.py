# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The step logits the draft's Markov kernels write, on an SGLang that keeps them whole."""

from types import SimpleNamespace

import torch

from aklr.plugins.sglang.monokernels.deepseek_v41 import draft_sampler
from aklr.plugins.sglang.speculative import dspark_step_logits

MAX_BS, GAMMA, SHARD, VOCAB = 4, 5, 8, 14


def model():
    return SimpleNamespace(lm_head=SimpleNamespace(num_embeddings_per_partition=SHARD))


def test_whole_step_logits_are_swapped_for_the_shards_aklrs_routes_gather(monkeypatch):
    shards = torch.zeros(MAX_BS, GAMMA, SHARD)
    asked = []
    monkeypatch.setattr(dspark_step_logits, "megakernel_shards", lambda *args: asked.append(args) or shards)
    whole = torch.zeros(MAX_BS, GAMMA, VOCAB)
    assert draft_sampler._shard_logits(model(), whole) is shards
    assert asked == [(SHARD, torch.float32, whole.device)]


def test_whole_step_logits_stay_when_the_routes_do_not_take_the_sampler(monkeypatch):
    monkeypatch.setattr(dspark_step_logits, "megakernel_shards", lambda *args: None)
    whole = torch.zeros(MAX_BS, GAMMA, VOCAB)
    assert draft_sampler._shard_logits(model(), whole) is whole


def test_step_logits_already_on_the_shard_or_absent_are_left(monkeypatch):
    def unasked(*args):
        raise AssertionError("asked for shards")

    monkeypatch.setattr(dspark_step_logits, "megakernel_shards", unasked)
    on_shard = torch.zeros(MAX_BS, GAMMA, SHARD)
    assert draft_sampler._shard_logits(model(), on_shard) is on_shard
    assert draft_sampler._shard_logits(model(), None) is None
