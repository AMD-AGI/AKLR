# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The simulated acceptance length every TP rank draws alike, on an SGLang whose own draw takes no generator."""

import sys
from types import ModuleType

import pytest
import torch

from aklr.plugins.sglang.monokernels.deepseek_v41.glue import accept


def verify_module(monkeypatch, method, sample):
    module = ModuleType(accept.VERIFY)
    module.SIMULATE_ACC_METHOD = method
    module.sample_simulated_acc_len = sample
    monkeypatch.setitem(sys.modules, accept.VERIFY, module)


def sglang_0_5_23(simulate_acc_len, simulate_acc_method, max_len):
    raise AssertionError("draws from torch's global stream: the ranks would differ")


def draws(mean, max_len, seed, n=4000):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return [accept._sample_len(mean, max_len, generator) for _ in range(n)]


@pytest.mark.parametrize("method", ["match-expected", "multinomial"])
def test_two_ranks_of_one_seed_draw_the_same_lengths(monkeypatch, method):
    verify_module(monkeypatch, method, sglang_0_5_23)
    assert draws(4.07, 6, seed=42, n=200) == draws(4.07, 6, seed=42, n=200)
    assert draws(4.07, 6, seed=42, n=200) != draws(4.07, 6, seed=43, n=200)


def test_match_expected_draws_the_two_lengths_around_the_mean_at_its_rate(monkeypatch):
    verify_module(monkeypatch, "match-expected", sglang_0_5_23)
    lengths = draws(4.07, 6, seed=0)
    assert set(lengths) == {4, 5}
    assert sum(lengths) / len(lengths) == pytest.approx(4.07, abs=0.02)


@pytest.mark.parametrize(("mean", "max_len", "length"), [(9.0, 6, 6), (6.0, 6, 6), (0.2, 6, 1), (3.0, 6, 3)])
def test_match_expected_keeps_a_length_inside_the_block(monkeypatch, mean, max_len, length):
    verify_module(monkeypatch, "match-expected", sglang_0_5_23)
    assert set(draws(mean, max_len, seed=0, n=50)) == {length}


def test_multinomial_rounds_a_normal_draw_into_the_block(monkeypatch):
    verify_module(monkeypatch, "multinomial", sglang_0_5_23)
    lengths = draws(4.07, 6, seed=0)
    assert min(lengths) >= 1 and max(lengths) <= 6
    assert sum(lengths) / len(lengths) == pytest.approx(4.07, abs=0.1)


def test_another_method_is_refused_as_sglang_refuses_it(monkeypatch):
    verify_module(monkeypatch, "uniform", sglang_0_5_23)
    with pytest.raises(ValueError, match="uniform"):
        draws(4.07, 6, seed=0, n=1)


def test_an_sglang_whose_draw_takes_a_generator_draws_it(monkeypatch):
    seen = []

    def sample(simulate_acc_len, simulate_acc_method, max_len, generator=None):
        seen.append((simulate_acc_len, simulate_acc_method, max_len, generator))
        return 3

    verify_module(monkeypatch, "match-expected", sample)
    generator = torch.Generator(device="cpu")
    assert accept._sample_len(4.07, 6, generator) == 3
    assert seen == [(4.07, "match-expected", 6, generator)]
