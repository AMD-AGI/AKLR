# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gated hyper-connection routes across a sublayer boundary, on stand-ins of sglang 0.5.23's GatedResidual: a
write-back whose next norm belongs to a mixer seen before takes that mixer's down projection, and the mixer's mix
then runs only its up projection; anything else keeps the write-back and the mix apart."""

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang.layers.hyperconnection import api

N, HS, LOWRANK = 4, 256, 32


class Op:
    """An op's api: serves or refuses every call, records what it was handed."""

    def __init__(self, result, ask=None):
        self.result, self.ask, self.calls = result, ask, []

    def fallback_reason(self, *args, **kwargs):
        return self.ask

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result() if callable(self.result) else self.result


class Linear:
    def __init__(self, rows, cols):
        self.weight = torch.randn(rows, cols).to(torch.bfloat16)


class Norm:
    def __init__(self):
        self.weight, self.variance_epsilon, self.group_size = torch.zeros(4 * HS), 1e-6, HS

    def __call__(self, x):
        return x.clone()


class Config:
    hc_per_branch_norm = True


class Mixer:
    """A GatedResidual with a mix and a write-back."""

    def __init__(self):
        self.hc_count, self.hidden_size, self.config, self._gate_stream = 4, HS, Config(), None
        self.hc_norm = Norm()
        self.input_mix_weight_down = Linear(LOWRANK, 4 * HS)
        self.input_mix_weight_up = Linear(4 * HS, LOWRANK)
        self.block_inject_weight = Linear(4, 4 * HS)


def streams():
    return torch.randn(N, 4 * HS).to(torch.bfloat16)


@pytest.fixture
def ops(monkeypatch):
    mixed = torch.zeros(N, HS)
    found = {
        "hc_mix": Op(mixed),
        "hc_mix_prefill": Op(None, FallbackReason.NO_WORKLOAD),
        "hc_mix_up": Op(mixed),
        "hc_combine_norm": Op(lambda: (streams(), streams())),
        "hc_combine_norm_prefill": Op(None, FallbackReason.NO_WORKLOAD),
        "hc_combine_norm_down": Op(lambda: (streams(), streams(), torch.zeros(N, LOWRANK))),
    }
    for name, op in found.items():
        monkeypatch.setattr(api, name, op)
    monkeypatch.setattr(api, "_MIXER_OF_NORM", api.weakref.WeakKeyDictionary())
    return found


def boundary(writer, reader):
    """writer's write-back into reader's mix, as qwen4_exp runs them; the mix's residuals."""
    hyper = streams()
    normed = streams()
    residual, next_normed = api._combine_and_normalize(
        writer, torch.randn(N, HS), (hyper, normed, None), reader.hc_norm
    )
    return api._mix(reader, residual, normalized_input=next_normed)


def test_a_seen_mixer_takes_the_down_projection_from_the_write_back(ops):
    writer, reader = Mixer(), Mixer()
    api._mix(reader, streams())  # the first forward: the reader's norm is not yet known
    assert len(ops["hc_mix"].calls) == 1
    boundary(writer, reader)
    assert len(ops["hc_combine_norm_down"].calls) == 1 and not ops["hc_combine_norm"].calls
    ((args, kwargs),) = ops["hc_mix_up"].calls
    assert args[2] is reader.input_mix_weight_up.weight
    assert len(ops["hc_mix"].calls) == 1  # the mix ran only its up projection
    down_args, _ = ops["hc_combine_norm_down"].calls[0]
    assert down_args[5] is reader.input_mix_weight_down.weight


def test_an_unseen_norm_keeps_them_apart(ops):
    writer, reader = Mixer(), Mixer()
    boundary(writer, reader)
    assert len(ops["hc_combine_norm"].calls) == 1 and not ops["hc_combine_norm_down"].calls
    assert len(ops["hc_mix"].calls) == 1 and not ops["hc_mix_up"].calls


def test_no_down_projection_unless_the_mix_takes_its_t(ops):
    writer, reader = Mixer(), Mixer()
    api._mix(reader, streams())
    ops["hc_mix_up"].ask = FallbackReason.NO_WORKLOAD
    boundary(writer, reader)
    assert not ops["hc_combine_norm_down"].calls and len(ops["hc_combine_norm"].calls) == 1


def test_another_mixer_ignores_a_pending_t(ops):
    writer, reader, other = Mixer(), Mixer(), Mixer()
    api._mix(reader, streams())
    hyper, normed = streams(), streams()
    residual, next_normed = api._combine_and_normalize(
        writer, torch.randn(N, HS), (hyper, normed, None), reader.hc_norm
    )
    api._mix(other, residual, normalized_input=next_normed)
    assert not ops["hc_mix_up"].calls and len(ops["hc_mix"].calls) == 2
