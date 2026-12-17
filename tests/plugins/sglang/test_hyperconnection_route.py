# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gated hyper-connection routes across a sublayer boundary, on stand-ins of sglang 0.5.23's GatedResidual: a
write-back whose next norm belongs to a mixer seen before takes that mixer's down projection, and the mixer's mix
then runs only its up projection; anything else keeps the write-back and the mix apart. A prefill chunk's mix takes
the injection logits of its own mixer's write-back, which then does not read the normalized streams."""

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.hyperconnection import api

GATED_RESIDUAL = "sglang.srt.layers.hyperconnection.GatedResidual"
ROUTES = {declared.target: declared.route for declared in hook.routes()}
MIX = ROUTES[f"{GATED_RESIDUAL}.mix"]
COMBINE_AND_NORMALIZE = ROUTES[f"{GATED_RESIDUAL}.combine_and_normalize"]

N, HS, LOWRANK = 4, 256, 32


class Op:
    """An op's api: serves or refuses every call, records what it was handed."""

    def __init__(self, result, ask=None):
        self.result, self.ask, self.calls, self.asks = result, ask, [], []

    def fallback_reason(self, *args, **kwargs):
        self.asks.append((args, kwargs))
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
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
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

    def gate_stream_on(self):
        """sglang's CUDA decode path: the mix prepares partials for its own write-back."""
        self._gate_stream = 0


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
        "hc_mix_inject_prefill": Op(
            lambda: (torch.zeros(N, HS), torch.zeros(N, 4)), FallbackReason.NO_WORKLOAD
        ),
        "hc_combine_norm_logits_prefill": Op(lambda: (streams(), streams())),
    }
    for name, op in found.items():
        monkeypatch.setattr(api, name, op)
    return found


def boundary(writer, reader):
    """writer's write-back into reader's mix, as qwen4_exp runs them; the mix's residuals."""
    hyper = streams()
    normed = streams()
    residual, next_normed = COMBINE_AND_NORMALIZE(
        writer, torch.randn(N, HS), (hyper, normed, None), reader.hc_norm
    )
    return MIX(reader, residual, normalized_input=next_normed)


def test_a_seen_mixer_takes_the_down_projection_from_the_write_back(ops):
    writer, reader = Mixer(), Mixer()
    MIX(reader, streams())  # the first forward: the reader's norm is not yet known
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
    MIX(reader, streams())
    ops["hc_mix_up"].ask = FallbackReason.NO_WORKLOAD
    boundary(writer, reader)
    assert not ops["hc_combine_norm_down"].calls and len(ops["hc_combine_norm"].calls) == 1


def test_a_write_back_the_down_op_does_not_take_allocates_no_t(ops, monkeypatch):
    """A prefill chunk or the op turned off: the write-back op is asked without a t, and none is made."""
    writer, reader = Mixer(), Mixer()
    MIX(reader, streams())
    ops["hc_combine_norm_down"].ask = FallbackReason.NO_WORKLOAD
    made = []
    empty = torch.empty
    monkeypatch.setattr(
        api.torch, "empty", lambda *args, **kwargs: made.append(args) or empty(*args, **kwargs)
    )
    boundary(writer, reader)
    ((_, asked),) = ops["hc_combine_norm_down"].asks
    assert "t_out" not in asked and not made
    assert not ops["hc_mix_up"].asks and not ops["hc_combine_norm_down"].calls
    assert len(ops["hc_combine_norm"].calls) == 1 and len(ops["hc_mix"].calls) == 2


def test_the_write_back_fills_the_t_the_mix_was_asked_about(ops):
    writer, reader = Mixer(), Mixer()
    MIX(reader, streams())
    boundary(writer, reader)
    ((asked, _),) = ops["hc_mix_up"].asks
    t = asked[1]
    assert t.shape == (N, LOWRANK) and t.dtype == torch.bfloat16
    ((_, kwargs),) = ops["hc_combine_norm_down"].calls
    assert kwargs["t_out"] is t


def test_another_mixer_ignores_a_pending_t(ops):
    writer, reader, other = Mixer(), Mixer(), Mixer()
    MIX(reader, streams())
    hyper, normed = streams(), streams()
    residual, next_normed = COMBINE_AND_NORMALIZE(
        writer, torch.randn(N, HS), (hyper, normed, None), reader.hc_norm
    )
    MIX(other, residual, normalized_input=next_normed)
    assert not ops["hc_mix_up"].calls and len(ops["hc_mix"].calls) == 2


def test_the_mix_takes_the_very_t_and_streams_the_write_back_made(ops):
    writer, reader = Mixer(), Mixer()
    MIX(reader, streams())
    residual_out, normed_out, t = streams(), streams(), torch.zeros(N, LOWRANK)
    ops["hc_combine_norm_down"].result = (residual_out, normed_out, t)
    mixed, residuals = boundary(writer, reader)
    ((args, _),) = ops["hc_mix_up"].calls
    assert args[0] is normed_out and args[1] is t
    assert mixed is ops["hc_mix_up"].result
    # sglang's mix hands back the streams it read and their norm, no partials
    assert residuals[0] is residual_out and residuals[1] is normed_out and residuals[2] is None
    assert reader.hc_norm.calls == 1  # the first forward's only


def test_a_mix_refused_at_the_call_runs_whole_on_the_given_norm(ops):
    writer, reader = Mixer(), Mixer()
    MIX(reader, streams())
    ops["hc_mix_up"].result = FallbackReason.NO_WORKLOAD
    boundary(writer, reader)
    assert len(ops["hc_mix_up"].calls) == 1 and len(ops["hc_mix"].calls) == 2
    assert reader.hc_norm.calls == 1  # the write-back's norm is the mix's input


def test_a_write_back_refused_at_the_call_runs_without_the_down_projection(ops):
    writer, reader = Mixer(), Mixer()
    MIX(reader, streams())
    ops["hc_combine_norm_down"].result = FallbackReason.NO_WORKLOAD
    boundary(writer, reader)
    assert len(ops["hc_combine_norm"].calls) == 1
    assert not ops["hc_mix_up"].calls and len(ops["hc_mix"].calls) == 2


@pytest.mark.parametrize("case", ["other_hc_count", "gate_stream"])
def test_a_reader_the_ops_do_not_take_keeps_them_apart(ops, case):
    writer, reader = Mixer(), Mixer()
    MIX(reader, streams())
    if case == "other_hc_count":
        reader.hc_count = 2
    else:
        reader.gate_stream_on()
    boundary(writer, reader)
    assert not ops["hc_combine_norm_down"].calls and len(ops["hc_combine_norm"].calls) == 1
    assert not ops["hc_mix_up"].calls


def test_streams_of_another_shape_do_not_take_a_pending_t(ops):
    writer, reader = Mixer(), Mixer()
    MIX(reader, streams())
    _, next_normed = COMBINE_AND_NORMALIZE(
        writer, torch.randn(N, HS), (streams(), streams(), None), reader.hc_norm
    )
    MIX(reader, torch.randn(N + 1, 4 * HS).to(torch.bfloat16), normalized_input=next_normed)
    assert not ops["hc_mix_up"].calls and len(ops["hc_mix"].calls) == 2


@pytest.mark.parametrize("case", ["partials", "no_norm_of_the_streams", "no_next_norm", "whole_width_norm"])
def test_other_write_backs_stay_on_sglang(ops, case):
    """sglang's own fused write-back (its partials), streams it did not normalize, a write-back with no
    next norm, or a next norm over the whole width: no op is asked."""
    writer, next_norm = Mixer(), Norm()
    residuals = [streams(), streams(), None]
    if case == "partials":
        residuals[2] = object()
    elif case == "no_norm_of_the_streams":
        residuals[1] = None
    elif case == "no_next_norm":
        next_norm = None
    else:
        next_norm.group_size = 4 * HS
    result = COMBINE_AND_NORMALIZE(writer, torch.randn(N, HS), tuple(residuals), next_norm)
    assert result is FallbackReason.OUT_OF_CONTRACT
    assert not any(op.calls for op in ops.values())


def test_a_mix_no_op_takes_runs_no_norm(ops):
    reader = Mixer()
    ops["hc_mix"].ask = FallbackReason.NO_WORKLOAD
    assert MIX(reader, streams()) is FallbackReason.NO_WORKLOAD
    assert reader.hc_norm.calls == 0 and not ops["hc_mix"].calls and not ops["hc_mix_prefill"].calls


def prefill_chunk(ops):
    """The decode ops refuse the chunk's token count, the prefill ops with the logits take it."""
    for name in ("hc_mix", "hc_combine_norm", "hc_combine_norm_down", "hc_mix_up"):
        ops[name].ask = FallbackReason.NO_WORKLOAD
    ops["hc_combine_norm_prefill"].ask = None
    ops["hc_combine_norm_prefill"].result = lambda: (streams(), streams())
    ops["hc_mix_inject_prefill"].ask = None


def test_a_prefill_mix_hands_its_logits_to_its_own_write_back(ops):
    mixer, reader = Mixer(), Mixer()
    prefill_chunk(ops)
    logits = torch.randn(N, 4)
    ops["hc_mix_inject_prefill"].result = (torch.zeros(N, HS), logits)
    hyper = streams()
    mixed, residuals = MIX(mixer, hyper)
    ((args, _),) = ops["hc_mix_inject_prefill"].calls
    assert args[2] is mixer.block_inject_weight.weight and args[1] is mixer.input_mix_weight_down.weight
    assert residuals[0] is hyper and residuals[1] is args[0] and residuals[2] is None
    assert not ops["hc_mix"].calls and not ops["hc_mix_prefill"].calls
    COMBINE_AND_NORMALIZE(mixer, torch.randn(N, HS), residuals, reader.hc_norm)
    ((args, kwargs),) = ops["hc_combine_norm_logits_prefill"].calls
    assert args[0] is hyper and args[2] is logits and args[3] is reader.hc_norm.weight
    assert not ops["hc_combine_norm_prefill"].calls and not ops["hc_combine_norm"].calls


def test_the_prefill_mix_reads_the_given_norm(ops):
    mixer = Mixer()
    prefill_chunk(ops)
    normed = streams()
    MIX(mixer, streams(), normalized_input=normed)
    ((args, _),) = ops["hc_mix_inject_prefill"].calls
    assert args[0] is normed and mixer.hc_norm.calls == 0


def test_another_mixers_write_back_ignores_the_logits(ops):
    mixer, other, reader = Mixer(), Mixer(), Mixer()
    prefill_chunk(ops)
    _, residuals = MIX(mixer, streams())
    COMBINE_AND_NORMALIZE(other, torch.randn(N, HS), residuals, reader.hc_norm)
    assert not ops["hc_combine_norm_logits_prefill"].calls and len(ops["hc_combine_norm_prefill"].calls) == 1


def test_logits_of_other_rows_are_not_taken(ops):
    mixer, reader = Mixer(), Mixer()
    prefill_chunk(ops)
    ops["hc_mix_inject_prefill"].result = (torch.zeros(N, HS), torch.zeros(N + 1, 4))
    _, residuals = MIX(mixer, streams())
    COMBINE_AND_NORMALIZE(mixer, torch.randn(N, HS), residuals, reader.hc_norm)
    assert not ops["hc_combine_norm_logits_prefill"].calls and len(ops["hc_combine_norm_prefill"].calls) == 1


def test_a_write_back_refused_with_the_logits_reads_the_streams(ops):
    mixer, reader = Mixer(), Mixer()
    prefill_chunk(ops)
    ops["hc_combine_norm_logits_prefill"].result = FallbackReason.NO_WORKLOAD
    _, residuals = MIX(mixer, streams())
    COMBINE_AND_NORMALIZE(mixer, torch.randn(N, HS), residuals, reader.hc_norm)
    assert len(ops["hc_combine_norm_logits_prefill"].calls) == 1
    ((args, _),) = ops["hc_combine_norm_prefill"].calls
    assert args[2] is residuals[1] and args[3] is mixer.block_inject_weight.weight


def test_a_mix_the_inject_op_does_not_take_makes_no_logits(ops):
    mixer, reader = Mixer(), Mixer()
    _, residuals = MIX(mixer, streams())  # decode-sized: hc_mix takes it
    assert len(ops["hc_mix"].calls) == 1 and not ops["hc_mix_inject_prefill"].calls
    COMBINE_AND_NORMALIZE(mixer, torch.randn(N, HS), residuals, reader.hc_norm)
    assert not ops["hc_combine_norm_logits_prefill"].calls and len(ops["hc_combine_norm"].calls) == 1


def test_a_mixer_without_a_write_back_asks_no_inject_op(ops):
    mixer = Mixer()
    del mixer.block_inject_weight
    prefill_chunk(ops)
    ops["hc_mix_prefill"].ask = None
    ops["hc_mix_prefill"].result = torch.zeros(N, HS)
    MIX(mixer, streams())
    assert not ops["hc_mix_inject_prefill"].asks and len(ops["hc_mix_prefill"].calls) == 1


def test_the_logits_pair_goes_first(ops):
    """A count both take (a verify batch from the prefill ops' lowest count to 256 rows): the write-back leaves the
    next mix's down projection to that mix, which takes the injection logits of its own write-back on the same read."""
    writer, reader = Mixer(), Mixer()
    ops["hc_mix_inject_prefill"].ask = None
    MIX(reader, streams())  # the reader's norm is now known
    _, residuals = MIX(writer, streams())
    normed_out = streams()
    ops["hc_combine_norm_logits_prefill"].result = (streams(), normed_out)
    COMBINE_AND_NORMALIZE(writer, torch.randn(N, HS), residuals, reader.hc_norm)
    assert not ops["hc_combine_norm_down"].calls and len(ops["hc_combine_norm_logits_prefill"].calls) == 1
    MIX(reader, streams(), normalized_input=normed_out)
    assert not ops["hc_mix_up"].calls and len(ops["hc_mix_inject_prefill"].calls) == 3


def test_a_reader_without_a_write_back_takes_the_down_projection(ops):
    """The next mix cannot take the injection logits (its mixer has no write-back): the down projection rides on the
    write-back, as at a count the prefill ops do not take."""
    writer, reader = Mixer(), Mixer()
    del reader.block_inject_weight
    ops["hc_mix_inject_prefill"].ask = None
    MIX(reader, streams())
    _, residuals = MIX(writer, streams())
    COMBINE_AND_NORMALIZE(writer, torch.randn(N, HS), residuals, reader.hc_norm)
    assert len(ops["hc_combine_norm_down"].calls) == 1


def test_a_write_back_the_logits_op_does_not_take_keeps_the_down_projection(ops):
    """The next mix could take the injection logits, but its write-back could not use them: the down projection rides
    on this write-back, as at a count the logits pair does not take."""
    writer, reader = Mixer(), Mixer()
    ops["hc_mix_inject_prefill"].ask = None
    ops["hc_combine_norm_logits_prefill"].ask = FallbackReason.NO_WORKLOAD
    MIX(reader, streams())
    _, residuals = MIX(writer, streams())
    COMBINE_AND_NORMALIZE(writer, torch.randn(N, HS), residuals, reader.hc_norm)
    assert len(ops["hc_combine_norm_down"].calls) == 1
