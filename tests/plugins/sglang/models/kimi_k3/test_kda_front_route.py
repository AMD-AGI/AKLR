# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The K3 KDA front inside post_attn's routed steps: which layers and widths every rank takes it at, and which layer
calls of a step run it."""

import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang.models.kimi_k3 import kda_front_route as front_route

TP = 8
HIDDEN, HEADS, WIDTH = 16, 2, 128
SERVED = frozenset({(1, 8), (2, 16)})
MODULE = "kda_front_kernel_stand_in"


def _layer(idx, prev=0, writes=False, *, kda=True, readable=True):
    attn = SimpleNamespace(qkv_conv1d=object()) if kda else SimpleNamespace(w_kc=object())
    return SimpleNamespace(
        layer_idx=idx, self_attn=attn, prev_valid_blocks=prev, is_block_write_layer=writes, readable=readable
    )


def _covered():
    return {1: _layer(1, 1, False), 2: _layer(2, 2, True), 3: _layer(3, kda=False)}


@pytest.fixture
def spec(monkeypatch):
    """The monokernel spec's helpers the front reads, stood in for."""
    from aklr.plugins.sglang.monokernels import kimik3

    stand_in = SimpleNamespace(
        front_call_args=lambda layer: (
            {"a_log": torch.zeros(HEADS), "qkvg_weight": torch.zeros(2, HIDDEN), "of": layer.layer_idx}
            if layer.readable
            else None
        ),
        front_stand_in=lambda rows, steps, n_blocks, write_bank, heads, device: {
            "prefix": torch.zeros(rows, HIDDEN),
            "n_blocks": n_blocks,
            "write_bank": write_bank,
            "steps": steps,
            "heads": heads,
        },
        front_step_reason=lambda layer, forward_batch, rows: forward_batch.not_a_chain,
        front_state=lambda layer, requests: {"state_of": (layer.layer_idx, requests)},
    )
    monkeypatch.setitem(sys.modules, "aklr.plugins.sglang.monokernels.kimik3.spec", stand_in)
    monkeypatch.setattr(kimik3, "spec", stand_in, raising=False)
    return stand_in


class Kernel:
    """Stands for the dispatched op: logs its launches; declines where told."""

    def __init__(self, log, *, declined_rows=(), at_launch=None, raises=None):
        self.log, self.declined_rows, self.at_launch, self.raises = log, declined_rows, at_launch, raises
        self.calls = []

    def fallback_reason(self, **call):
        return FallbackReason.NOT_MEASURED if call["prefix"].shape[0] in self.declined_rows else None

    def serving(self, **call):
        return SimpleNamespace(misc={"module_name": MODULE})

    def __call__(self, **call):
        self.calls.append(call)
        self.log.append(("launch", call["prefix"].shape[0], call["n_blocks"], call["write_bank"]))
        if self.raises:
            raise self.raises
        return self.at_launch or call.get("core", "core")


def _module(monkeypatch, log, *, split=True, prepare_raises=None, connect_raises=None):
    module = ModuleType(MODULE)

    def prepare(**call):
        log.append(("prepare", call["prefix"].shape[0]))
        if prepare_raises:
            raise prepare_raises
        return "offer"

    def connect(device, tp_size, offers):
        log.append(("connect", tp_size, list(offers)))
        if connect_raises:
            raise connect_raises

    if split:
        module.prepare, module.connect = prepare, connect
    monkeypatch.setitem(sys.modules, MODULE, module)


def alike(state):
    return [state] * TP


def _set_up(kernel, gather=alike, covered=None, served=SERVED):
    return front_route.set_up(covered or _covered(), served, kernel, gather, TP)


def test_the_default_kernel_is_the_monokernels_kda_front():
    from aklr.plugins.sglang.monokernels.kimik3.api import kimik3_kda_front

    assert front_route.default_kernel() is kimik3_kda_front


def test_every_variant_is_prepared_and_connected_before_the_first_launch(spec, monkeypatch, caplog):
    log = []
    _module(monkeypatch, log)
    kernel = Kernel(log)
    front = _set_up(kernel)
    assert front.rows == {8}
    assert {i: args["of"] for i, args in front.args.items()} == {1: 1, 2: 2}
    assert [entry[0] for entry in log] == ["prepare"] * 2 + ["connect"] + ["launch"] * 2
    assert log[2] == ("connect", TP, ["offer"] * TP)
    assert [e[1:] for e in log[3:]] == [(8, 1, False), (8, 2, True)]
    # a request's chain is the step's rows over its requests
    assert {(c["prefix"].shape[0], c["steps"], c["heads"]) for c in kernel.calls} == {(8, 8, 2)}
    assert "aklr Kimi-K3 kda_front route: 2 KDA layers, step shapes (requests, rows) [(1, 8)]" in caplog.text


def test_the_two_request_step_is_left_to_sglang_and_never_asked_about(spec, monkeypatch, caplog):
    log, asked = [], []
    _module(monkeypatch, log)
    kernel = Kernel(log)
    declines = kernel.fallback_reason
    kernel.fallback_reason = lambda **call: asked.append(call["prefix"].shape[0]) or declines(**call)
    assert _set_up(kernel).rows == {8}
    assert set(asked) == {8} and {e[1] for e in log if e[0] != "connect"} == {8}
    assert "step shapes (requests, rows) [(1, 8)]" in caplog.text


def test_every_width_declined_prepares_nothing_and_says_why(spec, monkeypatch, caplog):
    log = []
    _module(monkeypatch, log)
    assert _set_up(Kernel(log, declined_rows=(8, 16))) is None
    assert log == [] and "not_measured" in caplog.text


def test_routed_widths_the_front_is_not_built_for_are_not_asked_about(spec, monkeypatch, caplog):
    log = []
    _module(monkeypatch, log)
    caplog.set_level(logging.INFO)
    assert _set_up(Kernel(log), served=frozenset({(1, 5), (2, 10)})) is None
    assert log == [] and "no routed step of 8 rows" in caplog.text


def test_a_kda_layer_the_launch_does_not_read_is_left_out_and_said(spec, monkeypatch, caplog):
    log = []
    _module(monkeypatch, log)
    covered = _covered() | {4: _layer(4, 3, False, readable=False)}
    assert set(_set_up(Kernel(log), covered=covered).args) == {1, 2}
    assert "1 of 3 KDA layers are not as the launch reads them" in caplog.text
    assert _set_up(Kernel(log), covered={4: covered[4]}) is None


def test_ranks_whose_layers_differ_all_stay_sglangs(spec, monkeypatch, caplog):
    log = []
    _module(monkeypatch, log)

    def gather(state):
        return [state] * (TP - 1) + [((1,), None)]

    assert _set_up(Kernel(log), gather) is None
    assert log == [] and "the ranks read different KDA layers" in caplog.text


def test_reading_a_layer_raising_leaves_every_rank_on_sglang(spec, monkeypatch, caplog):
    log, asked = [], []
    _module(monkeypatch, log)

    def broken(layer):
        raise AttributeError("no A_log")

    spec.front_call_args = broken
    assert _set_up(Kernel(log), lambda state: asked.append(state) or alike(state)) is None
    assert log == [] and len(asked) == 1 and "no A_log" in caplog.text


def test_a_width_one_rank_declines_is_launched_on_none(spec, monkeypatch, caplog):
    log = []
    _module(monkeypatch, log)

    def gather(state):
        if isinstance(state, dict):
            return [state] * 7 + [{(1, 8): "8 rows: not_measured", (2, 16): "16 rows: not_measured"}]
        return [state] * TP

    assert _set_up(Kernel(log), gather) is None
    assert log == []
    assert "rank 7: 8 rows: not_measured" in caplog.text


@pytest.mark.parametrize("step", ["prepare", "connect"])
def test_a_rank_failing_before_the_launches_leaves_every_rank_on_sglang(spec, monkeypatch, caplog, step):
    log = []
    _module(monkeypatch, log, **{f"{step}_raises": RuntimeError(f"no room at {step}")})
    assert _set_up(Kernel(log)) is None
    assert not [e for e in log if e[0] == "launch"]
    assert f"{step} raised" in caplog.text


@pytest.mark.parametrize("kind", ["raises", "declines"])
def test_a_warm_up_that_every_rank_fails_alike_leaves_the_front_off(spec, monkeypatch, caplog, kind):
    log = []
    _module(monkeypatch, log)
    kernel = (
        Kernel(log, raises=MemoryError("no room"))
        if kind == "raises"
        else Kernel(log, at_launch=FallbackReason.NOT_WARMED)
    )
    assert _set_up(kernel) is None
    assert "left to SGLang" in caplog.text


def test_a_warm_up_that_some_ranks_alone_fail_ends_the_start(spec, monkeypatch):
    log = []
    _module(monkeypatch, log)

    def gather(state):
        # rank 0 stopped at its first launch, the others went past it
        if isinstance(state, tuple) and isinstance(state[1], str) and "warm-up" in state[1]:
            return [state] + [None] * 7
        return [state] * TP

    with pytest.raises(RuntimeError, match="warm-up launches parted: rank 0: 8 rows, 1 bank rows"):
        _set_up(Kernel(log, raises=MemoryError("no room")), gather)


class Bank:
    def __init__(self, valid):
        self.num_valid_blocks, self.block_residual, self.written = valid, torch.zeros(1), []

    def _count_write(self, row):
        self.written.append(row)


class Step:
    """A routed step as ``core`` reads it, with the sglang it calls on stood in for."""

    def __init__(self, monkeypatch, *, rows=8, writes=False):
        self.rows, self.written = rows, []
        self.hidden = torch.zeros(rows, HIDDEN)
        self.stream = SimpleNamespace(pending=None, residual=self.hidden)
        self.batch = SimpleNamespace(not_a_chain=None, spec_info=SimpleNamespace(draft_token_num=8))
        self.layer = _layer(5, 1, writes)
        residual = SimpleNamespace(
            stream_of=lambda forward_batch: self.stream,
            set_written=lambda hidden, forward_batch: self.written.append(hidden),
        )
        names = "sglang.srt.layers.layer_boundary.residual"
        parts = names.split(".")
        for depth in range(1, len(parts) + 1):
            monkeypatch.setitem(sys.modules, ".".join(parts[:depth]), SimpleNamespace(batch=residual))
        monkeypatch.setitem(sys.modules, f"{names}.batch", residual)

    def run(self, front, bank, **over):
        given = dict(hidden=self.hidden, capture=None, rows=self.rows) | over
        return front_route.core(
            front, {"a_log": torch.zeros(HEADS), "of": 5}, self.layer, bank, given["hidden"], self.batch,
            given["capture"], given["rows"],
        )  # fmt: skip


def _front(kernel, rows=(8, 16)):
    return front_route.Front(kernel, frozenset(rows), {}, set())


@pytest.mark.parametrize("writes", [False, True], ids=["reads the bank", "starts a block"])
@pytest.mark.parametrize("rows", [8, 16])
def test_a_step_is_the_launch_on_the_layers_state(spec, monkeypatch, rows, writes):
    log, step, bank = [], Step(monkeypatch, rows=rows, writes=writes), Bank(1)
    kernel = Kernel(log)
    core = step.run(_front(kernel), bank)
    (call,) = kernel.calls
    assert core is call["core"] and core.shape == (rows, HEADS * WIDTH) and core.dtype == step.hidden.dtype
    assert call["prefix"] is step.hidden and call["bank"] is bank.block_residual
    assert (call["n_blocks"], call["write_bank"], call["of"]) == (1, writes, 5)
    assert call["state_of"] == (5, rows // 8)
    assert (bank.written, step.written) == (([None], [None]) if writes else ([], []))


def _owed(step, bank):
    step.stream.pending = object()


def _other_residual(step, bank):
    step.stream.residual = torch.zeros(8, HIDDEN)


def _owed_output(step, bank):
    step.hidden = step.stream.residual = "an owed output"


def _bank_behind(step, bank):
    bank.num_valid_blocks = 0


def _not_a_chain(step, bank):
    step.batch.not_a_chain = "tree verify"


@pytest.mark.parametrize(
    ("change", "over", "front_rows", "said"),
    [
        (None, {}, (16,), "a width the launch is not served at"),
        (None, {"capture": object()}, (8,), "gathered rows are captured"),
        (_owed_output, {}, (8,), "its stream is not a written tensor"),
        (None, {"rows": 16}, (8, 16), "the stream's rows are not the step's"),
        (_owed, {}, (8,), "its stream is not a written tensor"),
        (_other_residual, {}, (8,), "its stream is not a written tensor"),
        (_bank_behind, {}, (8,), "the bank is not at the layer's rows"),
        (_not_a_chain, {}, (8,), "tree verify"),
    ],
    ids=["width not taken", "capture", "no tensor", "rows", "owed sum", "residual", "bank", "not a chain"],
)
def test_a_step_the_launch_cannot_stand_for_stays_sglangs_said_once(
    spec, monkeypatch, caplog, change, over, front_rows, said
):
    log, step, bank = [], Step(monkeypatch), Bank(1)
    if change:
        change(step, bank)
    front = _front(Kernel(log), front_rows)
    assert step.run(front, bank, **over) is None
    assert step.run(front, bank, **over) is None
    assert log == [] and bank.written == [] and step.written == []
    assert caplog.text.count(f"layer 5 left to SGLang: {said}") == 1


@pytest.mark.parametrize("rows", [8, 16])
def test_the_front_as_set_up_takes_the_8_row_step_and_leaves_the_16_row_one(spec, monkeypatch, rows):
    log = []
    _module(monkeypatch, log)
    front = _set_up(Kernel(log))
    front = front_route.Front(front.kernel, front.rows, {5: {**front.args[1], "of": 5}}, set())
    step, bank = Step(monkeypatch, rows=rows), Bank(1)
    del log[:]
    core = step.run(front, bank)
    assert (core is not None) == (rows == 8)
    assert [e[1] for e in log if e[0] == "launch"] == ([8] if rows == 8 else [])


def test_a_call_the_dispatcher_declines_stays_sglangs(spec, monkeypatch, caplog):
    log, step = [], Step(monkeypatch)
    assert step.run(_front(Kernel(log, declined_rows=(8,))), Bank(1)) is None
    assert log == [] and "layer 5 left to SGLang: not_measured" in caplog.text


def test_a_fall_back_at_the_launch_itself_is_an_error(spec, monkeypatch):
    step = Step(monkeypatch)
    with pytest.raises(RuntimeError, match="layer 5 fell back inside a step: not_warmed"):
        step.run(_front(Kernel([], at_launch=FallbackReason.NOT_WARMED)), Bank(1))
    assert step.written == []
