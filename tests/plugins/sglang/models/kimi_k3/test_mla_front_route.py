# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The K3 MLA front inside post_attn's routed steps: which widths every rank takes it at, and which layer calls of a
step run it."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang.models.kimi_k3 import mla_front_route as front_route

TP, BANK = 8, 8
HIDDEN, HEADS = 16, 4
SERVED = frozenset({(1, 8), (2, 16)})
MODULE = "mla_front_kernel_stand_in"


def _layer(idx, prev=0, writes=False, *, mla=True):
    attn = SimpleNamespace(w_kc=object() if mla else None)
    return SimpleNamespace(layer_idx=idx, self_attn=attn, prev_valid_blocks=prev, is_block_write_layer=writes)


def _covered():
    return {1: _layer(1, 1, False), 2: _layer(2, 2, True), 3: _layer(3, mla=False)}


@pytest.fixture
def spec(monkeypatch):
    """The monokernel spec's helpers the front reads, stood in for."""
    from aklr.plugins.sglang.monokernels import kimik3

    stand_in = SimpleNamespace(
        MLA_KERNEL_HEADS=HEADS,
        mla_call_args=lambda layer, tp_size: {"qkv_a_weight": torch.zeros(2, HIDDEN), "of": layer.layer_idx},
        mla_outputs=lambda rows, heads, tp_size, device: {
            "q_packed": torch.zeros(rows, heads),
            "k_nope8": torch.zeros(rows, 2),
            "k_pe8": torch.zeros(rows, 3),
            "gate": torch.zeros(rows, 5),
        },
        mla_step_reason=lambda attn, forward_batch: forward_batch.not_decode,
    )
    monkeypatch.setitem(sys.modules, "aklr.plugins.sglang.monokernels.kimik3.spec", stand_in)
    monkeypatch.setattr(kimik3, "spec", stand_in, raising=False)
    return stand_in


class Kernel:
    """Stands for the dispatched op: logs its launches; declines where told."""

    def __init__(self, log, *, declined_rows=(), at_launch=None, raises=None):
        self.log, self.declined_rows, self.at_launch, self.raises = log, declined_rows, at_launch, raises

    def fallback_reason(self, **call):
        return FallbackReason.NOT_MEASURED if call["prefix"].shape[0] in self.declined_rows else None

    def serving(self, **call):
        return SimpleNamespace(misc={"module_name": MODULE})

    def __call__(self, **call):
        self.log.append(("launch", call["prefix"].shape[0], call["n_blocks"], call["write_bank"]))
        if self.raises:
            raise self.raises
        if self.at_launch:
            return self.at_launch
        return call["q_packed"], call["k_nope8"], call["k_pe8"], call["gate"]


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


def _set_up(kernel, gather=alike, covered=None):
    return front_route.set_up(covered or _covered(), SERVED, kernel, gather, TP, BANK)


def test_no_mla_layer_asks_nothing(spec):
    def gather(state):
        raise AssertionError("no rank may be asked here")

    assert _set_up(Kernel([]), gather, {3: _layer(3, mla=False)}) is None


def test_without_a_routed_step_of_8_rows_no_layer_is_read(spec):
    spec.mla_call_args = None

    def gather(state):
        raise AssertionError("no rank may be asked here")

    assert front_route.set_up(_covered(), frozenset({(1, 5), (2, 10)}), Kernel([]), gather, TP, BANK) is None


def test_an_mla_layer_whose_tensors_the_launch_does_not_take_is_left_out(spec, monkeypatch):
    log = []
    _module(monkeypatch, log)
    taken = spec.mla_call_args
    spec.mla_call_args = lambda layer, tp_size: None if layer.layer_idx == 2 else taken(layer, tp_size)
    front = _set_up(Kernel(log))
    assert set(front.args) == {1}
    assert {e[2:] for e in log if e[0] == "launch"} == {(1, False)}
    spec.mla_call_args = lambda layer, tp_size: None
    assert _set_up(Kernel(log), gather=None) is None


def test_every_variant_is_prepared_and_connected_before_the_first_launch(spec, monkeypatch):
    log = []
    _module(monkeypatch, log)
    front = _set_up(Kernel(log))
    assert front.rows == {8}
    assert {i: args["of"] for i, args in front.args.items()} == {1: 1, 2: 2}
    assert [entry[0] for entry in log] == ["prepare"] * 2 + ["connect"] + ["launch"] * 2
    assert log[2] == ("connect", TP, ["offer"] * TP)
    assert [e[1:] for e in log[3:]] == [(8, 1, False), (8, 2, True)]


def test_the_two_request_step_is_left_to_sglang_and_never_asked_about(spec, monkeypatch, caplog):
    log, asked = [], []
    _module(monkeypatch, log)
    kernel = Kernel(log)
    declines = kernel.fallback_reason
    kernel.fallback_reason = lambda **call: asked.append(call["prefix"].shape[0]) or declines(**call)
    assert _set_up(kernel).rows == {8}
    assert set(asked) == {8} and {e[1] for e in log if e[0] != "connect"} == {8}
    assert "step shapes (requests, rows) [(1, 8)]" in caplog.text


def test_a_kernel_without_the_two_steps_is_still_launched_and_said(spec, monkeypatch, caplog):
    log = []
    _module(monkeypatch, log, split=False)
    assert _set_up(Kernel(log)).rows == {8}
    assert [entry[0] for entry in log] == ["launch"] * 2
    assert "builds its buffers inside its first launch" in caplog.text


def test_a_width_one_rank_declines_is_launched_on_none(spec, monkeypatch, caplog):
    log = []
    _module(monkeypatch, log)

    def gather(state):
        if isinstance(state, dict):
            return [state] * 7 + [{(1, 8): "8 rows: not_measured"}]
        return [state] * TP

    assert _set_up(Kernel(log), gather) is None
    assert log == []
    assert "rank 7: 8 rows: not_measured" in caplog.text


def test_every_width_declined_prepares_nothing(spec, monkeypatch):
    log = []
    _module(monkeypatch, log)
    assert _set_up(Kernel(log, declined_rows=(8, 16))) is None
    assert log == []


@pytest.mark.parametrize("step", ["prepare", "connect"])
def test_a_rank_failing_before_the_launches_leaves_every_rank_on_sglang(spec, monkeypatch, caplog, step):
    log = []
    error = RuntimeError(f"no room at {step}")
    _module(monkeypatch, log, **{f"{step}_raises": error})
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
        if isinstance(state, tuple) and isinstance(state[0], str) and "warm-up" in state[1]:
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

    def __init__(self, monkeypatch, *, rows=8, writes=False, verify_reaches_o_proj=True):
        self.rows, self.handed, self.cores, self.written = rows, [], [], []
        self.hidden = torch.zeros(rows, HIDDEN)
        self.stream = SimpleNamespace(pending=None, residual=self.hidden)
        self.batch = SimpleNamespace(not_decode=None)
        self.hand = SimpleNamespace(armed=False, core=None)
        self.layer = _layer(5, 1, writes)

        def verify(*operands):
            self.cores.append((self.hand.armed, operands))
            if verify_reaches_o_proj:
                self.hand.core = "o_proj's input"

        self.layer.self_attn.forward_absorb_rocm_core = verify
        residual = SimpleNamespace(
            stream_of=lambda forward_batch: self.stream,
            set_written=lambda hidden, forward_batch: self.written.append(hidden),
        )
        mha = SimpleNamespace(
            resolve_attn_backend=lambda forward_batch: SimpleNamespace(
                forward_metadata=SimpleNamespace(cprr_kernel_heads=HEADS)
            )
        )
        names = "sglang.srt.layers.layer_boundary.residual"
        parts = names.split(".")
        for depth in range(1, len(parts) + 1):
            monkeypatch.setitem(sys.modules, ".".join(parts[:depth]), SimpleNamespace(batch=residual))
        monkeypatch.setitem(sys.modules, f"{names}.batch", residual)
        parts = "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha".split(".")
        for depth in range(2, len(parts)):
            monkeypatch.setitem(sys.modules, ".".join(parts[:depth]), SimpleNamespace())
        monkeypatch.setitem(sys.modules, ".".join(parts), mha)
        from aklr.plugins.sglang.models.kimi_k3 import api

        monkeypatch.setattr(api, "hand_mla_front", lambda *a: self.handed.append(a))

    def run(self, front, bank, **over):
        given = dict(hidden=self.hidden, capture=None, rows=self.rows) | over
        return front_route.core(
            front, {"of": 5}, self.layer, self.hand, bank, given["hidden"], self.batch, "positions",
            "zeros", given["capture"], given["rows"], TP,
        )  # fmt: skip


def _front(kernel, rows=(8, 16)):
    return front_route.Front(kernel, frozenset(rows), {})


@pytest.mark.parametrize("writes", [False, True], ids=["reads the bank", "starts a block"])
def test_a_step_runs_the_launch_and_sglangs_verify_on_it(spec, monkeypatch, writes):
    log, step, bank = [], Step(monkeypatch, writes=writes), Bank(1)
    assert step.run(_front(Kernel(log)), bank) == "o_proj's input"
    assert log == [("launch", 8, 1, writes)]
    ((attn, q_packed, gate),) = step.handed
    assert attn is step.layer.self_attn and q_packed.shape == (8, HEADS) and gate.shape == (8, 5)
    ((armed, operands),) = step.cores
    assert armed and not step.hand.armed and step.hand.core is None
    assert operands[0] is None and operands[1].shape == (8, 1, 3) and operands[3].shape == (8, 1, 2)
    assert operands[4:7] == (step.batch, "zeros", "positions")
    assert (bank.written, step.written) == (([None], [None]) if writes else ([], []))


def _owed(step, bank):
    step.stream.pending = object()


def _other_residual(step, bank):
    step.stream.residual = torch.zeros(8, HIDDEN)


def _owed_output(step, bank):
    step.hidden = step.stream.residual = "an owed output"


def _bank_behind(step, bank):
    bank.num_valid_blocks = 0


def _not_decode(step, bank):
    step.batch.not_decode = "prefill"


@pytest.mark.parametrize(
    ("change", "over", "front_rows"),
    [
        (None, {}, (16,)),
        (None, {"capture": object()}, (8,)),
        (_owed_output, {}, (8,)),
        (None, {"rows": 16}, (8, 16)),
        (_owed, {}, (8,)),
        (_other_residual, {}, (8,)),
        (_bank_behind, {}, (8,)),
        (_not_decode, {}, (8,)),
    ],
    ids=["width not taken", "capture", "no tensor", "rows", "owed sum", "residual", "bank", "not decode"],
)
def test_a_step_the_launch_cannot_stand_for_stays_sglangs(spec, monkeypatch, change, over, front_rows):
    log, step, bank = [], Step(monkeypatch), Bank(1)
    if change:
        change(step, bank)
    assert step.run(_front(Kernel(log), front_rows), bank, **over) is None
    assert log == [] and step.handed == [] and step.cores == [] and bank.written == []


@pytest.mark.parametrize("rows", [8, 16])
def test_the_front_as_set_up_takes_the_8_row_step_and_leaves_the_16_row_one(spec, monkeypatch, rows):
    log = []
    _module(monkeypatch, log)
    front = _set_up(Kernel(log))
    front = front_route.Front(front.kernel, front.rows, {5: {"of": 5}})
    step, bank = Step(monkeypatch, rows=rows), Bank(1)
    del log[:]
    assert step.run(front, bank) == ("o_proj's input" if rows == 8 else None)
    assert log == ([("launch", 8, 1, False)] if rows == 8 else [])
    assert len(step.cores) == len(step.handed) == int(rows == 8)


def test_a_call_the_dispatcher_declines_stays_sglangs(spec, monkeypatch):
    log, step = [], Step(monkeypatch)
    assert step.run(_front(Kernel(log, declined_rows=(8,))), Bank(1)) is None
    assert log == [] and step.handed == []


def test_a_fall_back_at_the_launch_itself_is_an_error(spec, monkeypatch):
    step = Step(monkeypatch)
    with pytest.raises(RuntimeError, match="layer 5 fell back inside a step: not_warmed"):
        step.run(_front(Kernel([], at_launch=FallbackReason.NOT_WARMED)), Bank(1))
    assert step.handed == []


def test_a_verify_that_never_reaches_o_proj_is_an_error(spec, monkeypatch):
    step = Step(monkeypatch, verify_reaches_o_proj=False)
    with pytest.raises(RuntimeError, match="did not reach o_proj"):
        step.run(_front(Kernel([])), Bank(1))
    assert not step.hand.armed
