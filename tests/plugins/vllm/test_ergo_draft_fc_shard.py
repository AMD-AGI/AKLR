# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's DSpark draft fc under TP8 (CPU): at a sharded row count each rank multiplies its eighth of the output
columns, from ROW_SPLIT_FROM rows its eighth of the rows by the whole weight, and the TP group's all-gather is the
whole fc; where any rank disagreed at the first call, and for any call outside the route's contract, every rank runs
vLLM's whole fc."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import draft_fc_shard

(ROUTE,) = (
    declared.route for declared in hook.routes() if declared.route.__module__ == draft_fc_shard.__name__
)
TP, OUT, IN, ROWS, PREFILL = 8, 64, 320, 7, 61
WIDTH = OUT // TP


class ReplicatedLinear:  # vLLM's class, by name
    def __init__(self, weight, bias=None):
        self.weight, self.bias, self.quant_method = weight, bias, UnquantizedLinearMethod()


class UnquantizedLinearMethod:  # vLLM's, by name: keeps the weight of each call
    def __init__(self):
        self.weights = []

    def apply(self, layer, x, bias=None):
        self.weights.append(layer.weight)
        return F.linear(x, layer.weight)


@pytest.fixture
def tp(monkeypatch):
    """vLLM's TP group of 8 as the route reads it, this rank's index settable, the row split from 32 rows. Its
    all-gather puts the block it is handed among the other ranks' columns, or rows (dim 0, the last padded with zero
    rows), of the whole fc (``whole``, which a test sets; ``wrong``: other values instead); the agreement exchange
    hands back this rank's verdict and the others' (``others_agree``)."""
    tp = SimpleNamespace(
        rank_in_group=3,
        world_size=TP,
        cpu_group="cpu",
        whole=None,
        wrong=False,
        others_agree=True,
        others_need_probe=False,
    )

    def all_gather(x, dim):
        if dim == 0:
            part = x.shape[0]
            out = F.pad(tp.whole, (0, 0, 0, max(TP * part - tp.whole.shape[0], 0)))[: TP * part]
            out = out + (1.0 if tp.wrong else 0.0)
            out[tp.rank_in_group * part : (tp.rank_in_group + 1) * part] = x
            return out
        out = tp.whole.clone() + (1.0 if tp.wrong else 0.0)
        out[:, tp.rank_in_group * WIDTH : (tp.rank_in_group + 1) * WIDTH] = x
        return out

    def all_gather_object(flags, ok, group):
        if isinstance(ok, tuple):  # whether a rank's first rows need the probe
            flags[:] = [ok] + [(ok[0], tp.others_need_probe)] * (len(flags) - 1)
        else:
            flags[:] = [ok] + [tp.others_agree] * (len(flags) - 1)

    tp.all_gather = all_gather
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setattr(draft_fc_shard, "_SHAPE", (OUT, IN))
    monkeypatch.setattr(draft_fc_shard, "ROW_SPLIT_FROM", 32)
    monkeypatch.setattr(draft_fc_shard.dist, "get_world_size", lambda group: TP)
    monkeypatch.setattr(draft_fc_shard.dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    yield tp
    env.reset_cache("AKLR_DISABLE")


def drafter(rows=ROWS, bias=None):
    """A draft model of its own (the route keeps its verdicts on the fc's weight) and context rows for it."""
    weight = torch.randn(OUT, IN).bfloat16()
    model = SimpleNamespace(fc=ReplicatedLinear(weight, bias), use_aux_hidden_state=True)
    return SimpleNamespace(model=model), torch.randn(rows, IN).bfloat16()


def test_each_rank_multiplies_its_eighth_and_the_gather_is_the_whole_fc(tp):
    self, x = drafter()
    tp.whole = F.linear(x, self.model.fc.weight)
    assert torch.equal(ROUTE(self, x), tp.whole)
    assert torch.equal(ROUTE(self, x), tp.whole)
    # the first call's check and its rows, then the second call's: each this rank's rows of the weight alone
    own = self.model.fc.weight[tp.rank_in_group * WIDTH : (tp.rank_in_group + 1) * WIDTH]
    assert len(self.model.fc.quant_method.weights) == 3
    assert all(torch.equal(w, own) for w in self.model.fc.quant_method.weights)


def test_from_row_split_from_rows_each_rank_multiplies_its_eighth_of_the_rows_by_the_whole_weight(tp):
    tp.rank_in_group = 7  # 61 rows: 8 a rank, the last rank's 5 padded to 8
    self, x = drafter(rows=PREFILL)
    tp.whole = F.linear(x, self.model.fc.weight)
    torch.testing.assert_close(ROUTE(self, x), tp.whole)
    torch.testing.assert_close(ROUTE(self, x), tp.whole)
    # the first call's check on the first 32 rows, then the two calls: each the whole weight
    assert len(self.model.fc.quant_method.weights) == 3
    assert all(w is self.model.fc.weight for w in self.model.fc.quant_method.weights)


@pytest.mark.parametrize(
    ("case", "rows"), [("this rank", ROWS), ("another rank", ROWS), ("another rank", PREFILL)]
)
def test_where_any_rank_disagrees_at_the_first_call_every_later_call_is_the_whole_fc(tp, case, rows):
    self, x = drafter(rows)
    tp.whole = F.linear(x, self.model.fc.weight)
    tp.wrong, tp.others_agree = case == "this rank", case != "another rank"
    assert ROUTE(self, x) is FallbackReason.INACCURATE
    tp.wrong = False
    assert ROUTE(self, x) is FallbackReason.INACCURATE
    assert len(self.model.fc.quant_method.weights) == 1


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("turned off", FallbackReason.DISABLED),
        ("a row count not sharded", FallbackReason.NO_WORKLOAD),
        ("rows short of the row split", FallbackReason.NO_WORKLOAD),
        ("a first call inside a capture", FallbackReason.NOT_WARMED),
        ("the row split inside a capture", FallbackReason.OUT_OF_CONTRACT),
        ("an fc with a bias", FallbackReason.OUT_OF_CONTRACT),
        ("TP4", FallbackReason.OUT_OF_CONTRACT),
    ],
)
def test_otherwise_every_rank_runs_vllms_whole_fc(tp, monkeypatch, case, reason):
    rows = {
        "a row count not sharded": 8,
        "rows short of the row split": 31,
        "the row split inside a capture": 32,
    }
    self, x = drafter(rows=rows.get(case, ROWS), bias=torch.zeros(OUT) if "bias" in case else None)
    if case == "turned off":
        monkeypatch.setenv("AKLR_DISABLE", draft_fc_shard.ROUTE_ID)
        env.reset_cache("AKLR_DISABLE")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: case.endswith("inside a capture"))
    tp.world_size = 4 if case == "TP4" else TP
    assert ROUTE(self, x) is reason
    assert not self.model.fc.quant_method.weights


def test_a_first_call_on_values_not_finite_is_checked_on_the_probe_and_shards(tp):
    # vLLM's dummy runs leave values that are not finite in the context rows; the first call's check then runs on rows
    # alike on every rank instead (the other ranks' columns of the fc follow whatever rows this rank multiplies)
    self, x = drafter()
    weight, method = self.model.fc.weight, self.model.fc.quant_method
    apply = method.apply

    def apply_and_the_whole_fc(layer, rows, bias=None):
        tp.whole = F.linear(rows, weight)
        return apply(layer, rows, bias)

    method.apply = apply_and_the_whole_fc
    bad = x.clone()
    bad[2, 5], bad[4, 0] = float("nan"), float("inf")
    assert isinstance(ROUTE(self, bad), torch.Tensor)
    checked = method.weights[0]
    assert torch.equal(ROUTE(self, x), F.linear(x, weight))
    assert checked.shape == (WIDTH, IN)


@pytest.mark.parametrize(("case", "why"), [("this rank", "values: |difference|"), ("another rank", "agrees")])
def test_a_disagreement_is_logged_with_this_ranks_reason(tp, caplog, case, why):
    self, x = drafter()
    tp.whole = F.linear(x, self.model.fc.weight)
    tp.wrong, tp.others_agree = case == "this rank", case != "another rank"
    with caplog.at_level("WARNING", logger=draft_fc_shard.__name__):
        assert ROUTE(self, x) is FallbackReason.INACCURATE
    assert f"(this rank: {why}" in caplog.text


@pytest.mark.parametrize("others", ["finite", "not finite"])
def test_where_another_ranks_first_rows_are_not_finite_every_rank_checks_the_probe(tp, others):
    # this rank's rows are finite; where another's are not, this rank checks the probe too, and the route shards
    self, x = drafter()
    weight, method = self.model.fc.weight, self.model.fc.quant_method
    apply, checked = method.apply, []

    def apply_and_the_whole_fc(layer, rows, bias=None):
        checked.append(rows)
        tp.whole = F.linear(rows, weight)
        return apply(layer, rows, bias)

    method.apply = apply_and_the_whole_fc
    tp.others_need_probe = others == "not finite"
    assert isinstance(ROUTE(self, x), torch.Tensor)
    assert torch.equal(checked[0], x) is (others == "finite")
    assert torch.equal(ROUTE(self, x), F.linear(x, weight))


@pytest.mark.parametrize(("first", "on"), [("finite", "the rows"), ("not finite", "the probe")])
def test_an_agreement_is_logged_once_a_row_count_with_what_it_was_checked_on(tp, caplog, first, on):
    self, x = drafter()
    weight, method = self.model.fc.weight, self.model.fc.quant_method
    apply = method.apply

    def apply_and_the_whole_fc(layer, rows, bias=None):
        tp.whole = F.linear(rows, weight)
        return apply(layer, rows, bias)

    method.apply = apply_and_the_whole_fc
    rows = x.clone()
    if first == "not finite":
        rows[0, 0] = float("nan")
    with caplog.at_level("WARNING", logger=draft_fc_shard.__name__):
        ROUTE(self, rows)
        ROUTE(self, x)
    lines = [r.getMessage() for r in caplog.records if "agrees with the whole one" in r.getMessage()]
    assert lines == [
        f"aklr Ergo: the split draft fc ({ROWS} rows sharded by columns) agrees with the whole one on every TP rank, checked on {on}"
    ]
