# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark draft's fc of Muse Spark on vLLM under TP8 (CPU): on ROCm it is a replicated linear, 8192 x 40960, that
every rank multiplies whole on the same rows once a step. From the row count SHARDED_ROWS states for its shape, each
rank multiplies its own eighth of the output columns with vLLM's unquantized GEMM and the ranks gather the whole;
any other drafter, layer or call is vLLM's combine_hidden_states.

The route keeps, for the process, a layer's first-call verdict by its weight and row bucket: every test here has a
weight of its own, kept alive, so that no test meets what another left."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark import api

CALLEE = "vllm.model_executor.models.qwen3_dflash.DFlashQwen3ForCausalLM.combine_hidden_states"
(COMBINE,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

# a small fc of the draft's kind, sharded from 4 rows for these tests
TP, OUT, IN, FIRST_ROWS = 8, 64, 320, 4
SHARD = OUT // TP
BF16 = torch.bfloat16
KEPT = []


def project(a, b, bias=None):
    """A stand-in for a GEMM: out[i, j] = a[i, 0] * b[j, 0], so output column j is made of the weight's row j alone."""
    return (a.reshape(-1, a.shape[-1])[:, :1].float() * b[:, 0].float()[None, :]).to(a.dtype)


class ReplicatedLinear:
    """vLLM's replicated fc as the route reads it: its weight, no bias, and vLLM's unquantized method, whose apply
    multiplies the weight of the layer it is handed (``gemms`` keeps those weights)."""

    bias = None
    params_dtype = BF16

    def __init__(self, tp):
        column = torch.arange(1, OUT + 1, dtype=torch.float32)[:, None] / OUT
        self.weight = column.expand(OUT, IN).to(BF16).contiguous()
        KEPT.append(self.weight)
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x, bias=None: tp.gemms.append(layer.weight) or project(x, layer.weight, bias)
        )


class ColumnParallelLinear(ReplicatedLinear):
    """The fc vLLM's specialized decode builds: every rank already holds only its columns."""


def rows(n):
    return (torch.arange(1, n + 1, dtype=torch.float32)[:, None] / n).expand(n, IN).to(BF16).contiguous()


@pytest.fixture
def ranks(monkeypatch):
    """vLLM's TP group of 8 as the route reads it, this rank's index settable: its all-gather along the last dim
    hands back the other ranks' columns (``others``, a test sets it) around the shard it was given (``shards``, by
    rank). No graph is being captured. vLLM's own combine_hidden_states is the whole projection (``own`` keeps its
    rows)."""
    tp = SimpleNamespace(
        rank_in_group=0, world_size=TP, cpu_group=None, shards={}, gemms=[], own=[], others=None
    )

    def all_gather(x, dim=-1):
        assert dim == -1
        tp.shards[tp.rank_in_group] = x
        whole = tp.others.clone()
        whole[:, tp.rank_in_group * x.shape[1] : (tp.rank_in_group + 1) * x.shape[1]] = x
        return whole

    tp.all_gather = all_gather
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    vllms_own = lambda self, hidden_states: (  # noqa: E731
        tp.own.append(hidden_states) or project(hidden_states, self.model.fc.weight)
    )
    monkeypatch.setattr(api, "original", lambda route: vllms_own)
    monkeypatch.setitem(api.SHARDED_ROWS, (OUT, IN), FIRST_ROWS)
    return tp


def drafter(tp, fc=ReplicatedLinear, aux=True):
    """Muse Spark's DSpark drafter as the route reads it."""
    return SimpleNamespace(model=SimpleNamespace(fc=fc(tp), use_aux_hidden_state=aux))


def test_the_drafts_fc_of_tp8_is_sharded_at_every_decode_steps_rows():
    """Measured on MI355X x8 from 8 rows (c1's step) up: the fc reads 640 MiB of weight whole and 80 MiB sharded."""
    assert api.SHARDED_ROWS[8192, 40960] == 8


def test_each_rank_multiplies_its_eighth_of_the_fc_with_vllms_gemm_and_the_ranks_gather_the_whole(ranks):
    model, x = drafter(ranks), rows(FIRST_ROWS)
    weight = model.model.fc.weight
    ranks.others = project(x, weight)
    for rank in range(TP):
        ranks.rank_in_group = rank
        ranks.gemms.clear()
        assert torch.equal(COMBINE(model, x), ranks.others)
        (shard,) = ranks.gemms
        assert torch.equal(shard, weight[rank * SHARD : (rank + 1) * SHARD])


def test_the_first_call_of_a_row_bucket_is_checked_against_vllms_combine_once(ranks):
    model, x = drafter(ranks), rows(FIRST_ROWS)
    ranks.others = project(x, model.model.fc.weight)
    COMBINE(model, x)
    COMBINE(model, x)
    assert len(ranks.own) == 1 and ranks.own[0] is x


@pytest.mark.parametrize(
    "case", ["below", "column_parallel", "no_aux", "one_row_vector", "another_width", "tp4"]
)
def test_what_is_not_the_measured_fc_call_is_vllms_combine(ranks, case):
    model, x = drafter(ranks), rows(FIRST_ROWS)
    if case == "below":
        x = rows(FIRST_ROWS - 1)
    elif case == "column_parallel":
        model = drafter(ranks, fc=ColumnParallelLinear)
    elif case == "no_aux":
        model = drafter(ranks, aux=False)
    elif case == "one_row_vector":
        x = x[0]
    elif case == "another_width":
        x = x[:, : IN // 2]
    else:
        ranks.world_size = 4
    assert isinstance(COMBINE(model, x), FallbackReason)
    assert not ranks.shards and not ranks.gemms


def test_the_switch_keeps_vllms_combine(ranks, monkeypatch):
    monkeypatch.setenv("AKLR_MUSE_TP_SHARD", "0")
    env.reset_cache()
    assert isinstance(COMBINE(drafter(ranks), rows(FIRST_ROWS)), FallbackReason)
    assert not ranks.shards
