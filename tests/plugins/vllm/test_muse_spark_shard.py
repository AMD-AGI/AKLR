# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's pooler on vLLM under TP8 (CPU): every rank holds the whole weight and the same rows, so from the row
count SHARDED_ROWS states for the weight's shape each rank multiplies its own eighth of the output columns and
vLLM's TP all-gather hands every rank the whole projection; below it, for any other shape, and wherever the ranks do
not agree with vLLM's own projection, every rank multiplies the whole weight as before.

The route keeps, for the process, a layer's first-call verdict by its weight and row bucket: every test here has a
weight of its own, kept alive, so that no test meets what another left."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark import api

CALLEE = "vllm.models.muse_spark.amd.model.MuseSparkTorchLinearMethod.apply"
(LINEAR,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)
# AKLR's route on vLLM's skinny GEMM: what it replaced is vLLM's own, which the pooler's shard is handed to
(SKINNY,) = (declared.route for declared in hook.routes() if declared.callee == "vllm._custom_ops.wvSplitKrc")

# a small projection of the pooler's kind (fewer output columns than input; a shard vLLM's skinny GEMM takes: 16
# rows of the weight, over 512 wide), sharded from 16 rows for these tests, and at 10 to 12 rows with the skinny GEMM
TP, OUT, IN, FIRST_ROWS = 8, 128, 1024, 16
SKINNY_ROWS = range(10, 13)
CU_COUNT = 256
# and one of the unpooler's kind (more output columns than input), sharded from 16 to 24 rows for these tests
UNPOOLED, POOLED, LAST_ROWS = 256, 64, 24
SHARD = OUT // TP
BF16 = torch.bfloat16
WEIGHTS = []


def project(a, b, bias=None):
    """A stand-in for a GEMM that keeps what the route relies on: output column j is made of the weight's row j
    alone (out[i, j] = a[i, 0] * b[j, 0])."""
    return (a.reshape(-1, a.shape[-1])[:, :1].float() * b[:, 0].float()[None, :]).to(a.dtype)


def pooler(dtype=BF16, out=OUT, width=IN):
    """A pooler of its own: row j of the weight holds (j + 1) / out, so a column tells which row made it."""
    column = torch.arange(1, out + 1, dtype=torch.float32)[:, None] / out
    WEIGHTS.append(column.expand(out, width).to(dtype).contiguous())
    return SimpleNamespace(weight=WEIGHTS[-1])


def unpooler():
    return pooler(out=UNPOOLED, width=POOLED)


def rows(n, dtype=BF16, width=IN):
    return (torch.arange(1, n + 1, dtype=torch.float32)[:, None] / n).expand(n, width).to(dtype).contiguous()


@pytest.fixture
def ranks(monkeypatch):
    """vLLM's TP group of 8 as the route reads it, this rank's index settable. Its all-gather along the last dim
    hands back the other ranks' columns (``others``: the whole projection, which a test sets) around the shard it
    was given, and keeps that shard by rank (``shards``). No graph is being captured. aiter's GEMM and vLLM's own
    projection are ``project``; ``gemms`` keeps the weight each aiter call was handed, ``own`` the rows of vLLM's
    calls and ``own_weights`` their weights. vLLM's skinny GEMM (what AKLR's route on it replaced) is ``project``
    too: ``skinny`` keeps the weight and the compute units of each call, ``fits`` is what vLLM's dispatch says of a shape (``asked`` keeps the shapes), ``skinny_on`` vLLM's own switch."""
    tp = SimpleNamespace(
        rank_in_group=0,
        world_size=TP,
        cpu_group=None,
        shards={},
        gemms=[],
        own=[],
        own_weights=[],
        others=None,
        skinny=[],
        asked=[],
        fits=True,
        skinny_on=True,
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
    envs, utils, rocm = (
        types.ModuleType(name)
        for name in ("vllm.envs", "vllm.model_executor.layers.utils", "vllm.platforms.rocm")
    )
    envs.__getattr__ = lambda name: {"VLLM_ROCM_USE_SKINNY_GEMM": tp.skinny_on}[name]
    utils.num_compute_units = lambda: CU_COUNT
    utils.wvsplitkrc_dispatch = lambda n, k, m, cu_count: tp.asked.append((n, k, m, cu_count)) or (1, tp.fits)
    rocm.on_gfx950 = lambda: True
    for module in (envs, utils, rocm):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    aiter, tuned_gemm = types.ModuleType("aiter"), types.ModuleType("aiter.tuned_gemm")
    aiter.__path__ = []
    tuned_gemm.gemm_a16w16 = lambda a, b, bias: tp.gemms.append(b) or project(a, b, bias)
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setitem(sys.modules, "aiter.tuned_gemm", tuned_gemm)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def vllms_own(self, layer, x, bias=None):
        tp.own.append(x), tp.own_weights.append(layer.weight)
        return project(x, layer.weight, bias)

    vllms_skinny = lambda a, b, cu_count, bias=None: tp.skinny.append((b, cu_count)) or project(a, b, bias)  # noqa: E731
    monkeypatch.setattr(api, "original", lambda route: vllms_skinny if route is SKINNY else vllms_own)
    monkeypatch.setitem(api.SHARDED_ROWS, (OUT, IN), FIRST_ROWS)
    monkeypatch.setitem(api.SKINNY_ROWS, (OUT, IN), SKINNY_ROWS)
    monkeypatch.setitem(api.SHARDED_ROWS, (UNPOOLED, POOLED), FIRST_ROWS)
    monkeypatch.setitem(api.LAST_ROWS, (UNPOOLED, POOLED), LAST_ROWS)
    return tp


def whole_weights(tp):
    """Whether every GEMM so far, aiter's and vLLM's own, was handed a whole weight (no rank sharded)."""
    return all(b.shape == (OUT, IN) for b in tp.gemms + tp.own_weights)


def test_the_pooler_of_tp8_is_sharded_from_72_to_512_rows():
    """Measured on MI355X x8 at every multiple of 8 rows from 64 to 136: from 72 rows the shard and the all-gather
    beat every whole kernel; at 64 rows (c8's decode step) AKLR's whole kernel is faster, and at 8 rows (c1) the
    whole projection is. Above 512 rows a step carries a chunk of a prompt, and the whole pooler keeps the prompt's
    rounding vLLM's."""
    assert (api.SHARDED_ROWS[4096, 8192], api.LAST_ROWS[4096, 8192]) == (72, 512)


def test_above_its_last_rows_every_rank_multiplies_the_whole_pooler(ranks, monkeypatch):
    monkeypatch.setitem(api.LAST_ROWS, (OUT, IN), FIRST_ROWS)
    layer, x = pooler(), rows(FIRST_ROWS + 1)
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert whole_weights(ranks) and not ranks.shards


def test_the_pooler_of_tp8_is_also_sharded_at_16_to_32_rows_with_vllms_skinny_gemm():
    """Measured on MI355X x8 at 16, 24 and 32 rows (the decode steps of two to four requests): vLLM's skinny GEMM
    on a rank's 512 rows of the weight and the all-gather take 12.1 to 12.4 us against 14.2 to 15.7 for the whole
    projection as AKLR serves it. vLLM's dispatch takes the shard up to 32 rows."""
    assert list(api.SKINNY_ROWS[4096, 8192]) == list(range(16, 33))


def test_from_the_served_row_count_each_rank_multiplies_its_eighth_and_the_ranks_gather_the_whole(ranks):
    """The eighth goes through vLLM's own projection, not aiter's GEMM: aiter's tuned table has kernels of its own
    for the shard's shape at some row counts (FlyDSL ones from 2049 rows), and the text served with them was not
    always the text served without the route."""
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(x, layer.weight)
    for rank in range(TP):
        ranks.rank_in_group = rank
        ranks.own_weights.clear()
        assert torch.equal(LINEAR(None, layer, x), ranks.others)
        shard = layer.weight[rank * SHARD : (rank + 1) * SHARD]
        assert [w.shape for w in ranks.own_weights if w is not layer.weight] == [shard.shape]
        assert any(torch.equal(w, shard) for w in ranks.own_weights)
        assert torch.equal(ranks.shards[rank], ranks.others[:, rank * SHARD : (rank + 1) * SHARD])
    assert not ranks.gemms


def test_below_the_served_row_count_every_rank_multiplies_the_whole_weight(ranks):
    layer, x = pooler(), rows(FIRST_ROWS - 1)
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert whole_weights(ranks) and not ranks.shards


@pytest.mark.parametrize("n", [SKINNY_ROWS[0], SKINNY_ROWS[-1]])
def test_at_the_skinny_row_counts_each_rank_multiplies_its_eighth_with_vllms_skinny_gemm(ranks, n):
    """AKLR's route on vLLM's dispatch hands a skinny GEMM to aiter, whose kernel for the shard is the split-K one:
    the shard is handed to vLLM's skinny GEMM itself, where vLLM's dispatch says it takes the shape."""
    layer, x = pooler(), rows(n)
    ranks.others = project(x, layer.weight)
    for rank in range(TP):
        ranks.rank_in_group = rank
        ranks.skinny.clear()
        assert torch.equal(LINEAR(None, layer, x), ranks.others)
        ((shard, cu_count),) = ranks.skinny
        assert torch.equal(shard, layer.weight[rank * SHARD : (rank + 1) * SHARD]) and cu_count == CU_COUNT
        assert torch.equal(ranks.shards[rank], ranks.others[:, rank * SHARD : (rank + 1) * SHARD])
    assert not ranks.gemms and set(ranks.asked) == {(n, IN, SHARD, CU_COUNT)}


@pytest.mark.parametrize("n", [SKINNY_ROWS[0] - 1, SKINNY_ROWS[-1] + 1])
def test_between_the_skinny_and_the_served_row_counts_every_rank_multiplies_the_whole_weight(ranks, n):
    layer, x = pooler(), rows(n)
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert whole_weights(ranks) and len(ranks.gemms) == 1 and not ranks.shards and not ranks.skinny


@pytest.mark.parametrize("case", ["does_not_fit", "vllms_switch", "not_gfx950"])
def test_a_shard_vllms_skinny_gemm_does_not_take_is_not_cut(ranks, monkeypatch, case):
    """Without vLLM's skinny GEMM the shard would run aiter's split-K kernel, slower than the whole projection."""
    if case == "does_not_fit":
        ranks.fits = False
    elif case == "vllms_switch":
        ranks.skinny_on = False
    else:
        monkeypatch.setattr(sys.modules["vllm.platforms.rocm"], "on_gfx950", lambda: False)
    layer, x = pooler(), rows(SKINNY_ROWS[0])
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert whole_weights(ranks) and len(ranks.gemms) == 1 and not ranks.shards and not ranks.skinny


def test_the_switch_keeps_the_skinny_row_counts_on_the_whole_weight_too(ranks, monkeypatch):
    monkeypatch.setenv("AKLR_MUSE_TP_SHARD", "0")
    env.reset_cache()
    layer, x = pooler(), rows(SKINNY_ROWS[0])
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert whole_weights(ranks) and not ranks.shards and not ranks.skinny


def test_the_unpooler_of_tp8_is_sharded_from_192_to_416_rows():
    """Measured on MI355X x8 at 20 captured row counts from 128 to 512: from 192 to 416 rows the unpooler's 1024
    columns a rank through vLLM's own projection and the all-gather take 6 to 13% less than the whole unpooler as
    AKLR serves it (384 rows, c48's decode step: 32.7 us against 37.7); at 128, 160 and from 432 rows under 5%."""
    assert (api.SHARDED_ROWS[8192, 4096], api.LAST_ROWS[8192, 4096]) == (192, 416)


@pytest.mark.parametrize("n", [FIRST_ROWS, LAST_ROWS])
def test_in_its_row_window_the_unpooler_is_each_ranks_eighth_through_vllms_own_projection(ranks, n):
    """aiter's tuned GEMM for the unpooler's shard is its split-K kernel at most row counts; vLLM's own is exact."""
    layer, x = unpooler(), rows(n, width=POOLED)
    ranks.others = project(x, layer.weight)
    shard = UNPOOLED // TP
    for rank in range(TP):
        ranks.rank_in_group = rank
        ranks.own_weights.clear()
        assert torch.equal(LINEAR(None, layer, x), ranks.others)
        assert any(torch.equal(w, layer.weight[rank * shard : (rank + 1) * shard]) for w in ranks.own_weights)
        assert torch.equal(ranks.shards[rank], ranks.others[:, rank * shard : (rank + 1) * shard])
    assert not ranks.gemms


@pytest.mark.parametrize("n", [FIRST_ROWS - 1, LAST_ROWS + 1])
def test_outside_its_row_window_every_rank_multiplies_the_whole_unpooler(ranks, n):
    layer, x = unpooler(), rows(n, width=POOLED)
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert [b is layer.weight for b in ranks.gemms] == [True] and not ranks.shards and not ranks.own


def test_a_layers_first_call_of_a_row_bucket_is_checked_against_vllms_projection_once(ranks):
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(x, layer.weight)
    LINEAR(None, layer, x)
    LINEAR(None, layer, x)
    assert [w is layer.weight for w in ranks.own_weights].count(True) == 1 and all(a is x for a in ranks.own)


def test_where_the_ranks_hold_other_rows_the_bucket_stays_on_the_whole_projection(ranks):
    """Sequence parallelism: the other ranks' columns are of other rows than this rank's, so the gathered projection
    is not vLLM's; the call returns vLLM's and later calls of the bucket multiply the whole weight."""
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(2 * x, layer.weight)
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    ranks.gemms.clear(), ranks.own_weights.clear(), ranks.shards.clear()
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert whole_weights(ranks) and not ranks.shards


def test_a_first_call_inside_a_graph_capture_multiplies_the_whole_weight(ranks, monkeypatch):
    """The check runs vLLM's projection beside the sharded one, which a captured graph must not hold."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    layer, x = pooler(), rows(FIRST_ROWS)
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert whole_weights(ranks) and not ranks.shards and not ranks.own


def test_a_checked_bucket_is_sharded_inside_a_graph_capture(ranks, monkeypatch):
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(x, layer.weight)
    LINEAR(None, layer, x)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    ranks.own_weights.clear()
    assert torch.equal(LINEAR(None, layer, x), ranks.others)
    assert [w.shape for w in ranks.own_weights] == [(SHARD, IN)] and not ranks.gemms


@pytest.mark.parametrize(
    "case",
    ["tp4", "bias", "float32", "three_dims", "another_shape"],
)
def test_what_is_not_the_measured_pooler_call_multiplies_the_whole_weight(ranks, case):
    layer, x, bias = pooler(), rows(FIRST_ROWS), None
    if case == "tp4":
        ranks.world_size = 4
    elif case == "bias":
        bias = torch.zeros(OUT, dtype=BF16)
    elif case == "float32":
        layer, x = pooler(torch.float32), rows(FIRST_ROWS, torch.float32)
    elif case == "three_dims":
        x = x[None]
    else:
        layer.weight = layer.weight[: OUT // 2]
    LINEAR(None, layer, x, bias)
    assert [b is layer.weight for b in ranks.gemms] == [True] and not ranks.shards and not ranks.own


def test_the_switch_keeps_every_rank_on_the_whole_weight(ranks, monkeypatch):
    monkeypatch.setenv("AKLR_MUSE_TP_SHARD", "0")
    env.reset_cache()
    layer, x = pooler(), rows(FIRST_ROWS)
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert whole_weights(ranks) and not ranks.shards and not ranks.own


def test_a_value_the_switch_does_not_document_is_an_error(ranks, monkeypatch):
    monkeypatch.setenv("AKLR_MUSE_TP_SHARD", "off")
    env.reset_cache()
    with pytest.raises(ValueError, match="AKLR_MUSE_TP_SHARD"):
        LINEAR(None, pooler(), rows(FIRST_ROWS))


def aiters_gather(tp, takes):
    """vLLM's TP communicator with aiter's all-gather, as on gfx950: it takes a shard or not (``takes``), and
    gathers as the TP group's own does, keeping the dim it was asked for (``aiter_dims``)."""
    tp.aiter_dims = []

    def custom_all_gather(x, dim=0):
        tp.aiter_dims.append(dim)
        return tp.all_gather(x, dim)

    aiter = SimpleNamespace(should_custom_ag=lambda x: takes, custom_all_gather=custom_all_gather)
    tp.device_communicator = SimpleNamespace(use_aiter_tp_all_gather=True, aiter_ar_comm=aiter)


def test_the_shards_go_through_aiters_all_gather_where_vllms_communicator_has_it(ranks):
    """vLLM's TP all-gather stages a captured graph's shard through a copy; aiter's own reads it in place."""
    aiters_gather(ranks, takes=True)
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(x, layer.weight)
    assert torch.equal(LINEAR(None, layer, x), ranks.others)
    assert ranks.aiter_dims == [-1]


def test_a_shard_aiters_all_gather_does_not_take_goes_through_vllms(ranks):
    aiters_gather(ranks, takes=False)
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(x, layer.weight)
    assert torch.equal(LINEAR(None, layer, x), ranks.others)
    assert ranks.aiter_dims == [] and 0 in ranks.shards


def gathers_from_the_shard(tp, weight, rolled=False):
    """A TP all-gather that works the other ranks' columns out of the shard it is handed (``project``'s column j is
    the rows' first value times row j of ``weight``), so that it answers for any rows; ``rolled``: a collective that
    puts the ranks' columns in another order."""

    def all_gather(x, dim=-1):
        tp.shards[tp.rank_in_group] = x
        first = x[:, :1].float() / weight[tp.rank_in_group * SHARD, 0].float()
        whole = (first * weight[:, 0].float()[None, :]).to(x.dtype)
        return torch.roll(whole, SHARD, dims=1) if rolled else whole

    tp.all_gather = all_gather


def test_a_first_call_on_all_zero_rows_is_checked_on_rows_of_the_routes_own(ranks):
    """vLLM warms a capture size up on buffers that may hold nothing yet: zeros agree with anything, so the check
    then also runs on rows of its own."""
    layer, x = pooler(), torch.zeros((FIRST_ROWS, IN), dtype=BF16)
    gathers_from_the_shard(ranks, layer.weight, rolled=True)
    assert not LINEAR(None, layer, x).any()
    live = rows(FIRST_ROWS)
    ranks.gemms.clear(), ranks.own_weights.clear()
    assert torch.equal(LINEAR(None, layer, live), project(live, layer.weight))
    assert whole_weights(ranks) and [b is layer.weight for b in ranks.gemms] == [True]


def test_all_zero_rows_that_check_out_on_the_routes_own_rows_are_sharded(ranks):
    layer, x = pooler(), torch.zeros((FIRST_ROWS, IN), dtype=BF16)
    gathers_from_the_shard(ranks, layer.weight)
    assert not LINEAR(None, layer, x).any()
    live = rows(FIRST_ROWS)
    ranks.own_weights.clear()
    assert torch.equal(LINEAR(None, layer, live), project(live, layer.weight))
    assert [w.shape for w in ranks.own_weights] == [(SHARD, IN)] and not ranks.gemms
