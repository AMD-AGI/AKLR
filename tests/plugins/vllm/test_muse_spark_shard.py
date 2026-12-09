# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's pooler on vLLM under TP8 (CPU): every rank holds the whole weight and the same rows, so from the row
count SHARDED_ROWS states for the weight's shape each rank multiplies its own eighth of the output columns and
vLLM's TP all-gather hands every rank the whole projection; below it, for any other shape, and wherever the ranks do
not agree with vLLM's own projection, every rank multiplies the whole weight as before.

The route keeps a weight's first-call verdict of a row bucket on the weight itself: every test here has a weight of
its own."""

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


def project(a, b, bias=None):
    """A stand-in for a GEMM that keeps what the route relies on: output column j is made of the weight's row j
    alone (out[i, j] = a[i, 0] * b[j, 0])."""
    return (a.reshape(-1, a.shape[-1])[:, :1].float() * b[:, 0].float()[None, :]).to(a.dtype)


def pooler(dtype=BF16, out=OUT, width=IN):
    """A pooler of its own: row j of the weight holds (j + 1) / out, so a column tells which row made it."""
    column = torch.arange(1, out + 1, dtype=torch.float32)[:, None] / out
    return SimpleNamespace(weight=column.expand(out, width).to(dtype).contiguous())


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
    too: ``skinny`` keeps the weight and the compute units of each call, ``fits`` is what vLLM's dispatch says of a
    shape (``asked`` keeps the shapes), ``skinny_on`` vLLM's own switch. The installed vLLM is ``version``; the
    call is inside a forward (``forward``) whose context carries ``dp_metadata`` (None: no data parallelism and no
    sequence-parallel MoE) and ``is_padding``, the step's padding mask (``padding``: None where the forward does not
    set it). ``envs`` holds vLLM's environment switches the route reads besides the skinny GEMM's."""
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
        version="0.34.0",
        forward=True,
        dp_metadata=None,
        padding=None,
        envs={},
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
    forward_context = types.ModuleType("vllm.forward_context")
    forward_context.is_forward_context_available = lambda: tp.forward
    forward_context.get_forward_context = lambda: SimpleNamespace(
        dp_metadata=tp.dp_metadata, is_padding=tp.padding
    )
    monkeypatch.setitem(sys.modules, "vllm.forward_context", forward_context)
    monkeypatch.setattr(hook, "vllm_version", lambda: tp.version)
    envs, utils, rocm = (
        types.ModuleType(name)
        for name in ("vllm.envs", "vllm.model_executor.layers.utils", "vllm.platforms.rocm")
    )

    def switch(name):
        switches = {"VLLM_ROCM_USE_SKINNY_GEMM": tp.skinny_on, **tp.envs}
        if name not in switches:
            raise AttributeError(name)
        return switches[name]

    envs.__getattr__ = switch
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


def test_aklr_disable_keeps_the_skinny_row_counts_on_the_whole_weight_too(ranks, monkeypatch):
    monkeypatch.setenv("AKLR_DISABLE", "muse_spark_tp_shard@1.0")
    env.reset_cache("AKLR_DISABLE")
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


def test_where_the_gathered_projection_is_not_the_whole_one_the_bucket_stays_on_the_whole_projection(ranks):
    """The other ranks' columns are not this rank's whole projection's (they hold other rows, or the collective is
    not one over the output columns): the call multiplies the whole weight and so do later calls of the bucket."""
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(2 * x, layer.weight)
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert [b is layer.weight for b in ranks.gemms] == [True]
    ranks.gemms.clear(), ranks.own_weights.clear(), ranks.shards.clear()
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert whole_weights(ranks) and not ranks.shards and not ranks.own_weights


@pytest.mark.parametrize("layer_of", ["pooler", "unpooler"])
def test_under_sequence_parallel_moe_every_rank_multiplies_the_whole_weight(ranks, layer_of):
    """vLLM's sequence-parallel MoE cuts the rows by rank before the pooler and gathers them after the unpooler,
    and vLLM warms a step up on rows that are zero or alike: a first call there would pass the check on every rank,
    and the bucket would then gather columns each rank made from its own rows. The route reads the configuration
    instead (a forward under data parallelism or sequence-parallel MoE carries dp_metadata) and runs no check."""
    layer = pooler() if layer_of == "pooler" else unpooler()
    width = layer.weight.shape[1]
    ranks.dp_metadata = object()
    warm_up = torch.zeros((FIRST_ROWS, width), dtype=BF16)
    gathers_from_the_shard(ranks, layer.weight)  # rows of the check's own would agree
    assert not LINEAR(None, layer, warm_up).any()
    live = rows(FIRST_ROWS, width=width)
    assert torch.equal(LINEAR(None, layer, live), project(live, layer.weight))
    assert [b is layer.weight for b in ranks.gemms] == [True, True]
    assert not ranks.shards and not ranks.own
    # the same weight where the rows are the same on every rank: checked then, and sharded
    ranks.dp_metadata = None
    assert torch.equal(LINEAR(None, layer, live), project(live, layer.weight))
    assert (
        ranks.shards
        and [w is layer.weight for w in ranks.own_weights].count(True) == 1
        and len(ranks.gemms) == 2
    )


@pytest.mark.parametrize(
    ("step_tokens", "is_sharded"),
    [(FIRST_ROWS * TP - 1, True), (FIRST_ROWS * TP, False), (None, False)],
    ids=["below_the_token_shard", "a_token_sharded_step", "no_padding_mask"],
)
def test_on_a_step_vllm_cuts_by_token_every_rank_multiplies_the_whole_weight(ranks, step_tokens, is_sharded):
    """vLLM 0.35.0 cuts Muse Spark's residual stream by token over the TP ranks at an eager step of
    VLLM_ROCM_MUSE_SP_MIN_TOKENS tokens and more (``TokenShard``): the pooler and the unpooler then get this rank's
    own rows, as many on every rank. The route reads the switch and the step's tokens (its padding mask, one entry
    a row of the step); a step whose tokens it cannot read may be cut, and stays on the whole weight too."""
    ranks.version = "0.35.0"
    ranks.envs = {"VLLM_ROCM_MUSE_SP_MIN_TOKENS": FIRST_ROWS * TP}
    ranks.padding = None if step_tokens is None else torch.zeros(step_tokens, dtype=torch.bool)
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(x, layer.weight)
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert bool(ranks.shards) is is_sharded


def test_outside_a_forward_every_rank_multiplies_the_whole_weight(ranks):
    """With no forward context the route cannot tell how vLLM hands out the rows."""
    ranks.forward = False
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(x, layer.weight)
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert [b is layer.weight for b in ranks.gemms] == [True] and not ranks.shards and not ranks.own


def huge(layer):
    """The layer's weight with 2**68 in every row: a whole projection that is finite in bf16 and whose square is
    not in float32."""
    layer.weight = torch.full_like(layer.weight, 2.0**68)
    return layer


@pytest.mark.parametrize("others", ["zeros", "doubled"])
def test_a_check_on_values_whose_square_overflows_float32_still_tells_a_wrong_projection(ranks, others):
    """In float32 the row's rms of such values is infinite and so is the tolerance: zeros, or the projection
    doubled, in the other ranks' columns would pass and the bucket would be sharded unchecked."""
    layer, x = huge(pooler()), torch.ones((FIRST_ROWS, IN), dtype=BF16)
    whole = project(x, layer.weight)
    assert bool(torch.isfinite(whole).all()) and not bool(torch.isfinite(whole.float().square()).all())
    ranks.others = torch.zeros_like(whole) if others == "zeros" else 2 * whole
    assert torch.equal(LINEAR(None, layer, x), whole)
    ranks.shards.clear(), ranks.gemms.clear()
    assert torch.equal(LINEAR(None, layer, x), whole)
    assert [b is layer.weight for b in ranks.gemms] == [True] and not ranks.shards


def test_a_check_on_such_values_passes_the_right_projection(ranks):
    layer, x = huge(pooler()), torch.ones((FIRST_ROWS, IN), dtype=BF16)
    ranks.others = project(x, layer.weight)
    assert torch.equal(LINEAR(None, layer, x), ranks.others)
    ranks.shards.clear()
    assert torch.equal(LINEAR(None, layer, x), ranks.others)
    assert ranks.shards and not ranks.gemms


@pytest.mark.parametrize("side", ["the whole projection", "the gathered one"])
@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_a_value_that_is_not_finite_on_either_side_agrees_with_nothing(ranks, side, value):
    """An infinite value of the whole projection would make its row's tolerance infinite and any finite value in
    its place pass; the bucket stays whole instead."""
    layer, x = pooler(), rows(FIRST_ROWS)
    whole = project(x, layer.weight)
    ranks.others = whole.clone()
    column = OUT - 1  # another rank's
    if side == "the whole projection":
        layer.weight[column] = value
        ranks.others[:, column] = 1.0
    else:
        ranks.others[:, column] = value
    LINEAR(None, layer, x)
    ranks.shards.clear(), ranks.gemms.clear()
    LINEAR(None, layer, x)
    assert [b is layer.weight for b in ranks.gemms] == [True] and not ranks.shards


def a_group_whose_ranks_found(tp, monkeypatch, flags):
    """vLLM's TP group with a CPU group, over which the ranks exchange what each found (``flags``, by rank; this
    rank's own is put in its place). ``exchanged`` keeps what this rank sent."""
    tp.cpu_group, tp.exchanged = object(), []

    def all_gather_object(out, local, group=None):
        assert group is tp.cpu_group and len(out) == TP
        tp.exchanged.append(local)
        out[:] = flags
        out[tp.rank_in_group] = local

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: TP)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)


def test_where_another_rank_found_a_difference_this_rank_stays_on_the_whole_projection_too(
    ranks, monkeypatch
):
    """A gather needs every rank on one path: this rank's own check passed, rank 5's did not."""
    a_group_whose_ranks_found(ranks, monkeypatch, [True] * 5 + [False] + [True] * 2)
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(x, layer.weight)
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert ranks.exchanged == [True] and [b is layer.weight for b in ranks.gemms] == [True]
    ranks.shards.clear(), ranks.gemms.clear()
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert (
        ranks.exchanged == [True] and [b is layer.weight for b in ranks.gemms] == [True] and not ranks.shards
    )


def test_where_every_rank_agreed_the_bucket_is_sharded(ranks, monkeypatch):
    a_group_whose_ranks_found(ranks, monkeypatch, [True] * TP)
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(x, layer.weight)
    assert torch.equal(LINEAR(None, layer, x), ranks.others)
    ranks.shards.clear()
    assert torch.equal(LINEAR(None, layer, x), ranks.others)
    assert ranks.exchanged == [True] and ranks.shards and not ranks.gemms


def test_this_ranks_own_difference_is_what_it_tells_the_others(ranks, monkeypatch):
    a_group_whose_ranks_found(ranks, monkeypatch, [True] * TP)
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(2 * x, layer.weight)
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert ranks.exchanged == [False] and [b is layer.weight for b in ranks.gemms] == [True]


def test_a_weight_at_the_address_of_one_that_is_gone_is_checked_anew(ranks, monkeypatch):
    """A model loaded again in the process can put a weight where an old one was (the same ``id``). The verdicts
    are kept on the weight, not by its address: the old weight's (the bucket stays whole) is not the new one's."""
    monkeypatch.setattr(sys.modules[api.sharded.__module__], "id", lambda weight: 7, raising=False)
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(2 * x, layer.weight)
    LINEAR(None, layer, x)
    again = pooler()
    ranks.others = project(x, again.weight)
    ranks.shards.clear(), ranks.own_weights.clear()
    assert torch.equal(LINEAR(None, again, x), ranks.others)
    assert ranks.shards and [w is again.weight for w in ranks.own_weights].count(True) == 1


@pytest.mark.parametrize("version", ["0.33.0", "0.33.0rc1.dev910", "0.36.0"])
@pytest.mark.parametrize("n", [FIRST_ROWS, SKINNY_ROWS[0]])
def test_on_a_vllm_the_route_was_not_run_on_every_rank_multiplies_the_whole_weight(
    ranks, monkeypatch, version, n
):
    """The pooler's route is hooked on vLLM 0.33 too; the shard was run on 0.34.0 and 0.35.0 alone, and what it reads of
    vLLM's skinny dispatch need not exist elsewhere."""
    ranks.version = version
    monkeypatch.delattr(sys.modules["vllm.model_executor.layers.utils"], "wvsplitkrc_dispatch")
    layer, x = pooler(), rows(n)
    ranks.others = project(x, layer.weight)
    for _ in range(2):
        assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert [b is layer.weight for b in ranks.gemms] == [True, True]
    assert not ranks.shards and not ranks.own and not ranks.skinny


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


def test_aklr_disable_keeps_every_rank_on_the_whole_weight(ranks, monkeypatch):
    monkeypatch.setenv("AKLR_DISABLE", "muse_spark_tp_shard@1.0,vllm_dcp_query_gather@1.0")
    env.reset_cache("AKLR_DISABLE")
    layer, x = pooler(), rows(FIRST_ROWS)
    assert torch.equal(LINEAR(None, layer, x), project(x, layer.weight))
    assert whole_weights(ranks) and not ranks.shards and not ranks.own


def test_another_routes_id_in_aklr_disable_leaves_the_shard_on(ranks, monkeypatch):
    monkeypatch.setenv("AKLR_DISABLE", "vllm_dcp_query_gather@1.0")
    env.reset_cache("AKLR_DISABLE")
    a_group_whose_ranks_found(ranks, monkeypatch, [True] * TP)
    layer, x = pooler(), rows(FIRST_ROWS)
    ranks.others = project(x, layer.weight)
    assert torch.equal(LINEAR(None, layer, x), ranks.others)
    assert ranks.exchanged == [True] and ranks.shards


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
