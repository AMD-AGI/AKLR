# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's replicated projections under TP8, computed once across the ranks.

vLLM gives every TP rank the whole 4096 x 8192 pooler and the same rows, so every rank computes the same
projection. Here rank r multiplies its own eighth of the weight's rows (the output columns r * 512 .. r * 512 + 511,
a view of vLLM's weight) and the TP group's all-gather along the columns hands every rank the whole projection: one
eighth of the weight read and of the multiply, and one collective more. The DSpark draft's fc (8192 x 40960, a
replicated linear on ROCm, once a step) is sharded the same way, and so is the 8192 x 4096 unpooler in a window of
rows: its input is the all-reduced output of the experts, the same on every rank.

A rank that sharded while another did not would wait in the collective, so every decision reads only what the ranks
have alike (the rows, the weight's shape, vLLM's release and its parallel configuration, whether a graph is being
captured) and a verdict they agree on. Two things keep ranks that hold different rows off the route:

- the configuration: where vLLM runs the MoE sequence-parallel, or (0.35.0) cuts a step's residual stream by token
  over the TP ranks, each rank's pooler and unpooler get that rank's own rows, and the MoE's projections stay whole
  (``rows_by_rank``, asked by the caller before ``sharded``);
- a check: a weight's first call of a row bucket runs both the sharded projection and the whole one (on rows of the
  check's own too where the call's are all zero, as in a capture's warm-up) and the ranks exchange whether theirs
  agreed. Where any rank's differed the bucket stays on the whole projection on every rank.

This is a route with no op behind it: it changes which GEMMs and which of vLLM's collectives run, not what they
compute, so it has no contract and no ``aklr validate``; it is checked against the whole projection at each
weight's first call and in its tests. Tested on vLLM 0.34.0 and 0.35.0 and left to the whole projection on any other
release.
``AKLR_DISABLE=muse_spark_tp_shard@1.0`` turns it off (the id names the route for that alone)."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import torch.distributed as dist

from aklr.core.platform import env
from aklr.plugins.vllm import hook

__all__ = ["LAST_ROWS", "ROUTE_ID", "SHARDED_ROWS", "SKINNY_ROWS", "rows_by_rank", "sharded"]

_LOGGER = logging.getLogger(__name__)
# what AKLR_DISABLE names the route by
ROUTE_ID = "muse_spark_tp_shard@1.0"
_TP_SIZE = 8
# (output columns, input columns) of a replicated projection -> the rows from which it is sharded (MI355X x8, vLLM
# 0.34.0). The pooler: below 72 rows the collective (5 to 6 us) costs more than the smaller multiply saves over the
# fastest whole kernel (measured at every multiple of 8 rows from 64 to 136 and up to 8192). The DSpark draft's fc:
# 640 MiB of weight whole, 80 MiB sharded; measured from 8 rows up.
SHARDED_ROWS = {(4096, 8192): 72, (8192, 40960): 8, (8192, 4096): 192}
# The last rows at which a projection of SHARDED_ROWS is sharded, where there are such. The pooler: the decode verify
# steps, up to 512 rows. A larger step is eager and carries a chunk of a prompt, and there the whole pooler keeps the
# prompt's rounding vLLM's: at one request at a time, the pooler's shard at the prompt's steps is the one route
# that changed which texts are generated. The unpooler (its input, the all-reduced output of the experts, is the
# same on every rank): from 192 to 416 rows its 1024 columns a rank through vLLM's own projection and the all-gather
# take 23.2 to 36.7 us against 25.5 to 39.2 for the whole unpooler as AKLR serves it (6 to 13% less at each of the
# 15 captured row counts measured); outside it under 5%.
LAST_ROWS = {(4096, 8192): 512, (8192, 4096): 416}
# The rows under SHARDED_ROWS' at which a projection is sharded all the same, its shard through vLLM's skinny GEMM
# (wvSplitKrc, the one AKLR's route on vLLM's dispatch replaced: that route hands the call to aiter, whose tuned
# kernel for the shard is its split-K one, 8.9 to 10.7 us). The pooler at 16, 24 and 32 rows: 6.5 to 6.6 us for the
# shard and 5.4 to 5.6 for the all-gather against 14.2, 15.4 and 15.7 for the whole projection; from 33 rows vLLM's
# dispatch does not take the shard.
SKINNY_ROWS = {(4096, 8192): range(16, 33)}
# vLLM's releases the route was run on: the all-gather's layout, vLLM's skinny dispatch and the functions the
# shard is handed to are that release's
_VERSIONS = ("0.34.0", "0.35.0", "0.36.0")
# the attribute of a weight that holds its verdicts: (the rows' bit length, whether the shard goes through the
# skinny GEMM) -> whether the ranks agreed, at the weight's first call of that bucket, that the sharded projection
# is the whole one. Kept on the weight, so that a model loaded again is checked again and nothing outlives it.
_VERDICTS = "_aklr_tp_shard_verdicts"
# the rows a first call's check compares at a time, in float64
_CHECK_ROWS = 512


def rows_by_rank(not_cut: bool = False) -> bool:
    """Whether vLLM may hand Muse Spark's MoE rows of this rank's own instead of the same rows on every rank:
    sequence-parallel MoE (``ParallelConfig.use_sequence_parallel_moe``), under which ``MuseSparkMoE.forward`` cuts
    the rows by rank before the router and the pooler and gathers them after the unpooler. vLLM 0.34.0 turns it on
    only together with data parallelism, and with either every forward of a MoE model carries ``dp_metadata``
    (``set_forward_context``): the route reads that, the same on every rank, so it also leaves data parallelism
    without sequence parallelism, which it was not run on, to the whole projection. Outside a forward it cannot
    tell, and says yes. So it does at a step vLLM 0.35.0 may cut by token (``_token_sharded``), unless vLLM told
    the caller that this step is not cut (``not_cut``: 0.35.0's pooling is handed the step's shard, or none)."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return True
    context = get_forward_context()
    return context.dp_metadata is not None or (not not_cut and _token_sharded(context))


def _token_sharded(context) -> bool:
    """Whether vLLM 0.35.0 may cut this step's residual stream by token over the TP ranks (``TokenShard`` in
    ``MuseSparkModel.forward``): it does at an eager step of VLLM_ROCM_MUSE_SP_MIN_TOKENS tokens and more (0 turns
    it off; a release without the switch has no such step) where its configuration allows, and then the MoE's
    pooler and unpooler get each rank's own rows. Read from what every rank has alike: the switch, whether a graph
    is being captured (vLLM never cuts there) and the step's tokens, the length of the forward context's padding
    mask (one entry a row of the step); a step whose mask is not set may be cut. An upper bound: vLLM cuts by the
    model's own threshold, which is the switch or 0, and not every step of that many tokens."""
    from vllm import envs

    first = getattr(envs, "VLLM_ROCM_MUSE_SP_MIN_TOKENS", 0)
    if not first or torch.cuda.is_current_stream_capturing():
        return False
    mask = getattr(context, "is_padding", None)
    return mask is None or mask.shape[0] >= first


def sharded(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias,
    gemm: Callable,
    whole: Callable,
    skinny: Callable | None = None,
) -> torch.Tensor | None:
    """``x @ weight.T`` as this rank's shard (``gemm(x, its rows of weight, None)``) and vLLM's TP all-gather, or None
    where every rank multiplies the whole weight. ``whole(x)`` is the whole projection as torch computes it
    (``F.linear``, no route of AKLR's or kernel of aiter's in it), which a first call is checked against. ``skinny``
    is vLLM's skinny GEMM (``wvSplitKrc(x, weight, cu_count, bias)``), which takes the shard at SKINNY_ROWS' rows.
    The caller answers for the rows being the same on every rank (``rows_by_rank``)."""
    shape = tuple(weight.shape)
    first_rows = SHARDED_ROWS.get(shape)
    if first_rows is None or ROUTE_ID in env.disabled_contracts():
        return None
    if bias is not None or x.dim() != 2:
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype:
        return None
    rows = x.shape[0]
    if rows > LAST_ROWS.get(shape, rows):
        return None
    through_skinny = rows < first_rows
    if through_skinny and rows not in SKINNY_ROWS.get(shape, ()):
        return None
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    if tp.world_size != _TP_SIZE:
        return None
    verdicts = getattr(weight, _VERDICTS, None)
    if verdicts is None:
        verdicts = {}
        setattr(weight, _VERDICTS, verdicts)
    key = (rows.bit_length(), through_skinny)
    verdict = verdicts.get(key)
    if verdict is None and hook.vllm_version() not in _VERSIONS:
        # the same on every rank; before anything of vLLM's that another release may not have is imported
        verdict = verdicts[key] = False
    if verdict is False:
        return None
    width = shape[0] // _TP_SIZE
    if through_skinny:
        gemm = _vllms_skinny_gemm(skinny, rows, width, shape[1])
        if gemm is None:
            return None
    shard = weight.narrow(0, tp.rank_in_group * width, width)
    if verdict:
        return _all_gather(tp, gemm(x, shard, None))
    if torch.cuda.is_current_stream_capturing():
        # the first call is checked against the whole projection, which a capture must not record
        _LOGGER.debug(
            "aklr Muse Spark: %d rows of the %d x %d projection first met inside a graph capture: whole",
            rows,
            *shape,
        )
        return None
    ours, theirs = _all_gather(tp, gemm(x, shard, None)), whole(x)
    ok = _agrees(ours, theirs)
    if ok and not theirs.any():
        # a capture's warm-up on buffers that hold nothing yet: zeros agree with anything
        probe = _probe(x)
        ok = _agrees(_all_gather(tp, gemm(probe, shard, None)), whole(probe))
    agreed = _all_ranks(ok, tp.cpu_group)
    verdicts[key] = agreed
    if not agreed:
        _LOGGER.warning(
            "aklr Muse Spark: the sharded %d x %d projection of %d rows differs from the whole one on some TP rank; "
            "these rows stay on the whole projection",
            *shape,
            rows,
        )
        return None
    _LOGGER.debug(
        "aklr Muse Spark: the %d x %d projection is sharded at %d rows (and the rows of its bucket)",
        *shape,
        rows,
    )
    return ours


def _vllms_skinny_gemm(skinny: Callable | None, rows: int, n: int, k: int) -> Callable | None:
    """``skinny`` for ``rows`` rows of a k-wide input and an n x k shard, where vLLM's own dispatch
    (rocm_unquantized_gemm_impl) picks its skinny GEMM for that shape; None where it would not."""
    if skinny is None:
        return None
    from vllm import envs
    from vllm.model_executor.layers.utils import num_compute_units, wvsplitkrc_dispatch
    from vllm.platforms.rocm import on_gfx950

    if not (envs.VLLM_ROCM_USE_SKINNY_GEMM and on_gfx950()):
        return None
    if not (10 <= rows <= 128 and k % 8 == 0 and k > 512 and n % 16 == 0):
        return None
    cu_count = num_compute_units()
    if not wvsplitkrc_dispatch(rows, k, n, cu_count)[1]:
        return None
    return lambda x, shard, bias: skinny(x.contiguous(), shard, cu_count, bias)


def _all_gather(tp, shard: torch.Tensor) -> torch.Tensor:
    """The ranks' shards side by side: aiter's all-gather where vLLM's TP communicator has it for the shard (it
    reads a captured graph's shard in place, where vLLM's TP all-gather stages it through a copy), else vLLM's."""
    comm = getattr(tp, "device_communicator", None)
    aiter = getattr(comm, "aiter_ar_comm", None)
    if (
        aiter is not None
        and getattr(comm, "use_aiter_tp_all_gather", False)
        and aiter.should_custom_ag(shard)
    ):
        out = aiter.custom_all_gather(shard, dim=-1)
        if out is not None:
            return out
    return tp.all_gather(shard, -1)


def _probe(x: torch.Tensor) -> torch.Tensor:
    """Rows of x's shape for a check x itself cannot make, the same on every rank: row i, column j holds
    ((7 i + j) mod 13 - 6) / 8."""
    period = torch.arange(13, device=x.device)[:, None] * 7
    columns = torch.arange(x.shape[1], device=x.device)[None, :]
    # the 13 rows it repeats, then each row's: no index of the whole shape (gigabytes at the draft's fc)
    return (((period + columns) % 13 - 6) / 8).to(x.dtype)[torch.arange(x.shape[0], device=x.device) % 13]


def _all_ranks(ok: bool, cpu_group) -> bool:
    """Whether every rank of ``cpu_group`` (None: this rank alone) passed ``ok``; every rank calls it at the same
    point."""
    if cpu_group is None:
        return ok
    flags = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(flags, ok, group=cpu_group)
    return all(flags)


def _agrees(ours: torch.Tensor, theirs: torch.Tensor) -> bool:
    """Whether ours is the whole projection within bf16 roundings: 2**-7 of each value plus 2**-5 of its row's rms
    (columns of another rank's rows, or a shard out of place, are off by whole values). Compared in float64, where
    the square of a finite bf16 value is finite, and only where both are finite everywhere: a value that is not
    agrees with nothing."""
    if ours.shape != theirs.shape:
        return False
    for start in range(0, ours.shape[0], _CHECK_ROWS):
        a = ours[start : start + _CHECK_ROWS].double()
        b = theirs[start : start + _CHECK_ROWS].double()
        if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
            return False
        rms = b.square().mean(-1, keepdim=True).sqrt()
        if not bool(((a - b).abs() <= 2.0**-7 * b.abs() + 2.0**-5 * rms).all()):
            return False
    return True
