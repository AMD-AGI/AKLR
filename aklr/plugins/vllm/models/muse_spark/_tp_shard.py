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
have alike (the rows, the weight's shape, whether a graph is being captured) and a verdict they agree on: a
layer's first call of a row bucket runs both the sharded projection and vLLM's own (on rows of the check's own
too where the call's are all zero, as in a capture's warm-up) and the ranks exchange whether theirs agreed. Where
any rank's differed (the ranks do not hold the same rows, as under sequence parallelism, or the collective is not
one over the output columns) the bucket stays on the whole projection on every rank.

This is a route with no op behind it: it changes which GEMMs and which of vLLM's collectives run, not what they
compute, so it has no contract and no ``aklr validate``; it is checked against vLLM's own projection at each
layer's first call and in its tests. ``AKLR_MUSE_TP_SHARD=0`` turns it off."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

import torch
import torch.distributed as dist

__all__ = ["ENV_TP_SHARD", "LAST_ROWS", "SHARDED_ROWS", "SKINNY_ROWS", "sharded"]

_LOGGER = logging.getLogger(__name__)
ENV_TP_SHARD = "AKLR_MUSE_TP_SHARD"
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
# (the weight's id, the rows' bit length) -> whether the ranks agreed, at that layer's first call of the bucket, that
# the sharded projection is vLLM's; absent until that call
_VERDICTS: dict[tuple[int, int], bool] = {}


def sharded(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias,
    gemm: Callable,
    own: Callable,
    skinny: Callable | None = None,
) -> torch.Tensor | None:
    """``x @ weight.T`` as this rank's shard (``gemm(x, its rows of weight, None)``) and vLLM's TP all-gather, or None
    where every rank multiplies the whole weight; ``own(x)`` is vLLM's own projection, which a first call is checked
    against. ``skinny`` is vLLM's skinny GEMM (``wvSplitKrc(x, weight, cu_count, bias)``), which takes the shard at
    SKINNY_ROWS' rows."""
    first_rows = SHARDED_ROWS.get(tuple(weight.shape))
    if first_rows is None or not _switched_on():
        return None
    if bias is not None or x.dim() != 2:
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype:
        return None
    if x.shape[0] > LAST_ROWS.get(tuple(weight.shape), x.shape[0]):
        return None
    if x.shape[0] < first_rows:
        if x.shape[0] not in SKINNY_ROWS.get(tuple(weight.shape), ()):
            return None
        gemm = _vllms_skinny_gemm(skinny, x.shape[0], weight.shape[0] // _TP_SIZE, weight.shape[1])
        if gemm is None:
            return None
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    if tp.world_size != _TP_SIZE:
        return None
    key = (id(weight), x.shape[0].bit_length())
    verdict = _VERDICTS.get(key)
    if verdict is False:
        return None
    width = weight.shape[0] // _TP_SIZE
    shard = weight.narrow(0, tp.rank_in_group * width, width)
    if verdict:
        return _all_gather(tp, gemm(x, shard, None))
    if torch.cuda.is_current_stream_capturing():
        # the first call is checked against vLLM's, which a capture must not record
        _LOGGER.debug(
            "aklr Muse Spark: %d rows of the %d x %d projection first met inside a graph capture: whole",
            x.shape[0],
            *weight.shape,
        )
        return None
    ours, theirs = _all_gather(tp, gemm(x, shard, None)), own(x)
    ok = _agrees(ours, theirs)
    if ok and not theirs.any():
        # a capture's warm-up on buffers that hold nothing yet: zeros agree with anything
        probe = _probe(x)
        ok = _agrees(_all_gather(tp, gemm(probe, shard, None)), own(probe))
    agreed = _all_ranks(ok, tp.cpu_group)
    _VERDICTS[key] = agreed
    if not agreed:
        _LOGGER.warning(
            "aklr Muse Spark: the sharded %d x %d projection of %d rows differs from vLLM's on some TP rank; these "
            "rows stay on the whole projection",
            *weight.shape,
            x.shape[0],
        )
        return theirs
    _LOGGER.debug(
        "aklr Muse Spark: the %d x %d projection is sharded at %d rows (and the rows of its bucket)",
        *weight.shape,
        x.shape[0],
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


def _switched_on() -> bool:
    """The switch's value, checked against the two it documents: a typo must not read as on or off."""
    value = os.environ.get(ENV_TP_SHARD) or "1"
    if value not in ("0", "1"):
        raise ValueError(f"{ENV_TP_SHARD}={value!r}: expected '0' or '1'")
    return value == "1"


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
    """Whether ours is vLLM's within bf16 roundings: 2**-7 of each value plus 2**-5 of its row's rms (columns of
    another rank's rows, or a shard out of place, are off by whole values)."""
    if ours.shape != theirs.shape:
        return False
    ours, theirs = ours.float(), theirs.float()
    rms = theirs.square().mean(-1, keepdim=True).sqrt()
    bound = 2.0**-7 * theirs.abs() + 2.0**-5 * rms
    return bool(((ours - theirs).abs() <= bound).all())
