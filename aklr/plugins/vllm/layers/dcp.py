# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DCP group's all-gathers along dim 1 under vLLM's MLA decode context parallelism, handed to the TP group where
the two groups have the same ranks: the query gather (``MLADCPManager._gather_query``, [rows, heads, dim]) and, on
vLLM 0.35's ROCm path, the DSA indexer's merge of every rank's top-k candidates (``_merge_dcp_topk_global``, int64
[rows, topk]).

vLLM gives aiter's all-gather to the group named "tp" alone (``CudaCommunicator``: its ``aiter_ar_comm`` and
``use_aiter_tp_all_gather``), so the DCP group's ``all_gather`` runs on RCCL through torch.distributed. With the TP
group's ranks, the same gather is one the TP group can do: the route asks vLLM's TP group for it
(``GroupCoordinator.all_gather``, which on ROCm is ``CudaCommunicator._maybe_aiter_all_gather``), the same bytes in
the same order; a dtype vLLM's gather does not hand aiter (an fp8 query, int64 candidates) goes as bf16 words of its
bytes. Inside a CUDA graph capture as outside one, that is the path vLLM's own TP all-gathers take.

A gather past what aiter's custom all-gather takes at once (a prefill step's query, about 90 MB a rank at 6K
tokens), which vLLM's gather runs on RCCL along dim 0 and then copies into dim 1's order (on Kimi-K3.1's c48 mixed
step 1.7 ms and 0.6 ms a layer), goes outside a capture in chunks of rows aiter takes, each written by its last-dim
gather (``all_gather_unreg``) into those rows of one output: dim 1's order, no copy.

The first eager call (on vLLM 0.35 the warm-up in front of a graph capture: its profile run skips the attention) is
compared byte for byte with the DCP group's own gather, one verdict for all ranks; a difference turns the route off.
``AKLR_DISABLE=vllm_dcp_query_gather@1.0`` turns it off too (the route has no contract: the id names it for that
alone). Run on vLLM 0.34.0's image (aiter 0.1.28.post1) and 0.35.0's (aiter 1bba3f6f), MI355X, TP8 with DCP8."""

from __future__ import annotations

import functools
import logging

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route

__all__: list[str] = []
_LOGGER = logging.getLogger(__name__)
# what AKLR_DISABLE names the route by
ROUTE_ID = "vllm_dcp_query_gather@1.0"
# empty until the first eager call compares the TP group's gather with the DCP group's own byte for byte; then
# whether every rank found them equal (one decision for the group: a gather needs every rank on one path)
_CHECKED: list[bool] = []


@functools.cache
def _enabled() -> bool:
    """Whether AKLR_DISABLE leaves the route on, read once."""
    return ROUTE_ID not in env.disabled_contracts()


@vllm_route(
    "vllm.v1.attention.ops.dcp.MLADCPManager._gather_query",
    "vllm.distributed.parallel_state.GroupCoordinator.all_gather",
    versions=("0.34.0", "0.35.0", "0.36.0", "0.32.1rc1.dev276"),
)
def _dcp_query_all_gather(self, input_, dim=-1):
    from vllm.distributed.parallel_state import get_dcp_group, get_tp_group

    if not _enabled():
        return FallbackReason.DISABLED
    if _CHECKED and not _CHECKED[0]:
        return FallbackReason.INACCURATE
    if dim != 1 or input_.dim() not in (2, 3) or self.world_size == 1 or self is not get_dcp_group():
        return FallbackReason.OUT_OF_CONTRACT
    tp = get_tp_group()
    # the TP group's gather is aiter's only where vLLM turned it on for that group: elsewhere it is the RCCL gather
    # the DCP group runs already
    if (
        tp is self
        or list(tp.ranks) != list(self.ranks)
        or not getattr(tp.device_communicator, "use_aiter_tp_all_gather", False)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    x = input_.contiguous()
    # vLLM's TP gather hands aiter 16- and 32-bit floats: another dtype (an fp8 query under the a8w8 MLA decode, the
    # DSA indexer's int64 candidates) goes as bf16 words of its bytes, the same bytes
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        if x.shape[-1] * x.element_size() % 2:
            return FallbackReason.OUT_OF_CONTRACT
        x = x.view(torch.bfloat16)
    capturing = torch.cuda.is_current_stream_capturing()
    out = None if capturing else _in_row_chunks(tp, x)
    if out is None:
        out = tp.all_gather(x, 1)
    # rank r's rows are block r along dim 1 (a query's heads, the candidates' last dim), as the DCP group's own
    # gather lays them out
    if out.dtype != x.dtype or tuple(out.shape) != (x.shape[0], self.world_size * x.shape[1], *x.shape[2:]):
        _LOGGER.warning(
            "aklr dcp query all-gather: the TP group's gather returned %s %s for %s; the route stays with vLLM",
            out.dtype,
            tuple(out.shape),
            tuple(x.shape),
        )
        return FallbackReason.OUT_OF_CONTRACT
    out = out.contiguous().view(input_.dtype)
    if not _CHECKED and not capturing:
        ref = self.device_communicator.all_gather(input_, dim)  # the DCP group's own path, once, eagerly
        same = torch.equal(ref.contiguous().view(torch.uint8), out.view(torch.uint8))
        flag = torch.tensor([1 if same else 0], device=input_.device, dtype=torch.int32)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=self.device_group)
        _CHECKED.append(bool(flag.item()))
        _LOGGER.warning(
            "aklr dcp query all-gather: the TP group's gather vs the DCP group's %s (%s)",
            "equal" if _CHECKED[0] else "DIFFER",
            tuple(input_.shape),
        )
        if not _CHECKED[0]:
            return ref
    return out


def _in_row_chunks(tp, x: torch.Tensor) -> torch.Tensor | None:
    """``x``'s gather along dim 1 where it is past what aiter's custom all-gather takes at once (vLLM's TP gather
    would run it on RCCL along dim 0, then copy the result into dim 1's order): chunks of rows it takes, each
    written by aiter's own last-dim gather into those rows of one output, already in the DCP group's order. None
    where aiter's gather is not the TP group's, takes ``x`` whole (vLLM's own call is the same then), or takes no
    row of it, and where a row is not whole 16-byte packs (aiter's last-dim gather counts a row in them, rounding
    down)."""
    comm = getattr(tp.device_communicator, "aiter_ar_comm", None)
    rows = x.view(x.shape[0], -1)
    if comm is None or rows.shape[1] * rows.element_size() % 16 or comm.should_custom_ag(rows):
        return None
    chunk = rows.shape[0]
    while chunk > 1 and not comm.should_custom_ag(rows[:chunk]):
        chunk //= 2
    if not comm.should_custom_ag(rows[:chunk]):
        return None
    out = torch.empty((rows.shape[0], tp.world_size * rows.shape[1]), dtype=x.dtype, device=x.device)
    # aiter's own gather (vLLM's wrapper of it allocates the output itself)
    gather = comm.aiter_ca.all_gather_unreg
    for first in range(0, rows.shape[0], chunk):
        gather(rows[first : first + chunk], out=out[first : first + chunk], dim=-1)
    return out.view(x.shape[0], tp.world_size * x.shape[1], *x.shape[2:])
