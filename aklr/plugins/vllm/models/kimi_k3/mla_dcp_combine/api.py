# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_vllm_dcp_combine's api, and its route around vLLM 0.35.0's ``dcp_a2a_lse_reduce``.

vLLM's MLA attention merges a decode step's partials over the DCP group in ``dcp_a2a_v_up_proj_lse_reduce``: at 8
rows and more on the value rows its W_UV projection made of every head, below 8 on the latent before it projects
this rank's heads (and the Kimi-K3 MLA front's ``_Merge``, which makes that call itself to leave the projection to
its op). Both call the module's ``dcp_a2a_lse_reduce``, which the route replaces: a call the op takes is its one
launch (the pack, the RCCL all-to-all and the merge vLLM runs), written into vLLM's ``out`` where it passes one;
any other is vLLM's. The op serves inside graph captures only, where vLLM records its decode steps: FlyDSL 0.5
traces a jit launch at every call (some 70 ms for this one on vLLM's stack, 0.5.3), which a graph pays once at its
capture and an eager step at every layer, so an eager step's merge (a prefill's step with decodes in it) is vLLM's.

The op's kernel waits inside itself on every other rank of the group, so every rank must take the same verdict: each
one's comes from the call's shapes, the group and the dispatch table, alike on every rank, and from this module's
state, which only collective steps change. The first eager call a head width (128 or 512) reaches with the op
serving it sets the width up, on every rank at once: its kernel runtime (peer buffer, epoch), a check of the launch
against vLLM's own merge on seeded partials, LSE and masks, and a call at each row count the op's committed schemas
serve at that width, which warms those Points for the graph captures (vLLM makes no eager call at a capture's rows).
A check out of its bound leaves the width vLLM's on every rank. Inside a graph capture a width not set up is vLLM's.
The ranks put their partials in each other's memory over HIP IPC, so a group whose ranks are not all on one host
leaves the width vLLM's at its set-up, and so does a rank whose device has fewer CUs than the launch's workgroups
(a partitioned GPU): they poll each other's puts, on every rank, so all of them must be resident at once, one a CU
(the launch runs alone on vLLM's stream). A step run as micro-batches (dual-batch overlap: two merges may be in flight
at once, the kernel's mailbox serves one) is vLLM's. Over the group's CPU group the ranks agree on the row counts the
set-up serves, and, at each call in a graph capture, on the dispatcher's verdict before any launch: a rank that
declines makes every rank's merge vLLM's. A width's verdict at its set-up (a decline too) is kept for the process.
``AKLR_DISABLE=kimi_k3_vllm_dcp_combine@1.0`` hands every call to vLLM."""

from __future__ import annotations

import functools
import json
import logging
import socket

import torch
import torch.distributed as dist

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.mla_dcp_combine.contract import KIMI_K3_VLLM_DCP_COMBINE

__all__ = ["forget", "kimi_k3_vllm_dcp_combine"]

_LOGGER = logging.getLogger(__name__)
_SAID: set[str] = set()
# by (heads, head width, base_e), once its first eager call is past: None where the op takes it (set up on every
# rank), else why not
_WIDTHS: dict[tuple, FallbackReason | None] = {}
_HEAD_DIMS = (128, 512)
# the launch's workgroups (its kernel's grid): each waits on puts others make, so a device holds them all at once
_WORKGROUPS = 256
# the worst head's relative L2 distance to vLLM's merge at the check: both round a float32 merge to bf16 once
_CHECK_REL = 0.01
_CHECK_SEED = 3301  # plus the rank
# the check's sequences: rows of a request (a verify of 4 draft tokens), and the rows past the last one (padding)
_CHECK_ROWS_A_SEQ, _CHECK_PAD = 5, 2


@api(KIMI_K3_VLLM_DCP_COMBINE)
def kimi_k3_vllm_dcp_combine(
    partials,
    lse,
    seq_lens,
    query_start_loc,
    tp_size=8,
    base_e=True,
    out=None,
    storage="row_major",
): ...


def _say(message: str, once: str | None = None) -> None:
    """``message`` on rank 0 (every rank takes the same verdicts), once a process for a key ``once``."""
    if once is not None:
        if once in _SAID:
            return
        _SAID.add(once)
    if not dist.is_initialized() or dist.get_rank() == 0:
        _LOGGER.warning("aklr DCP combine %s", message)


def forget() -> None:
    """Forget each head width's verdict and the lines logged: the next call sets its width up again, as in a new
    process. For tests, never under a running model."""
    _WIDTHS.clear()
    _SAID.clear()


def _declines(cp_attn_out, lse, cp_group, return_lse, seq_lens, query_start_loc, out) -> str | None:
    """Why the call is not the op's to take, from what is alike on every rank; None if it may be."""
    if return_lse:
        return "the caller wants the merged LSE"
    if not dist.is_initialized() or dist.get_world_size() != cp_group.world_size or cp_group.world_size == 1:
        return "the DCP group is not torch.distributed's default group"
    if list(cp_group.ranks) != list(range(cp_group.world_size)):
        return "the DCP group's ranks are not the default group's in order"
    if (
        cp_attn_out.dim() != 3
        or cp_attn_out.dtype != torch.bfloat16
        or cp_attn_out.shape[2] not in _HEAD_DIMS
    ):
        return f"partials {tuple(cp_attn_out.shape)} {cp_attn_out.dtype}, not [rows, heads, 128 or 512] bf16"
    rows, heads, width = cp_attn_out.shape
    if lse.dtype != torch.float32 or tuple(lse.shape[:2]) != (rows, heads) or lse.numel() != rows * heads:
        return f"lse {tuple(lse.shape)} {lse.dtype}, not [rows, heads] float32"
    if seq_lens is None or query_start_loc is None:
        return "no seq_lens and query_start_loc (vLLM's empty-shard mask)"
    if (
        seq_lens.dtype != torch.int32
        or query_start_loc.dtype != torch.int32
        or seq_lens.dim() != 1
        or tuple(query_start_loc.shape) != (seq_lens.shape[0] + 1,)
    ):
        return "seq_lens and query_start_loc are not int32 [n] and [n + 1]"
    if out is not None and (
        out.dtype != torch.bfloat16
        or tuple(out.shape) != (rows, heads // cp_group.world_size, width)
        or not out.is_contiguous()
    ):
        return f"out {tuple(out.shape)} {out.dtype} is not this rank's heads of the merge, dense"
    if _micro_batched():
        return "the step runs as micro-batches: two merges may be in flight at once"
    return None


def _micro_batched() -> bool:
    """Whether the step runs as micro-batches (dual-batch overlap or vLLM's ubatching), as on every rank."""
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available
    except ImportError:
        return False
    return is_forward_context_available() and get_forward_context().ubatch_slices is not None


def _agreed(local: FallbackReason | None, cp_group) -> FallbackReason | None:
    """The group's verdict, every rank at the same point: None where every rank's is None, else the first rank's,
    in rank order, that is not. Over the group's CPU group (no launch). Collective."""
    reasons = [None] * cp_group.world_size
    dist.all_gather_object(reasons, None if local is None else local.value, group=cp_group.cpu_group)
    return next((FallbackReason(r) for r in reasons if r is not None), None)


def _call(partials, lse, seq_lens, query_start_loc, base_e, out) -> dict:
    """The op's arguments for a merge of ``partials`` and ``lse`` (an LSE of a trailing dim of 1 as its view)."""
    rows, heads, width = partials.shape
    return {
        "partials": partials,
        "lse": lse.squeeze(-1) if lse.dim() == 3 else lse,
        "seq_lens": seq_lens,
        "query_start_loc": query_start_loc,
        "tp_size": dist.get_world_size(),
        "base_e": bool(base_e),
        "out": partials.new_empty(rows, heads // dist.get_world_size(), width) if out is None else out,
        # vLLM's LSE is the first heads' rows of its decode's buffer; a dense tensor's strides are strided rows' too
        "storage": "strided_rows",
    }


@vllm_route(
    "vllm.v1.attention.ops.dcp.dcp_a2a_v_up_proj_lse_reduce",
    "vllm.v1.attention.ops.dcp.dcp_a2a_lse_reduce",
    versions=("0.35.0",),
)
def _dcp_a2a_lse_reduce(
    cp_attn_out,
    cp_attn_lse,
    cp_group,
    ctx=None,
    return_lse=False,
    is_lse_base_on_e=True,
    seq_lens=None,
    query_start_loc=None,
    out=None,
):
    """The merge as kimi_k3_vllm_dcp_combine's launch, into ``out`` where vLLM passes one; else vLLM's."""
    why = _declines(cp_attn_out, cp_attn_lse, cp_group, return_lse, seq_lens, query_start_loc, out)
    if why is not None:
        _say(f"declines: {why}", once=why)
        return FallbackReason.OUT_OF_CONTRACT
    width = cp_attn_out.shape[2]
    key = (cp_attn_out.shape[1], width, bool(is_lse_base_on_e))
    if key not in _WIDTHS:
        if torch.cuda.is_current_stream_capturing():
            _say(
                f"declines {width}-value merges in a graph capture: set up at an eager call first",
                once=f"c{width}",
            )
            return FallbackReason.NOT_WARMED
        call = _call(cp_attn_out, cp_attn_lse, seq_lens, query_start_loc, is_lse_base_on_e, out)
        _WIDTHS[key] = _set_up(call, cp_group)
    if _WIDTHS[key] is not None:
        return _WIDTHS[key]
    if not torch.cuda.is_current_stream_capturing():
        _say("serves graph captures only: an eager step's merge is vLLM's", once="eager")
        return FallbackReason.OUT_OF_CONTRACT
    # the op's arguments (out allocated where vLLM passes none) only for a call that may launch
    call = _call(cp_attn_out, cp_attn_lse, seq_lens, query_start_loc, is_lse_base_on_e, out)
    # a launch waits on every rank's: every rank's dispatcher must serve this call, or none launches
    agreed = _agreed(kimi_k3_vllm_dcp_combine.fallback_reason(**call), cp_group)
    if agreed is not None:
        _say(
            f"declines {cp_attn_out.shape[0]} rows of {width} values: {agreed.value}",
            once=f"{width} {agreed}",
        )
        return agreed
    return _served(call)


@functools.cache
def _committed_rows(heads: int, width: int) -> tuple[int, ...]:
    """The rows the op's committed schemas have workloads at, for ``heads`` heads of ``width`` values."""
    rows = set()
    for path in committed_schema_paths(op_dir(KIMI_K3_VLLM_DCP_COMBINE.op_package)):
        data = json.loads(path.read_text())
        axes = data["axes"]
        if data["contract_id"] == KIMI_K3_VLLM_DCP_COMBINE.contract_id and (
            axes["heads"]["value"],
            axes["head_dim"]["value"],
        ) == (heads, width):
            rows.update(w["axes"]["n_tokens"] for w in data["workloads"])
    return tuple(sorted(rows))


def _scratch(call: dict, rows: int, gen=None) -> dict:
    """A call like ``call`` at ``rows`` rows on fresh tensors: seeded with ``gen`` (requests of 5 rows, the last 2
    rows padding, a quarter of the sequences with no key on this rank's shard), else zeros and one sequence."""
    partials = call["partials"]
    heads, width = partials.shape[1:]
    device = partials.device
    if gen is None:
        values, lse = partials.new_zeros(rows, heads, width), torch.zeros(rows, heads, device=device)
        bounds = torch.tensor([0, rows], dtype=torch.int32, device=device)
        lens = torch.ones(1, dtype=torch.int32, device=device)
    else:
        values = torch.randn(rows, heads, width, generator=gen, device=device).to(partials.dtype)
        lse = 4 * torch.randn(rows, heads, generator=gen, device=device)
        real = max(rows - _CHECK_PAD, 1)
        starts = [*range(0, real, _CHECK_ROWS_A_SEQ), real]
        keyed = (torch.rand(len(starts) - 1, generator=gen, device=device) >= 0.25).tolist()
        bounds = torch.tensor(starts, dtype=torch.int32, device=device)
        lens = torch.tensor(keyed, dtype=torch.int32, device=device)
        # the attention leaves an empty row unwritten: NaN, which the merge must not read
        for s, has in enumerate(keyed):
            if not has:
                values[starts[s] : starts[s + 1]] = float("nan")
        values[real:] = float("nan")
    return {
        **call,
        "partials": values,
        "lse": lse,
        "seq_lens": lens,
        "query_start_loc": bounds,
        "out": values.new_empty(rows, heads // call["tp_size"], width),
    }


def _set_up(call: dict, cp_group) -> FallbackReason | None:
    """Set the call's head width up on every rank (collective), at its first eager call: where the group is on one
    host and the op serves some row count of that width (with the call's attributes) on every rank, its kernel
    runtime, the check against vLLM's merge and the warm-up of every row count it serves. None where the width is
    the op's, else why not."""
    width = call["partials"].shape[2]
    mine = [r for r in _committed_rows(call["partials"].shape[1], width) if _serves(_scratch(call, r))]
    cus = torch.cuda.get_device_properties(call["partials"].device).multi_processor_count if mine else 0
    # each rank's host, served row counts and CUs, before any launch: the kernel opens its peers' memory over HIP IPC
    seen = [None] * cp_group.world_size
    dist.all_gather_object(seen, (socket.gethostname(), mine, cus), group=cp_group.cpu_group)
    if len({host for host, _, _ in seen}) > 1:
        _say(f"declines {width}-value merges: the group's ranks are on more than one host", once=f"h{width}")
        return FallbackReason.OUT_OF_CONTRACT
    served = [r for r in mine if all(r in rows for _, rows, _ in seen)]
    if not served:
        _say(f"declines {width}-value merges: the op serves no row count of them", once=f"n{width}")
        return FallbackReason.NO_WORKLOAD
    if min(c for _, _, c in seen) < _WORKGROUPS:
        _say(
            f"declines {width}-value merges: a rank's device has {min(c for _, _, c in seen)} CUs, fewer than the "
            f"launch's {_WORKGROUPS} workgroups, which wait on each other's puts",
            once=f"u{width}",
        )
        return FallbackReason.OUT_OF_CONTRACT
    rows = call["partials"].shape[0] if call["partials"].shape[0] in served else served[0]
    if not _check(call, cp_group, rows):
        return FallbackReason.INACCURATE
    for r in served:
        _served(_scratch(call, r))
    _say(f"takes {width}-value merges at {len(served)} row counts, {served[0]} to {served[-1]}")
    return None


def _serves(call: dict) -> bool:
    return kimi_k3_vllm_dcp_combine.fallback_reason(**call) is None


def _served(call: dict) -> torch.Tensor:
    """The op's out on a call every rank serves: a rank declining it now would leave the others waiting in the
    launch, so it raises."""
    merged = kimi_k3_vllm_dcp_combine(**call)
    if isinstance(merged, FallbackReason):
        raise RuntimeError(
            f"aklr DCP combine: this rank's dispatcher declines ({merged.value}) a call every rank's serves; the "
            "other ranks have launched it (AKLR_DISABLE=kimi_k3_vllm_dcp_combine@1.0 runs vLLM's merge)"
        )
    return merged


def _check(call: dict, cp_group, rows: int) -> bool:
    """The launch against vLLM's merge on seeded partials, LSE and masks of ``rows`` rows, each rank's its own.
    Whether every rank's worst head is within the bound: the group's verdict. Collective."""
    gen = torch.Generator(device=call["partials"].device).manual_seed(_CHECK_SEED + dist.get_rank())
    seeded = _scratch(call, rows, gen)
    mine = _served(seeded).float()
    theirs = original(_dcp_a2a_lse_reduce)(
        seeded["partials"],
        seeded["lse"],
        cp_group,
        is_lse_base_on_e=seeded["base_e"],
        seq_lens=seeded["seq_lens"],
        query_start_loc=seeded["query_start_loc"],
    ).float()
    rel = (mine - theirs).norm(dim=-1) / theirs.norm(dim=-1).clamp(min=1e-6)
    # NaN is no bound's: a NaN head counts as out of it on every rank
    worst = rel.max().nan_to_num(nan=float("inf")).reshape(1)
    every = worst.new_empty(dist.get_world_size())
    dist.all_gather_into_tensor(every, worst)
    worsts = every.tolist()
    width = call["partials"].shape[2]
    shown = f"each rank's worst head {', '.join(f'{w:.2e}' for w in worsts)}"
    if not max(worsts) < _CHECK_REL:
        _say(
            f"off for {width}-value merges, vLLM's kept: {rows} rows of seeded inputs are out of the bound ({shown})"
        )
        return False
    _say(f"on for {width}-value merges: {rows} rows of seeded inputs against vLLM's merge, rel_l2 {shown}")
    return True
