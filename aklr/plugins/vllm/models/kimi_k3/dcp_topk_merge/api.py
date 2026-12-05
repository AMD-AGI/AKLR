# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DCP top-k merge's api and its vLLM route.

vLLM's Kimi-K3.1 image runs a DSA layer's decode merge through ``akr_dsa.gather_merge`` (amd_kernels' one-launch
gather and merge, else None, and vLLM runs the stock all-gather and ``merge_dcp_scores``). The route takes that call
for the decode rows the committed schemas serve and hands it to the op, whose kernel waits inside itself on every
other rank of the DCP group: a rank that serves a call while another declines it leaves the first spinning until its
wait gives up. Every decision here therefore reads only what is the same on every rank: the step's rows, the page
size, vLLM's DCP group, whether a graph is being captured, and verdicts the ranks agree on over the DCP group (the
dispatcher's, the peer memory's setup, the first-call check against vLLM's own merge).

The kernel keeps its group's state in its own sources (their ``runtime.py``): the route sets it up through the module
of the kernel the dispatcher serves the call with, before that kernel's first call, lets its in-kernel waits last as
long as vLLM waits for a step (``_wait_seconds``), and watches its FAILED word after every step (``failstop``).
``AKLR_DISABLE=kimi_k3_dcp_topk_merge@1.0`` hands every call to vLLM's merge.

A call the route would serve is first offered to ``kimi_k3_dsa_back`` (``dsa_back.api.merge_handed``), whose one
launch on the main stream is the merge, the sparse MLA and the combine of a layer's step: where that op takes the
step, the route launches nothing and hands vLLM the op's stand-ins."""

from __future__ import annotations

import functools
import importlib
import json
import logging

import torch
import torch.distributed as dist

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.dcp_topk_merge import failstop
from aklr.plugins.vllm.models.kimi_k3.dcp_topk_merge.contract import KIMI_K3_DCP_TOPK_MERGE
from aklr.plugins.vllm.models.kimi_k3.dsa_back import api as dsa_back

__all__ = ["kimi_k3_dcp_topk_merge"]

_LOGGER = logging.getLogger(__name__)
# the first eager call of each row count is checked against vLLM's merge (``_checked_call``)
_CHECK = True
_SEEN: set[str] = set()
# the group state by (device, the serving kernel's package), None where the ranks agreed it cannot be set up
_GROUPS: dict[tuple[torch.device, str], object | None] = {}
# the first-call check's agreed verdict by (device, rows)
_CHECKED: dict[tuple[torch.device, int], bool] = {}
# the (device, page size) whose committed row counts every rank has run eagerly (``_warm``)
_WARMED: set[tuple[torch.device, int]] = set()
# the dispatcher's agreed verdict by (device, rows, page size, capturing): (None, the serving kernel's package) where
# it serves the call, else (the reason, None)
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}


@api(KIMI_K3_DCP_TOPK_MERGE)
def kimi_k3_dcp_topk_merge(
    scores,
    local_idx,
    block_table,
    dcp_size=8,
    page_size=1152,
    block_stride=64,
    slots=None,
    indptr=None,
): ...


def _once(reason: str) -> None:
    """Log each distinct reason the route hands a call back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.warning("aklr DCP top-k merge route falls back: %s", reason)


@functools.cache
def _committed_rows() -> frozenset[int]:
    """The row counts the committed schemas serve: any other goes back to vLLM before the dispatcher's verdict, which
    every rank agrees on with a collective at each new row count."""
    paths = committed_schema_paths(op_dir(KIMI_K3_DCP_TOPK_MERGE.op_package))
    return frozenset(w["axes"]["n_rows"] for path in paths for w in json.loads(path.read_text())["workloads"])


def _dcp():
    """vLLM's DCP group."""
    from vllm.distributed import get_dcp_group

    return get_dcp_group()


def _wait_seconds(least: float) -> float:
    """How long a wait of the kernel on the other ranks lasts before it gives up and fail-stops the server: as long as
    vLLM itself waits for a step (``VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS``, 300 s unless the server sets it; past it
    vLLM's executor fails the step anyway), and no less than the kernel's own ``least`` (its ``runtime.WAIT_SECONDS``,
    10 s). A rank's host can stall for longer than those 10 s with nothing wrong (a worker of a shared CI machine was
    held for tens of seconds in the middle of a step that then went on): a wait that had given up by then stops a
    server vLLM would have waited for."""
    from vllm import envs

    return max(float(least), float(envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS))


def _group(device: torch.device, package: str, dcp):
    """The group state on ``device`` of the kernel in ``package``, set up through that kernel's runtime over vLLM's
    DCP group by the first call that gets here (every rank's, outside a capture), its waits bound as vLLM's step
    (``_wait_seconds``: the bound is the group's, which every build of the kernel takes, so it is set before the
    first launch) and its fail-stop watched after every step; None where the ranks agreed it cannot be."""
    key = (device, package)
    if key not in _GROUPS:
        runtime = importlib.import_module(f"{package}.runtime")
        group = runtime.setup(dcp.cpu_group, dcp.rank_in_group, dcp.world_size, device)
        if group is not None:
            group.wait_seconds = _wait_seconds(group.wait_seconds)
            failstop.watch(group)
        _GROUPS[key] = group
    return _GROUPS[key]


def _all_ranks(ok: bool, cpu_group) -> bool:
    """Whether every rank of ``cpu_group`` (None: this rank alone) passed ``ok``; every rank calls it at the same
    point."""
    if cpu_group is None:
        return ok
    flags = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(flags, ok, group=cpu_group)
    return all(flags)


@vllm_route(
    "vllm.models.kimi_k3.amd.dsa._ms_indexer",
    "vllm.models.kimi_k3.amd.akr_dsa.gather_merge",
    versions=("0.0.0+kk31.020490a.rocm100.rocm100",),
)
def gather_merge(scores, local_idx, token_pages, page_size, block_stride_rows):
    """A DSA layer's decode merge on vLLM's aux stream (``_ms_indexer``): this rank's local top-k scores and indices
    [rows, topk] of the step's decode rows and their block-table rows, the KV page size and the stride between
    pages. Returns what vLLM's does: (slots, indptr), this rank's KV rows of the rows' global top-k packed over the
    rows (in a [rows * topk] buffer) and their row pointer.

    Taken: the row counts of the committed schemas (decode steps of 1 to 48 requests of 5 rows), on a DCP group of
    8 ranks. Every other call stays vLLM's (amd_kernels' launch, else the stock all-gather and merge).

    vLLM captures its decode steps in FULL graphs, and the dispatcher serves a Point inside a capture only once it
    ran outside one. So the first call every rank's dispatcher agrees to serve, eagerly, sets the kernel's group up
    and runs (and checks, against vLLM's merge) every committed row count at its page size before anything else
    (``_warm``): every rank reaches it at the same point, and no capture then finds a row count unwarmed."""
    rows = scores.shape[0] if scores.dim() == 2 else 0
    if rows not in _committed_rows():
        _once(f"{rows} rows, none of the committed schemas'")
        return FallbackReason.NO_WORKLOAD
    dcp = _dcp()
    if dcp.world_size != KIMI_K3_DCP_TOPK_MERGE.attrs["dcp_size"].values[0]:
        _once(f"a DCP group of {dcp.world_size} ranks")
        return FallbackReason.OUT_OF_CONTRACT
    device = scores.device
    capturing = torch.cuda.is_current_stream_capturing()
    args, kwargs = _call(scores, local_idx, token_pages, page_size, block_stride_rows, dcp.world_size)
    page = kwargs["page_size"]
    reason, package = _agreed(args, kwargs, (device, rows, page, capturing), dcp.cpu_group)
    if reason is not None:
        return reason
    if capturing and (device, package) not in _GROUPS:
        _once(
            f"first reached inside a graph capture ({rows} rows, page size {page}): the peer memory is set up, and "
            "every row count warmed, at an eager call"
        )
        return FallbackReason.NOT_WARMED
    if _group(device, package, dcp) is None:
        return FallbackReason.OUT_OF_CONTRACT
    if not capturing and (device, page) not in _WARMED:
        _warm(device, page, kwargs["block_stride"], dcp, local_idx.shape[1])
    key = (device, rows)
    if _CHECK and not capturing and key not in _CHECKED:
        vllm_args = (scores, local_idx, token_pages, page_size, block_stride_rows)
        return _checked_call(key, args, kwargs, dcp.cpu_group, vllm_args)
    if not _CHECKED.get(key, True):
        return FallbackReason.INACCURATE
    # a layer's step whose merge, sparse MLA and combine one launch takes (kimi_k3_dsa_back, which launches where
    # vLLM calls its combine): nothing is launched here, and vLLM gets that op's stand-ins for the slots and the row
    # pointer
    handed = dsa_back.merge_handed(scores, local_idx, token_pages, page_size, block_stride_rows, capturing)
    if handed is not None:
        return handed
    # the launch on the stream the sparse MLA runs on, right before it, where that placement is asked for
    # (AKLR_VLLM_DSA_ON_MAIN): the sparse backend's route makes it
    slots = kwargs["slots"].view(-1)
    if not dsa_back.merge_on_main(scores, slots, kwargs["indptr"], functools.partial(_served, args, kwargs)):
        _served(args, kwargs)
    return slots, kwargs["indptr"]


def _call(scores, local_idx, token_pages, page_size, block_stride_rows, world):
    """The op's call of vLLM's: (its tensors, the rest by name), the outputs allocated as vLLM's merge returns them
    (slots [rows * topk], a view [rows, topk] of it)."""
    rows, topk = (scores.shape[0], scores.shape[1]) if scores.dim() == 2 else (0, 0)
    slots = torch.empty(rows * topk, dtype=torch.int32, device=scores.device)
    kwargs = {
        "dcp_size": world,
        "page_size": int(page_size),
        "block_stride": int(block_stride_rows),
        "slots": slots.view(rows, topk),
        "indptr": torch.empty(rows + 1, dtype=torch.int32, device=scores.device),
    }
    return (scores, local_idx, token_pages), kwargs


def _warm(device: torch.device, page: int, block_stride: int, dcp, topk: int) -> None:
    """Every committed row count run once at page size ``page``, eagerly, through the dispatcher (which serves a
    Point inside a graph capture only once it ran outside one), each checked against vLLM's merge where ``_CHECK``:
    on every rank at the same point, in the same order. A rank's operands: its own distinct real scores (a ramp
    offset by its rank), every candidate live, one page of block table a page size of tokens."""
    _WARMED.add((device, page))
    rank = dcp.rank_in_group
    pages = -(-topk // page)
    warmed = []
    for rows in sorted(_committed_rows()):
        scores = (torch.arange(topk, device=device, dtype=torch.float32) * dcp.world_size + rank).expand(
            rows, topk
        )
        local = torch.arange(topk, device=device, dtype=torch.int32).expand(rows, topk).contiguous()
        table = torch.arange(pages, device=device, dtype=torch.int32).expand(rows, pages).contiguous()
        vllm_args = (scores.contiguous(), local, table, page, block_stride)
        args, kwargs = _call(*vllm_args, dcp.world_size)
        reason, _ = _agreed(args, kwargs, (device, rows, page, False), dcp.cpu_group)
        if reason is not None:
            continue
        key = (device, rows)
        if _CHECK and key not in _CHECKED:
            _checked_call(key, args, kwargs, dcp.cpu_group, vllm_args)
        else:
            _served(args, kwargs)
        warmed.append(rows)
    _LOGGER.warning(
        "aklr DCP top-k merge: %d row counts run eagerly at page size %d before any graph capture (%s); checked "
        "against vLLM's merge: %s",
        len(warmed),
        page,
        ", ".join(map(str, warmed)),
        "every one agreed"
        if all(_CHECKED.get((device, r), True) for r in warmed)
        else "some differ (kept with vLLM)",
    )


def _why(args, kwargs) -> str:
    """Which rule of the contract or of AKLR's dispatch key the call breaks, as far as the route can tell: an attr
    or scalar outside the contract's values, a shape outside its axes, else the dispatch key's own rules (a tensor's
    dtype, alignment, strides, a written tensor's shared bytes: ``declined_rule``)."""
    from aklr.plugins.vllm.models.kimi_k3.layer_post.api import declined_rule

    contract = KIMI_K3_DCP_TOPK_MERGE
    scores, local_idx, block_table = args
    for name in ("dcp_size", "page_size"):
        values = contract.attrs[name].values
        if kwargs[name] not in values:
            return f"{name} {kwargs[name]} is none of the contract's {list(values)}"
    lo, hi = contract.inputs["block_stride"].interval
    if not lo <= kwargs["block_stride"] <= hi:
        return f"block_stride {kwargs['block_stride']} is outside [{lo}, {hi}]"
    topk = contract.axes["topk"]
    if scores.dim() != 2 or not (
        topk.lo <= scores.shape[1] <= topk.hi and scores.shape[1] % topk.multiple_of == 0
    ):
        return f"scores {tuple(scores.shape)}: top-k outside the contract's {topk.lo}..{topk.hi}, {topk.multiple_of}s"
    if (
        tuple(local_idx.shape) != tuple(scores.shape)
        or block_table.dim() != 2
        or block_table.shape[0] != len(scores)
    ):
        return (
            f"shapes: scores {tuple(scores.shape)}, local_idx {tuple(local_idx.shape)}, block_table "
            + str(tuple(block_table.shape))
        )
    if block_table.shape[1] > contract.axes["n_pages"].hi:
        return f"block_table's {block_table.shape[1]} pages past the contract's {contract.axes['n_pages'].hi}"
    call = {"scores": scores, "local_idx": local_idx, "block_table": block_table, **kwargs}
    return declined_rule(contract, call)


def _layout(args, kwargs) -> str:
    """The call as the dispatch key reads it: each tensor's shape, strides, dtype and first byte's offset past 16."""
    named = dict(zip(("scores", "local_idx", "block_table"), args, strict=True)) | kwargs
    parts = []
    for name, value in named.items():
        if hasattr(value, "data_ptr"):
            dtype = str(value.dtype).removeprefix("torch.")
            parts.append(
                f"{name} {tuple(value.shape)}/{tuple(value.stride())} {dtype} +{value.data_ptr() % 16}"
            )
        else:
            parts.append(f"{name}={value!r}")
    return ", ".join(parts)


def _agreed(args, kwargs, key, cpu_group) -> tuple[FallbackReason | None, str | None]:
    """The dispatcher's verdict on the call, the same on every rank of ``cpu_group``: (None, the package of the kernel
    it serves the call with) where every rank's serves it, else (the reason of the first rank, in rank order, whose
    declines it, None), logged once with the rule the call breaks where it is out of the contract. Agreed at a key's
    first call, which every rank reaches at the same point, and kept for the key's later calls, but for NOT_WARMED:
    a Point warms at its first eager call."""
    if key in _VERDICTS:
        return _VERDICTS[key]
    served = kimi_k3_dcp_topk_merge.serving(*args, **kwargs)
    local = served.value if isinstance(served, FallbackReason) else None
    reasons = [local]
    if cpu_group is not None:
        reasons = [None] * dist.get_world_size(cpu_group)
        dist.all_gather_object(reasons, local, group=cpu_group)
    verdict = next((FallbackReason(r) for r in reasons if r is not None), None)
    if verdict is not None:
        rule = f" ({_why(args, kwargs)})" if verdict is FallbackReason.OUT_OF_CONTRACT else ""
        _once(f"the dispatcher's verdict: {verdict.value}{rule}: {_layout(args, kwargs)}")
    # the kernel's module (aklr's Python builders' metadata): its package holds the kernel's other sources
    package = None if verdict is not None else served.misc["module_name"].rpartition(".")[0]
    if verdict is not FallbackReason.NOT_WARMED:
        _VERDICTS[key] = (verdict, package)
    return verdict, package


def _served(args, kwargs) -> None:
    """The op on a call every rank's dispatcher agreed to serve: this rank declining it now would leave the others
    waiting in the kernel, so it raises instead."""
    out = kimi_k3_dcp_topk_merge(*args, **kwargs)
    if isinstance(out, FallbackReason):
        raise RuntimeError(
            f"aklr DCP top-k merge: this rank's dispatcher declines ({out.value}) a call every DCP rank's agreed to "
            "serve; the other ranks have launched it (AKLR_DISABLE=kimi_k3_dcp_topk_merge@1.0 runs vLLM's merge)"
        )


def _agrees(ours, theirs) -> bool:
    """Whether (slots, indptr) are vLLM's: the row pointer equal, and the slots up to its last entry."""
    (slots, indptr), (their_slots, their_indptr) = ours, theirs
    if not torch.equal(indptr, their_indptr.to(indptr.dtype)):
        return False
    total = int(indptr[-1])
    return torch.equal(slots[:total], their_slots.reshape(-1)[:total].to(slots.dtype))


def _checked_call(key, args, kwargs, cpu_group, vllm_args):
    """The op's (slots, indptr), checked against vLLM's own merge (amd_kernels' launch) on the same operands; the
    ranks agree on the verdict, and where any rank's differs the row count stays with vLLM (this call returns
    vLLM's). Where vLLM's merge is not amd_kernels' (it returns None) the op's stands unchecked."""
    _served(args, kwargs)
    ours = (kwargs["slots"].view(-1), kwargs["indptr"])
    theirs = original(gather_merge)(*vllm_args)
    agreed = _all_ranks(theirs is None or _agrees(ours, theirs), cpu_group)
    _CHECKED[key] = agreed
    if not agreed:
        _LOGGER.warning(
            "aklr DCP top-k merge: the kernel's slots for %d rows differ from vLLM's on some DCP rank; the row count "
            "stays with vLLM",
            key[1],
        )
        return theirs
    return ours
