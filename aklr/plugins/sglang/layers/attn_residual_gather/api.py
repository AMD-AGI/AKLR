# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The op's api and its sglang route.

sglang 0.5.24's Kimi-K3.1 MoE finishes its column-parallel latent tail in one launch a rank that all-gathers the next
stream (an LL exchange: 8 payload bytes and a flag a 16-byte line) and reads it as the next attention's residual input
(attn_residual_hip.gather_tail_read -> k3_attn_res_read_hip.gather_tail_attn_res_read). The route takes that call
where its tail is the projected one (above sglang's split-K partials' rows) and hands it to the op, whose kernel waits
inside itself for every other rank of the TP group: a rank that serves a call while another declines it would leave
the first waiting. Every decision here therefore reads only what is the same on every rank: the step's rows, the
bank's valid rows and write, the tail's form, whether a graph is being captured, and verdicts the ranks agree on over
the TP group's CPU group (the dispatcher's, the peer memory's set-up). One line is logged when a row count is first
served, and one for each distinct reason it is not.

The kernel keeps its group's state (the peer buffers every rank maps, the row epochs) in its own sources' runtime.py:
the route sets it up through the module of the kernel the dispatcher serves the call with, at the first eager call
every rank's dispatcher agreed to serve. ``AKLR_DISABLE=kimi_k3_tail_gather_attn_res@1.0`` hands every call back."""

from __future__ import annotations

import importlib
import logging
import sys

import torch
import torch.distributed as dist

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.attn_residual_gather.contract import KIMI_K3_TAIL_GATHER_ATTN_RES

__all__ = ["kimi_k3_tail_gather_attn_res"]

_LOGGER = logging.getLogger(__name__)
_MODULE = "sglang.srt.layers.attn_residual_hip"
_VERSIONS = ("0.5.24.dev809",)
_TP = KIMI_K3_TAIL_GATHER_ATTN_RES.attrs["tp_size"].values[0]
_WRITE = {False: "", True: ", bank write"}


@api(KIMI_K3_TAIL_GATHER_ATTN_RES)
def kimi_k3_tail_gather_attn_res(
    part,
    shared,
    prefix,
    bank,
    score_weight,
    norm_weight,
    score_eps=1e-5,
    norm_eps=1e-5,
    n_valid_rows=8,
    write_bank=False,
    tp_size=8,
    normalized=None,
    stream=None,
): ...


class _Route:
    """The route's state for the process: the ranks' agreed verdicts by key, the kernel groups set up, lines said."""

    def __init__(self) -> None:
        self.verdicts: dict = {}
        self.groups: dict = {}
        self.said: set = set()


ROUTE = _Route()


def _say(line: str, *args) -> None:
    if (line, args) not in ROUTE.said:
        ROUTE.said.add((line, args))
        _LOGGER.warning(line, *args)


def _stays(part, sq, shared, prefix, block, tp) -> str | None:
    """Why sglang's own kernel takes a call, from what every rank has alike; None where the op may."""
    if sq is not None:
        return "the split-K partials' tail (sglang's rows up to its partials limit)"
    if prefix is None:
        return "no prefix"
    if tp.world_size != _TP:
        return f"a TP group of {tp.world_size} ranks"
    if (
        part.dtype != torch.bfloat16
        or block.dtype != torch.bfloat16
        or not part.is_cuda
        or not part.is_contiguous()
    ):
        return "not a contiguous bf16 GPU tail"
    return None


def _agreed(args, kwargs, key, cpu_group):
    """The dispatcher's verdict, the same on every rank: (None, the served kernel's package) where every rank's
    serves the call, else (the first rank's reason in rank order, None). Kept for the key's later calls, but for
    NOT_WARMED, which a Point leaves at its first eager call."""
    if key in ROUTE.verdicts:
        return ROUTE.verdicts[key]
    served = kimi_k3_tail_gather_attn_res.serving(*args, **kwargs)
    local = served.value if isinstance(served, FallbackReason) else None
    reasons = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(reasons, local, group=cpu_group)
    verdict = next((FallbackReason(r) for r in reasons if r is not None), None)
    package = None if verdict is not None else served.misc["module_name"].rpartition(".")[0]
    if verdict is not FallbackReason.NOT_WARMED:
        ROUTE.verdicts[key] = (verdict, package)
    return verdict, package


def _group(device, package, tp):
    """The kernel's group state on ``device``, set up through its runtime over sglang's TP group (collective: every
    rank's first served call reaches it at the same point); None where the ranks agreed it cannot be."""
    key = (device, package)
    if key not in ROUTE.groups:
        runtime = importlib.import_module(f"{package}.runtime")
        ROUTE.groups[key] = runtime.setup(tp.cpu_group, tp.rank_in_group, tp.world_size, device)
    return ROUTE.groups[key]


@sglang_route(f"{_MODULE}.gather_tail_read", versions=_VERSIONS, around=True)
def _gather_tail_read(
    orig, bank, part, sq, shared, prefix, tail_eps, score_proj, score_norm, out_norm, write, comm
):
    """gather_tail_read of a projected tail: the op (its outputs staged on the bank as sglang stages its own), else
    sglang's own function, on every rank alike."""
    from sglang.srt.layers.attn_residual import get_cw
    from sglang.srt.runtime_context import get_parallel

    module = sys.modules[_MODULE]
    tp = get_parallel().tp_group
    block, nvb, rows = bank.block_residual, bank.num_valid_blocks, part.shape[0]
    why = _stays(part, sq, shared, prefix, block, tp)
    if why is None:
        args = (
            part,
            shared,
            prefix,
            block,
            get_cw(score_proj, score_norm),
            module.get_fp32_norm_weight(out_norm),
        )
        kwargs = dict(
            score_eps=score_norm.variance_epsilon, norm_eps=out_norm.variance_epsilon, n_valid_rows=nvb,
            write_bank=bool(write), tp_size=tp.world_size,
        )  # fmt: skip
        capturing = torch.cuda.is_current_stream_capturing()
        verdict, package = _agreed(
            args, kwargs, (part.device, rows, nvb, bool(write), capturing), tp.cpu_group
        )
        if verdict is not None:
            why = f"the dispatcher's verdict on some rank: {verdict.value}"
        elif (part.device, package) not in ROUTE.groups and capturing:
            why = "first reached inside a graph capture: the peer memory is set up at an eager call"
        elif _group(part.device, package, tp) is None:
            why = "the peer memory could not be set up on some rank"
    if why is not None:
        _say(
            "aklr tail gather read stands aside at %d rows, %d bank rows%s: %s",
            rows,
            nvb,
            _WRITE[bool(write)],
            why,
        )
        return orig(bank, part, sq, shared, prefix, tail_eps, score_proj, score_norm, out_norm, write, comm)
    result = kimi_k3_tail_gather_attn_res(*args, **kwargs)
    if isinstance(result, FallbackReason):
        raise RuntimeError(
            f"aklr tail gather read: this rank's dispatcher declines ({result.value}) a call every TP rank's agreed "
            "to serve; the others have launched it (AKLR_DISABLE=kimi_k3_tail_gather_attn_res@1.0 hands it back)"
        )
    normalized, stream = result
    bank.staged = module.StagedRead(stream, score_proj, normalized, write)
    _say("aklr tail gather read: kimi_k3_tail_gather_attn_res@1.0 serves %d rows, %d bank rows%s", rows, nvb,
         _WRITE[bool(write)])  # fmt: skip
    return stream
