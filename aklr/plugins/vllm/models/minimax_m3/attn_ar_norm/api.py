# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The attention all-reduce and norm's api and its vLLM route.

vLLM's decode glue takes a MoE layer's half from the o_proj partial only for the row counts it was set up for (to
256, ``minimax_m3.glue_front``). At more rows (c48's 384) ``MiniMaxM3DecoderLayer.forward`` all-reduces the partial
and norms it in ``allreduce_gemma_rms_norm_mxfp8``: aiter's custom all-reduce, then a launch of the residual add, the
Gemma RMSNorm and its MXFP8 quant. The route (``_allreduce_gemma_rms_norm_mxfp8``) makes the two one op call at the row
counts the committed schemas list, in an eager step or a FULL graph's capture outside dual-batch overlap; any other
call is vLLM's.

Whether a call is served is decided, as for every op its ranks call together (``aklr.plugins.vllm.ranks``), only from
what every rank has alike and from verdicts the ranks agree on over the TP group: the dispatcher's, and the peer
memory's setup, which the first call of a device makes collectively outside any capture. The kernel keeps its group's
state in its own sources (their ``runtime.py``); a rank whose in-kernel wait gives up (``runtime.WAIT_SECONDS``, 10 s)
fails the whole group, and the step's check stops vLLM before that step's output leaves it.
``AKLR_DISABLE=minimax_m3_attn_ar_norm@1.0`` hands every call to vLLM."""

from __future__ import annotations

import functools
import importlib
import json
import logging

import torch

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.minimax_m3.attn_ar_norm.contract import MINIMAX_M3_ATTN_AR_NORM

__all__ = ["forget", "minimax_m3_attn_ar_norm", "peer_group", "serve", "step_out_of_contract"]

_LOGGER = logging.getLogger(__name__)
_VERSIONS = ("0.35.0", "0.36.0")
_WHAT = "MiniMax-M3 attention all-reduce and norm"
_ID = MINIMAX_M3_ATTN_AR_NORM.contract_id
_SEEN: set[str] = set()
# the group state by (device, the serving kernel's package), None where the ranks agreed it cannot be set up
_GROUPS: dict[tuple[torch.device, str], object | None] = {}
# the dispatcher's agreed verdict by (device, capturing, the scalars, the operands' dtypes, shapes and strides)
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}


@api(MINIMAX_M3_ATTN_AR_NORM)
def minimax_m3_attn_ar_norm(
    hidden_states,
    residual,
    norm_weight,
    tp_size=4,
    eps=1e-6,
    x_q=None,
    x_scale=None,
    normed=None,
    residual_out=None,
): ...


def forget() -> None:
    """Forget what the route agreed and set up in this process (the verdicts, the groups and their watches, the
    logged reasons): the next call agrees anew. For a model reloaded in the process and for tests, never under a
    running step."""
    ranks.forget(_GROUPS)
    for state in (_SEEN, _VERDICTS):
        state.clear()


def _once(reason: str) -> None:
    """Log each distinct reason the route hands a call back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.debug("aklr %s runs vLLM's: %s", _WHAT, reason)


@functools.cache
def _committed_rows() -> frozenset[int]:
    """The row counts the committed schemas of the op serve: a call of any other goes back to vLLM before the
    dispatcher's verdict, which every rank agrees on with a collective at each new row count (prefill's would be
    many)."""
    paths = committed_schema_paths(op_dir(MINIMAX_M3_ATTN_AR_NORM.op_package))
    return frozenset(
        w["axes"]["n_tokens"] for path in paths for w in json.loads(path.read_text())["workloads"]
    )


def step_out_of_contract() -> str | None:
    """Why the running step's calls are not the op's, if they are not: a PIECEWISE graph replays its segments on
    other steps' rows, and dual-batch overlap hands the all-reduce between its micro-batches' threads."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.v1.worker.ubatching import dbo_enabled

    if not is_forward_context_available():
        return "outside a forward"
    if get_forward_context().cudagraph_runtime_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
        return "a PIECEWISE graph's step"
    if dbo_enabled():
        return "a dual-batch overlap step"
    return None


@vllm_route(
    "vllm.models.minimax_m3.amd.model.MiniMaxM3DecoderLayer.forward",
    "vllm.models.minimax_m3.amd.model.allreduce_gemma_rms_norm_mxfp8",
    versions=_VERSIONS,
)
def _allreduce_gemma_rms_norm_mxfp8(hidden_states, residual, norm, return_normed=False):
    """``allreduce_gemma_rms_norm_mxfp8`` as the op, where every rank serves it: (x_q, x_scale, normed, residual_out),
    vLLM's function's result with ``return_normed``. A call of a row count no committed schema lists, without
    ``return_normed`` (a dense layer's), or in a step the op does not take is vLLM's."""
    if not return_normed:
        _once("a dense layer's call (no normed rows asked for)")
        return FallbackReason.OUT_OF_CONTRACT
    why = step_out_of_contract()
    if why is not None:
        _once(why)
        return FallbackReason.OUT_OF_CONTRACT
    return serve(hidden_states, residual, norm)


def peer_group(device, package, groups, hidden, what, contract_id):
    """The group state of the kernel in ``package`` on ``device``, kept in ``groups`` by (device, package): set up by
    the first call that gets here (every rank's, at the same point, outside a capture) through the kernel's
    ``runtime`` over vLLM's TP group, then its comm of ``hidden``-wide rows made (collective), then its fail-stop
    watched after every step; None where the ranks agreed it cannot be set up, or first reached inside a capture.
    The runtime fills the group's peer table and FAILED word with its first comm, which the watch reads: the comm
    comes before the watch (``ranks.group`` watches right after the setup, for runtimes whose setup fills them)."""
    key = (device, package)
    if key in groups:
        return groups[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    runtime = importlib.import_module(f"{package}.runtime")
    state = runtime.setup(tp.cpu_group, tp.rank_in_group, tp.world_size, device)
    if state is not None:
        runtime.comm(state, hidden)
        ranks.watch(state, what, contract_id)
        _LOGGER.info("aklr %s: its peer memory set up on %s for %d-wide rows", what, device, hidden)
    groups[key] = state
    return state


def serve(hidden_states, residual, norm):
    """The op on a post-attention norm's call of a step it takes (the caller has checked the step:
    ``step_out_of_contract``), where every rank serves it: (x_q, x_scale, normed, residual_out); else the reason, the
    same on every rank, before anything is launched. The MoE half past the glue's rows (``minimax_m3.moe_half384``)
    calls it too."""
    from vllm.distributed import get_tp_group

    rows = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    if rows not in _committed_rows():
        _once("a row count the committed schemas have no workload for")
        return FallbackReason.NO_WORKLOAD
    tp, device = get_tp_group(), hidden_states.device
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and all(d != device for d, _ in _GROUPS):
        _once("first reached inside a graph capture: the peer memory is set up outside one")
        return FallbackReason.NOT_WARMED
    args = ranks.aligned(hidden_states, residual, norm.weight)
    kwargs = {"tp_size": tp.world_size, "eps": float(norm.variance_epsilon)}
    # what the dispatcher reads of the call, alike on every rank: a call of other operands agrees anew
    key = (device, capturing, *kwargs.values(), *((t.dtype, t.shape, t.stride()) for t in args))
    reason, package = ranks.agreed(minimax_m3_attn_ar_norm, args, kwargs, key, tp.cpu_group, _VERDICTS)
    if reason is not None:
        _once(f"the dispatcher's verdict at {rows} rows: {reason.value}")
        return reason
    group = peer_group(device, package, _GROUPS, hidden_states.shape[1], _WHAT, _ID)
    if group is None:
        _once("the peer memory could not be set up")
        return FallbackReason.OUT_OF_CONTRACT
    return ranks.served(minimax_m3_attn_ar_norm, args, kwargs, _WHAT, _ID)
