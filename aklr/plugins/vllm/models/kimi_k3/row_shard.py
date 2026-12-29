# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's and Kimi-K3.1's large prefill steps on vLLM 0.35.0 with the decoder stream row-sharded over TP8.

vLLM all-reduces o_proj's and the latent-MoE tail's partial sums over every row, then reads the attention residual of
every row on every rank. Sharded, a rank keeps the stream and the residual bank for its own eighth of the step's rows,
and the last rank those past eight equal eighths too (seven at most): a partial sum is reduce-scattered over the
eighths, the rows past them all-reduced, the residual read runs on the rank's rows, and its out is all-gathered for the
attention or the MoE, the last rank's extra rows broadcast. The reduce-scatter and the all-reduce it replaces add the
ranks' partials the same way (RCCL's direct kernels, rank 0 to 7, a bf16 rounding after each step), so the step computes
what vLLM's computes.

A step is sharded where vLLM would all-reduce its hidden-size partial sums over RCCL (aiter's custom all-reduce, which
adds in float32 and rounds once, takes them up to 64 MiB) on its direct kernels, it has 256 rows a rank or more, and
the prefill all-reduce entry is on at bf16 (``prefill_ar.row_sharding``). vLLM's residual read tiles fewer than 256 rows
another way, so a rank reads that many at least, and its own rows and those past the eighths in one call, never the few
alone. RCCL takes a sum directly up to
RCCL_DDA_THRESHOLD bytes, 128 MiB unset (9362 rows of 7168); a larger one it adds in another order, the all-reduce's and
the reduce-scatter's apart, so such a step stays vLLM's. So does one whose residual reads AKLR serves at the step's
rows and not at a rank's: each read of a sharded step runs the implementation the whole step's would. Everything is
decided by shapes, the model's config, that environment and the committed kernels, agreed by the TP group before the
step's first collective, and the collectives are recorded into the prefill's CUDA graphs as vLLM's own are.

The layers the speculative draft reads (the model's ``aux_hidden_state_layers``) keep a full stream: their MoE out is
all-reduced as vLLM does it, and their rows are all-gathered at the layer's end. The step's final residual read gathers
every row, and the sharding ends there."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

import torch

from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import original, vllm_route

__all__ = ["STEP", "attn_res", "begin_step", "partial", "sharding", "takes_moe_partial"]

_LOGGER = logging.getLogger(__name__)
_LINEAR = "vllm.models.kimi_k3.amd.linear"
_GROUP = "kimi_k3_row_shard"
_VERSIONS = ("0.35.0", "0.36.0")
_TP = 8
_DIRECT_BYTES = 128 << 20  # RCCL_DDA_THRESHOLD's default
_WIDE = 256  # vLLM's attn_res tiles this many rows or more one way, fewer another


class _Step:
    """The forward in progress: its rows where it is sharded (0: not), the layers that keep a full stream, whether the
    layer running keeps its MoE all-reduced, and the address of the partial sum no residual read has taken yet."""

    rows: int = 0
    full_layers: frozenset[int] = frozenset()
    full_moe: bool = False
    pending: int | None = None


STEP = _Step()
_SEEN: set[int] = set()


def sharding(rows: int) -> bool:
    """Whether this forward's stream of ``rows`` rows is sharded."""
    return STEP.rows != 0 and rows == STEP.rows


def takes_moe_partial(rows: int) -> bool:
    """Whether the MoE's out of ``rows`` rows may be left unreduced for the next residual read."""
    return sharding(rows) and not STEP.full_moe


def partial(x: torch.Tensor) -> torch.Tensor:
    """``x``, a partial sum the layer's next residual read reduce-scatters."""
    STEP.pending = x.data_ptr()
    return x


def begin_step(model, hidden_states: torch.Tensor) -> None:
    """A forward starts on ``hidden_states`` [rows, hidden]: decide whether it is sharded."""
    STEP.rows, STEP.full_layers, STEP.full_moe, STEP.pending = 0, frozenset(), False, None
    if not _takes(model, hidden_states):
        return
    aux = set(getattr(model, "aux_hidden_state_layers", ()) or ())
    STEP.rows = hidden_states.shape[0]
    STEP.full_layers = frozenset(i for i in range(len(model.layers)) if i + 1 in aux)
    if STEP.rows not in _SEEN:
        _SEEN.add(STEP.rows)
        extra = STEP.rows % _TP
        _LOGGER.warning(
            "aklr Kimi-K3 prefill row shard: %d rows, %d a rank%s; layers %s keep a full stream",
            STEP.rows,
            STEP.rows // _TP,
            f", {extra} more on the last" if extra else "",
            sorted(STEP.full_layers),
        )


def _takes(model, hidden_states: torch.Tensor) -> bool:
    from vllm import envs
    from vllm.distributed import get_pp_group, get_tp_group

    from aklr.plugins.vllm.models.kimi_k3 import prefill_ar

    if not prefill_ar.row_sharding() or getattr(model.config, "attn_res_block_size", None) is None:
        return False
    if hidden_states.ndim != 2 or hidden_states.dtype != torch.bfloat16 or envs.VLLM_BATCH_INVARIANT:
        return False
    tp = get_tp_group()
    if tp.world_size != _TP or hidden_states.shape[0] // _TP < _WIDE or get_pp_group().world_size != 1:
        return False
    if not (_direct(hidden_states) and _over_rccl(tp.device_communicator, hidden_states)):
        return False
    return _same_reads(model, hidden_states, tp)


def _same_reads(model, hidden_states: torch.Tensor, tp) -> bool:
    """Whether the residual reads of this step's ranks can each run the implementation the whole step's would, the TP
    group's answer for these rows."""
    from aklr.plugins.vllm.models.kimi_k3.attn_res import api as reads

    rows, hidden = hidden_states.shape
    agreed = model.__dict__.setdefault("aklr_same_reads", {})  # by rows, as the TP group agreed
    if rows not in agreed:
        blocks = -(-len(model.layers) // model.config.attn_res_block_size)
        shares = sorted({rows // _TP, rows // _TP + rows % _TP})  # a rank's rows: the last one's may be more
        ours = all(reads.own_rows_serve_the_same_reads(rows, own, hidden, blocks) for own in shares)
        agreed[rows] = ranks.all_ranks(ours, tp.cpu_group)
        if not agreed[rows]:
            _LOGGER.warning(
                "aklr Kimi-K3 prefill row shard: %d rows not sharded: AKLR's residual read serves them and not every "
                "rank's share of %s rows",
                rows,
                " or ".join(map(str, shares)),
            )
    return agreed[rows]


def _direct(x: torch.Tensor) -> bool:
    """Whether RCCL's all-reduce and reduce-scatter of a tensor of ``x``'s size both run its direct kernels, which add
    the ranks in one order. Past RCCL_DDA_THRESHOLD bytes vLLM's all-reduce is not direct and adds in another order, so
    no reduce-scatter gives its bits. A value this cannot read shards nothing."""
    if os.environ.get("RCCL_DDA_ENABLE") == "0":
        return False
    value = os.environ.get("RCCL_DDA_THRESHOLD")
    try:
        threshold = int(value, 0) if value else _DIRECT_BYTES
    except ValueError:
        return False
    return x.numel() * x.element_size() <= threshold


def _over_rccl(comm, x: torch.Tensor) -> bool:
    """Whether vLLM's all-reduce of a tensor like ``x`` runs on RCCL: not its quick all-reduce, aiter's custom one or
    its own (the order ``CudaCommunicator.all_reduce`` asks them in), and pynccl, which the reduce-scatters and gathers
    run on, up."""
    quick = getattr(comm, "qr_comm", None)
    if quick is not None and not quick.disabled and quick.should_quick_allreduce(x):
        return False
    custom = getattr(comm, "aiter_ar_comm", None)
    if getattr(comm, "use_aiter_allreduce", False) and custom is not None and not custom.disabled:
        if custom.should_custom_ar(x):
            return False
    own = getattr(comm, "ca_comm", None)
    if own is not None and not own.disabled and own.should_custom_ar(x):
        return False
    pynccl = getattr(comm, "pynccl_comm", None)
    return pynccl is not None and not pynccl.disabled


def _own_rows(tp, rows: int) -> slice:
    """This rank's rows of a step's ``rows``: an eighth, the last rank's also those past the eighths."""
    share, last = rows // tp.world_size, tp.world_size - 1
    return slice(
        tp.rank_in_group * share, rows if tp.rank_in_group == last else (tp.rank_in_group + 1) * share
    )


def _summed(tp, x: torch.Tensor) -> torch.Tensor:
    """This rank's rows of the ranks' partial sum ``x`` [rows, ...]: the eighths reduce-scattered, the rows past them
    all-reduced, which the last rank keeps."""
    rows = x.shape[0]
    extra = rows % tp.world_size
    if not extra:
        return tp.reduce_scatter(x, 0)
    x = x.contiguous()
    comm, share, own = tp.device_communicator.pynccl_comm, rows // tp.world_size, _own_rows(tp, rows)
    out = x.new_empty((own.stop - own.start, *x.shape[1:]))
    comm.reduce_scatter(out[:share], x[: rows - extra])
    past = comm.all_reduce(x[rows - extra :])
    if tp.rank_in_group == tp.world_size - 1:
        out[share:].copy_(past)
    return out


def _gather(tp, x: torch.Tensor, rows: int) -> torch.Tensor:
    """The ranks' ``x`` [own rows, ...] as [``rows``, ...], by pynccl on the current stream, as a CUDA graph records it
    (vLLM's ``all_gather`` takes a large one to torch.distributed): the eighths all-gathered, the last rank's rows past
    them broadcast."""
    x = x.contiguous()
    comm, share, extra = tp.device_communicator.pynccl_comm, rows // tp.world_size, rows % tp.world_size
    out = x.new_empty((rows, *x.shape[1:]))
    comm.all_gather(out[: rows - extra], x[:share])
    if extra:
        last = tp.world_size - 1
        past = out[rows - extra :]
        if tp.rank_in_group == last:
            past.copy_(x[share:])
        comm.broadcast(past, last)
    return out


def attn_res(
    read: Callable,
    prefix,
    delta,
    blocks,
    norm_weight,
    qk_weight,
    output_norm_weight,
    num_blocks,
    block_write_idx,
    eps,
    output_norm_eps,
    quant_dtype,
):
    """A sharded step's residual read (vLLM's ``attn_res`` arguments): a pending partial sum, the addend or a new
    block's stream, is reduce-scattered; ``read`` runs on this rank's rows of the stream and the bank, which it writes
    in place; its out is all-gathered."""
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    rows = prefix.shape[0]
    own = _own_rows(tp, rows)
    pending, STEP.pending = STEP.pending, None
    if pending is None:
        addend = None if delta is None else delta[own]
    elif delta is not None and delta.data_ptr() == pending:
        addend = _summed(tp, delta)
    elif delta is None and prefix.data_ptr() == pending:
        prefix[own].copy_(_summed(tp, prefix))
        addend = None
    else:
        raise RuntimeError("aklr Kimi-K3 row shard: the pending partial sum is not this residual read's")
    out = read(
        prefix[own],
        addend,
        blocks[own],
        norm_weight,
        qk_weight,
        output_norm_weight,
        num_blocks,
        block_write_idx,
        eps,
        output_norm_eps,
        quant_dtype=quant_dtype,
    )
    if output_norm_weight is None:  # the read before the final norm, the step's last
        STEP.rows = 0
    if isinstance(out, tuple):
        data, scale = out
        return _gather(tp, data.view(torch.uint8), rows).view(data.dtype), _gather(tp, scale, rows)
    return _gather(tp, out, rows)


@vllm_route(
    f"{_LINEAR}.KimiLinearModel.forward",
    f"{_LINEAR}.KimiLinearModel._maybe_add_hidden_state",
    versions=_VERSIONS,
    group=_GROUP,
)
def _maybe_add_hidden_state(self, aux_hidden_states, layer_idx, hidden_states, residual):
    """vLLM's forward takes the hidden state before its first layer through here: a new step."""
    if layer_idx == self.start_layer:
        begin_step(self, hidden_states)
    return original(_maybe_add_hidden_state)(self, aux_hidden_states, layer_idx, hidden_states, residual)


@vllm_route(
    f"{_LINEAR}.KimiDecoderLayer.forward",
    f"{_LINEAR}.KimiDecoderLayer.forward_attn_residual",
    versions=_VERSIONS,
    group=_GROUP,
)
def _forward_attn_residual(self, positions, hidden_states, block_residual, prefix_delta):
    """vLLM's layer as it is; one the draft reads keeps its MoE all-reduced and gathers its stream's rows at its end."""
    call = original(_forward_attn_residual)
    if not sharding(hidden_states.shape[0]) or self.layer_idx not in STEP.full_layers:
        return call(self, positions, hidden_states, block_residual, prefix_delta)
    STEP.full_moe = True
    try:
        prefix, bank, out = call(self, positions, hidden_states, block_residual, prefix_delta)
    finally:
        STEP.full_moe = False
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    rows = prefix.shape[0]
    prefix.copy_(_gather(tp, prefix[_own_rows(tp, rows)], rows))
    return prefix, bank, out
