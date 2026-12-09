# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's residual stream at prefill sizes under TP8 with expert parallelism, kept by rows across the ranks.

What vLLM runs. Every rank holds the whole residual stream of a step. A layer's attention output (each rank's
partial of the row-parallel ``o_proj``) and its MoE output (each rank's partial of the experts' finalized rows) are
all-reduced, and what follows either reduce is the same work on every rank: the boundary norm, the router and the
pooler on all the rows after the first, the unpooler and the next boundary norm after the second. At 8192 rows that
replicated work is 31% of the forward (MI355X x8).

What runs here, for an eager step of ROW_STREAM_ROWS' rows or more. Rank r keeps one eighth of the rows of the
stream. Each partial is reduce-scattered by rows instead of all-reduced; the boundary norms, the router, the pooler
and the unpooler run on the rank's own rows; and the rows are all-gathered only where another rank needs them:
the attention's input (every rank's heads read every row) and the experts' input (the pooled rows and the router's
logits: a rank's experts take routes of every row). A reduce-scatter and an all-gather are the two halves of an
all-reduce, so the same bytes cross the links as in vLLM's layer:

    vLLM                                          here
    all-reduce [n, 8192] (attention)              reduce-scatter [n, 8192]         all-gather [n, 4096] (pooled rows)
    all-reduce [n, 4096] (MoE)                    reduce-scatter [n, 4096]         all-gather [n, 8192] (next input)

Everything a rank computes for itself is vLLM's own function on fewer rows (its norm kernels, its router, its own
projection of the pooler and the unpooler), and the attention, the experts and their finalize run as in vLLM's
layer on all the rows. The collectives are vLLM's TP communicator's: aiter's reduce-scatter (the float32 sum of the
ranks' partials, rounded once, as aiter's all-reduce), over as many equal blocks of the columns as bring a block
under aiter's size cap where the whole partial is past it (two for the attention's at 8192 rows, which vLLM
all-reduces through RCCL), and aiter's all-gather where it takes the rows, vLLM's otherwise. RCCL's reduce-scatter
is never called: a row bucket whose partials aiter takes in no such split stays on vLLM's forward.

This is a route with no op behind it: it changes which rows each rank computes and which collectives carry them, not
what is computed, so it has no contract and no ``aklr validate``. It is checked against vLLM's own functions at
start-up, in vLLM's memory profile run (the one forward vLLM runs without attention, before the KV cache takes the
memory): for every row bucket (the rows' bit length) up to the most rows a step can have, on rows of the check's own,
each layer's stretches are computed as vLLM computes them on all the rows and by rows, and compared; the ranks
exchange their verdicts, and a bucket is served by rows only where every rank's agreed. Before a bucket's first
collective the ranks exchange whether each can run the check at all (eight ranks, aiter's collectives, a split of
the partials aiter takes at the bucket's last row count), so that no rank waits in a collective another skipped. One stretch is compared
with the float32 sum instead of vLLM's own: a partial vLLM all-reduces through RCCL, whose sum is rounded to bf16
at every hop and is itself up to a few percent of a row's rms from the float32 sum. A step whose bucket has no
verdict is vLLM's forward, and so is a model with a LoRA adapter on (or any other class than vLLM's own in place
of) a projection the row-kept forward calls. ``AKLR_MUSE_ROW_STREAM=0`` turns it off; ``=verify`` is for validating a change: every
served step also runs vLLM's forward, which is what the step returns, and the first of them log how far the row-kept
output is from it.

With the other ranks' weights, in steps of ROW_WEIGHTS_ROWS' rows or more (``AKLR_MUSE_ROW_WEIGHTS=0`` turns it
off). The two collectives of the attention carry [n, 8192] rows only because a rank's QKV and ``o_proj`` weights are
its own heads': every rank needs every row's 8192-wide input for its 2304 QKV columns, and every row's sum needs
every rank's 8192-wide partial. With a copy of the other ranks' QKV and ``o_proj`` weights on each rank
(all-gathered once, in the start-up check: 416 MiB a layer, about 25 GiB a rank over the 62 layers, taken before
vLLM sizes the KV cache and only where they are at most a third of what vLLM's memory budget leaves for it on every
rank) a rank projects its own rows for every rank's heads and the ranks exchange only what each needs: its 2304 QKV
columns of the other ranks' rows, and its rows of the other ranks' 1024-wide gated attention output, which it then
multiplies by the whole ``o_proj``. An all-to-all of 33 MB and one of 15 MB into each rank instead of an all-gather
and a reduce-scatter of 117 MB each (vLLM's TP communicator's grouped send and receive). The sum over the ranks is
then inside one GEMM, in float32.

The copies are of the weights as they were at start-up, so they are dropped, for good, when the model's weights
change. vLLM writes new weights into the parameters' memory in place (``reload_weights``, the weight-transfer
engines' ``update_weights``), which leaves the tensor, its memory and its version counter as they were, so the
copies are dropped at the event, not by looking at the weights: at the start of a reload and of a weight transfer
(before the first write), at vLLM's own hook for "the target's weights were replaced"
(``GPUModelRunner.reset_lora_state``, which a reload and the end of a weight transfer call) and where the worker
zeroes the weights (``weights_changed``, from the routes on them in api.py). vLLM calls each on every worker between the same two steps, so the ranks drop alike. A second guard for
what reaches the weights another way: a step reads the copies only while every QKV and ``o_proj`` weight is still
the tensor, the memory and the version it was gathered from. Without the copies the attention keeps its
all-gather and reduce-scatter, on the model's own weights.

A rank that kept rows while another did not would wait in a collective, so every decision reads only what the ranks
have alike: the step's rows, the model's configuration, whether a graph is being captured, whether the step has
attention, and the agreed verdicts."""

from __future__ import annotations

import logging
import math
import sys
from types import SimpleNamespace

import torch

from aklr.core.platform import env
from aklr.plugins.vllm.models.muse_spark._tp_shard import _all_ranks

__all__ = [
    "ROW_STREAM_ROWS",
    "ROW_WEIGHTS_ROWS",
    "compared",
    "forward",
    "leave_unreduced",
    "sampled",
    "verifying",
    "weights_changed",
]

_LOGGER = logging.getLogger(__name__)
# the copies of the other ranks' attention weights are taken where they are at most 1/_WEIGHTS_SHARE of what
# vLLM's memory budget leaves for the KV cache in the profile run, on every rank (_kv_budget): the KV cache keeps
# two thirds of it at least
_WEIGHTS_SHARE = 3
_TP_SIZE = 8
# The model's hidden size -> the rows from which a step's stream is kept by rows (MI355X x8, vLLM 0.34.0): eager
# steps only, i.e. above the largest captured graph; measured at 8192 rows, where a chunk of a prompt is.
ROW_STREAM_ROWS = {8192: 1024}
# The model's hidden size -> the rows from which a row-kept step's attention exchanges by all-to-all, with every
# rank's weights (MI355X x8, vLLM 0.34.0). The two exchanges and the wider GEMMs take less of the device and more of
# the host than the all-gather and the reduce-scatter they stand for, and a step of fewer rows is as long as its
# host work: measured from 2048 to 8192 rows beside the MoE and attention ops, no gain below 4096 rows, 5 to 19%
# shorter steps from 4608.
ROW_WEIGHTS_ROWS = {8192: 4096}
# with the weights a row bucket is also checked at this many row counts spread up to its last: the wide GEMMs'
# kernel is aiter's choice by the rows a rank multiplies (_weights_counts)
_WEIGHTS_CHECK_STEPS = 4
# the linear method whose GEMM takes any weight of the layer's dtype: vLLM's unquantized one
_LINEAR_METHOD = "UnquantizedLinearMethod"
# rows compared at once in the start-up check
_CHECK_ROWS = 1024
# served steps a model logs under AKLR_MUSE_ROW_STREAM=verify
_VERIFY_LINES = 16
# of the hidden states for the drafter (fp32, as large as the stream) every this many rows are kept for the compare
_VERIFY_STRIDE = 8
# a bucket is checked at its first row count and at this many rows more, which do not divide
_CHECK_ODD_ROWS = 13
_MODEL = "vllm.models.muse_spark.amd.model"
# aiter's all-gather takes any rows its registered pool holds; its default cap (8 MiB a rank), past which vLLM's TP
# all-gather runs RCCL, is a policy: up to here (a rank's rows of an 8192-row step's stream) aiter's copy-in
# all-gather measured faster than RCCL's (MI355X x8)
_AITER_GATHER_BYTES = 16 << 20
# the equal blocks of its columns a partial is reduce-scattered in, the fewest aiter takes: one where the whole is
# within aiter's size cap, two for the attention's partial of an 8192-row step, four up to 16384 rows
_SCATTER_BLOCKS = (1, 2, 4, 8, 16, 32, 64)
# the classes of vLLM's whose forward the row-kept layer calls or reads the weight of: a LoRA wrapper
# (BaseLayerWithLoRA, which holds the layer as ``base_layer``) is another class and has no ``quant_method``
_O_PROJ, _QKV_PROJ, _POOLER = "RowParallelLinear", "MuseSparkQKVOGateParallelLinear", "ReplicatedLinear"


class _Stream:
    """What is known of one model: whether its configuration is the one served, the most rows a step of it has,
    whether its start-up check ran, how each row count is split, by row bucket (the rows' bit length) whether
    the ranks agreed in that check that the row-kept stretches are vLLM's (absent: not checked), and how many of
    its served steps AKLR_MUSE_ROW_STREAM=verify has logged."""

    __slots__ = (
        "checked",
        "max_rows",
        "plans",
        "served",
        "sources",
        "verdicts",
        "verified",
        "weights",
        "weights_verdicts",
    )

    def __init__(self) -> None:
        self.served = False
        self.max_rows = 0
        self.checked = False
        self.plans: dict[int, Rows | None] = {}
        self.verdicts: dict[int, bool] = {}
        self.verified = 0
        # unless AKLR_MUSE_ROW_WEIGHTS=0: each layer's (QKV, o_proj) weights of all the ranks, and by row bucket
        # whether the ranks agreed that the stretches computed with them are vLLM's
        self.weights: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self.weights_verdicts: dict[int, bool] = {}
        # what the copies were gathered from: (projection, its weight, the weight's _stamp)
        self.sources: list[tuple[object, torch.Tensor, tuple]] = []


# the attribute of a model that holds its _Stream
_STREAM = "_aklr_muse_row_stream"
# id(a layer's MoE runner) -> the partial its final reduce left as it is, while that layer's experts run by rows
_LEFT: dict[int, torch.Tensor | None] = {}


class Rows:
    """A step's ``n`` rows over the TP ranks: rank r owns rows ``r * per .. r * per + per - 1`` (the last rank's
    past ``n`` are zero padding). A rank's rows of a tensor are those ``per`` rows."""

    __slots__ = ("aiter", "n", "per", "rank", "tp")

    def __init__(self, n: int, tp, aiter) -> None:
        self.n = n
        self.per = -(-n // _TP_SIZE)
        self.rank = tp.rank_in_group
        self.tp = tp
        self.aiter = aiter

    @property
    def padded(self) -> int:
        return self.per * _TP_SIZE

    def own(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows of ``x``, which every rank holds whole."""
        start = self.rank * self.per
        if start + self.per <= self.n:
            return x.narrow(0, start, self.per)
        out = x.new_zeros((self.per, *x.shape[1:]))
        if start < self.n:
            out[: self.n - start] = x[start:]
        return out

    def blocks(self, partial: torch.Tensor) -> int | None:
        """The fewest equal blocks of the columns of ``partial`` (contiguous, ``padded`` rows) of which aiter's
        reduce-scatter takes one, or None where it takes none of _SCATTER_BLOCKS'."""
        rows, width = partial.shape
        for count in _SCATTER_BLOCKS:
            # blocks of a multiple of eight columns: with the rows a multiple of the eight ranks, a block that
            # is within aiter's size cap also has the element count aiter's kernel packs, at any row count
            if width % (count * _TP_SIZE):
                break
            # a block's shape on the partial's own memory: aiter's gate reads the size and the layout only
            block = partial.view(-1)[: rows * (width // count)].view(rows, width // count)
            if self.aiter.should_custom_rs(block, 0):
                return count
        return None

    def scatter(self, partial: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the ranks' sum of ``partial`` (each rank's own [n, width]): aiter's reduce-scatter,
        over the fewest equal blocks of the columns aiter takes where the whole is past its size cap. The start-up
        check agreed on every rank that the bucket's rows have such a split."""
        if self.padded != self.n:
            padded = partial.new_zeros((self.padded, partial.shape[1]))
            padded[: self.n] = partial
            partial = padded
        partial = partial.contiguous()
        count = self.blocks(partial)
        if count is None:
            raise RuntimeError(
                f"aklr Muse Spark row stream: aiter's reduce-scatter takes no split of a {tuple(partial.shape)} "
                "partial, which the start-up check found it to take"
            )
        if count == 1:
            return self._scatter(partial)
        width = partial.shape[1] // count
        return torch.cat(
            [
                self._scatter(partial[:, at : at + width].contiguous())
                for at in range(0, partial.shape[1], width)
            ],
            dim=1,
        )

    def _scatter(self, partial: torch.Tensor) -> torch.Tensor:
        out = partial.new_empty((self.per, partial.shape[1]))
        self.aiter.custom_reduce_scatter(partial, out, 0)
        return out

    def gather(self, rows: torch.Tensor) -> torch.Tensor:
        """The whole [n, width] from every rank's rows: aiter's all-gather where it takes the rows (past its size
        cap alone, called directly up to the size it measured faster at: _all_gather), else vLLM's."""
        return _all_gather(self.tp, rows, 0)[: self.n]

    def columns(self, mine: torch.Tensor) -> torch.Tensor:
        """All-to-all by columns: ``mine`` is this rank's rows of a tensor with a block of ``width`` columns for each
        rank ([per, 8 * width]); returns this rank's block of every rank's rows, [n, width]."""
        width = mine.shape[1] // _TP_SIZE
        blocks = mine.contiguous().view(self.per, _TP_SIZE, width).transpose(0, 1).contiguous()
        out = mine.new_empty((self.padded, width))
        self._exchange(blocks, [out[r * self.per : (r + 1) * self.per] for r in range(_TP_SIZE)])
        return out[: self.n]

    def rows(self, whole: torch.Tensor) -> torch.Tensor:
        """All-to-all by rows: ``whole`` is this rank's own [n, width] (its heads' output for every row); returns
        this rank's rows of every rank's, side by side by rank: [per, 8 * width]."""
        if self.padded != self.n:
            padded = whole.new_zeros((self.padded, whole.shape[1]))
            padded[: self.n] = whole
            whole = padded
        whole = whole.contiguous()  # the communicator sends a tensor's memory as it lies
        out = whole.new_empty((_TP_SIZE, self.per, whole.shape[1]))
        self._exchange([whole[r * self.per : (r + 1) * self.per] for r in range(_TP_SIZE)], list(out))
        return out.transpose(0, 1).reshape(self.per, -1)

    def _exchange(self, sends, receives) -> None:
        """``sends[r]`` to rank r and ``receives[r]`` from rank r, every rank at once: vLLM's TP communicator's
        grouped send and receive."""
        import torch.distributed as dist

        receives[self.rank].copy_(sends[self.rank])
        ops = []
        for peer in range(_TP_SIZE):
            if peer != self.rank:
                # what vLLM's communicator reads of a P2POp
                ops.append(SimpleNamespace(op=dist.isend, tensor=sends[peer], group_peer=peer))
                ops.append(SimpleNamespace(op=dist.irecv, tensor=receives[peer], group_peer=peer))
        self.tp.device_communicator.batch_isend_irecv(ops)


def verifying() -> bool:
    """Whether a served step is also to run vLLM's forward (AKLR_MUSE_ROW_STREAM=verify)."""
    return env.AKLR_MUSE_ROW_STREAM == "verify"


def weights_changed(model) -> None:
    """The weights of ``model`` (the model vLLM's worker runs, which holds Muse Spark's text model) are being
    replaced (a reload, a weight transfer, a reset): the copies of the other ranks' attention weights are of the
    old ones, and are dropped for good. vLLM makes the call this stands behind on every worker between the same
    two steps, so every rank drops them alike."""
    for module in model.modules():
        stream = getattr(module, _STREAM, None)
        if stream is not None:
            _drop_weights(stream, "the model's weights are being replaced")


def _drop_weights(stream: _Stream, why: str) -> None:
    if stream.weights is None:
        return
    stream.weights, stream.sources = None, []
    stream.weights_verdicts.clear()
    _LOGGER.warning(
        "aklr Muse Spark: %s; the copies of the other ranks' attention weights are dropped and the row-kept "
        "attention keeps its all-gather and reduce-scatter",
        why,
    )


def sampled(ours):
    """Under AKLR_MUSE_ROW_STREAM=verify: what is kept of a served step's row-kept result while vLLM's forward of
    the step runs: the output, and every _VERIFY_STRIDE-th row of each hidden state for the drafter."""
    if isinstance(ours, tuple):
        return ours[0], [state[::_VERIFY_STRIDE].clone() for state in ours[1]]
    return ours


def compared(model, ours, theirs):
    """Under AKLR_MUSE_ROW_STREAM=verify: logs how far a served step's row-kept result (``ours``, as ``sampled``
    kept it) is from vLLM's forward of the same step (``theirs``), for the first served steps of ``model``, and
    returns ``theirs``."""
    stream = getattr(model, _STREAM)
    if stream.verified < _VERIFY_LINES:
        stream.verified += 1
        out, their_out = (ours[0], theirs[0]) if isinstance(ours, tuple) else (ours, theirs)
        states = zip(ours[1], (s[::_VERIFY_STRIDE] for s in theirs[1])) if isinstance(ours, tuple) else ()
        _LOGGER.warning(
            "aklr Muse Spark row stream verify: %d rows; output %s; hidden states for the drafter %s",
            out.shape[0],
            _distance(out, their_out),
            ", ".join(_distance(a, b) for a, b in states) or "none",
        )
    return theirs


def _distance(ours: torch.Tensor, theirs: torch.Tensor) -> str:
    """Relative L2 distance, and the share of rows outside the start-up check's bound, a block of rows at a time.
    In float64: the squares of finite float32 values overflow float32. A row with a value that is not finite on
    either side is outside the bound and is left out of the distance, which then says how many such rows it left."""
    if ours.shape != theirs.shape:
        return f"shape {tuple(ours.shape)} against {tuple(theirs.shape)}"
    squared = total = 0.0
    outside = unbounded = 0
    for start in range(0, ours.shape[0], _CHECK_ROWS):
        a, b = ours[start : start + _CHECK_ROWS].double(), theirs[start : start + _CHECK_ROWS].double()
        finite = (a.isfinite() & b.isfinite()).all(-1)
        unbounded += int((~finite).sum().item())
        a, b = a[finite], b[finite]
        squared += (a - b).square().sum().item()
        total += b.square().sum().item()
        rms = b.square().mean(-1, keepdim=True).sqrt()
        outside += int((((a - b).abs() > 2.0**-7 * b.abs() + 2.0**-5 * rms).any(-1)).sum().item())
    distance = math.sqrt(squared / total) if total > 0 else (0.0 if squared == 0 else math.inf)
    said = f"rel. L2 {distance:.3e}, rows outside the bound {outside + unbounded}/{ours.shape[0]}"
    return f"{said} ({unbounded} with values that are not finite)" if unbounded else said


def _plan(stream: _Stream, n: int) -> Rows | None:
    """How ``n`` rows are split, or None where vLLM's TP group is not eight ranks with aiter's collectives."""
    if n in stream.plans:
        return stream.plans[n]
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    aiter = _aiter(tp)
    plan = Rows(n, tp, aiter) if tp.world_size == _TP_SIZE and aiter is not None else None
    stream.plans[n] = plan
    return plan


def _served_model(model) -> bool:
    """Whether ``model`` is Muse Spark's text model as the row-kept forward mirrors it: one pipeline stage, no
    monokernel, every layer a gated attention with a row-parallel ``o_proj`` and an MoE between a replicated pooler
    and unpooler, not sequence-parallel, of a hidden size ROW_STREAM_ROWS has. The projections the row-kept layer
    calls (QKV, ``o_proj``, the pooler, the unpooler) are vLLM's own classes: under ``--enable-lora`` a targeted
    one is a wrapper, whose adapter the layer's GEMM alone would drop."""
    ok = (
        type(model).__name__ == "MuseSparkModel"
        and getattr(model, "mono", None) is None
        and getattr(model, "fuse_across_layers", False)
        and model.start_layer == 0
        and model.end_layer == len(model.layers)
        and len(model.layers) > 0
    )
    for layer in model.layers if ok else ():
        attn, moe = getattr(layer, "self_attn", None), getattr(layer, "feed_forward", None)
        o_proj = getattr(attn, "o_proj", None)
        if not (
            type(layer).__name__ == "MuseSparkDecoderLayer"
            and getattr(layer, "is_moe_layer", False)
            and layer.hidden_size in ROW_STREAM_ROWS
            and layer.residual_dtype == torch.float32
            and layer.default_dtype == torch.bfloat16
            and attn.fuse_o_norm_gate
            and _vllms_own(o_proj, _O_PROJ)
            and _vllms_own(getattr(attn, "qkv_proj", None), _QKV_PROJ)
            and o_proj.input_is_parallel
            and o_proj.reduce_results
            and o_proj.tp_size == _TP_SIZE
            and o_proj.bias is None
            and type(moe).__name__ == "MuseSparkMoE"
            and not moe.is_sequence_parallel
            and moe.ep_size == _TP_SIZE
            and _vllms_own(moe.pooler, _POOLER)
            and _vllms_own(moe.unpooler, _POOLER)
            and moe.pooler.bias is None
            and moe.unpooler.bias is None
        ):
            return False
    return ok


def _vllms_own(layer, name: str) -> bool:
    """Whether ``layer`` is vLLM's linear layer of the class ``name`` itself: not a LoRA wrapper of one."""
    return type(layer).__name__ == name and not hasattr(layer, "base_layer")


def forward(model, input_ids, positions, intermediate_tensors, inputs_embeds, linear):
    """``MuseSparkModel.forward`` with the stream kept by rows, or None where vLLM's own forward runs: a step below
    ROW_STREAM_ROWS' rows, a graph capture, another configuration, a row bucket the start-up check did not pass. In
    vLLM's memory profile run (a forward without attention) it runs that check and returns None. ``linear(layer,
    rows)`` is vLLM's own projection of the pooler or unpooler ``layer``."""
    if env.AKLR_MUSE_ROW_STREAM == "0" or intermediate_tensors is not None:
        return None
    ids = inputs_embeds if inputs_embeds is not None else input_ids
    if ids is None or positions is None:
        return None
    n = ids.shape[0]
    if n != positions.shape[0] or torch.cuda.is_current_stream_capturing():
        return None
    stream = getattr(model, _STREAM, None)
    if stream is None:
        stream = _Stream()
        setattr(model, _STREAM, stream)
        stream.served = _served_model(model)
        if stream.served:
            # vLLM's own record of the most rows a step has, which its experts' buffers are sized by
            manager = getattr(model.layers[0].feed_forward.experts, "expert_map_manager", None)
            stream.max_rows = getattr(manager, "max_num_batched_tokens", 0)
    if not stream.served:
        return None
    hidden = model.layers[0].hidden_size
    first_rows = ROW_STREAM_ROWS[hidden]
    if n < first_rows or n > stream.max_rows:
        return None
    vllm = sys.modules[_MODEL]
    from vllm.forward_context import get_forward_context

    context = get_forward_context()
    if context.attn_metadata is None:
        # vLLM's memory profile run. Where vLLM names the MoE layers by their order in the forward
        # (all_moe_layers), the check's extra passes over the layers would break that order: not checked.
        if not stream.checked and getattr(context, "all_moe_layers", None) is None:
            stream.checked = True
            _check_buckets(vllm, model, stream, first_rows, ids.device, linear)
        return None
    if stream.verdicts.get(n.bit_length()) is not True:
        return None
    rows = _plan(stream, n)
    if rows is None:
        return None
    weights = None
    if (
        n >= ROW_WEIGHTS_ROWS.get(hidden, n + 1)
        and stream.weights_verdicts.get(n.bit_length())
        and env.AKLR_MUSE_ROW_WEIGHTS
        and _current(stream)
    ):
        weights = stream.weights
    return _by_rows(vllm, model, rows, input_ids, positions, inputs_embeds, linear, weights)


def _aiter(tp):
    """aiter's collectives on vLLM's TP communicator, or None."""
    comm = getattr(tp, "device_communicator", None)
    return getattr(comm, "aiter_ar_comm", None) if getattr(comm, "use_aiter_tp_all_gather", False) else None


def _all_gather(tp, rows: torch.Tensor, dim: int) -> torch.Tensor:
    """The ranks' ``rows`` one after the other along ``dim``: aiter's all-gather where vLLM's TP communicator has
    it for them; past aiter's size cap alone (it takes one row of them), aiter's copy-in all-gather up to the
    measured size; else vLLM's."""
    aiter = _aiter(tp)
    if aiter is not None and aiter.should_custom_ag(rows):
        out = aiter.custom_all_gather(rows, dim=dim)
        if out is not None:
            return out
    elif (
        aiter is not None
        and rows.nbytes <= _AITER_GATHER_BYTES
        and rows.nbytes % 16 == 0
        and rows.is_contiguous()
        and aiter.should_custom_ag(rows[:1])
    ):
        return aiter.all_gather_unreg(rows, dim=dim)
    return tp.all_gather(rows, dim)


def leave_unreduced(runner, states: torch.Tensor, trunc_size, output_is_reduced) -> torch.Tensor | None:
    """For the route of the MoE runner's final reduce: ``states`` as it is while the experts of a row-kept layer
    run on ``runner`` and vLLM would all-reduce it here (the layer reduce-scatters it by rows); else None."""
    if id(runner) not in _LEFT:
        return None
    config = runner.moe_config
    reduced = runner._fused_output_is_reduced if output_is_reduced is None else output_is_reduced
    if (
        trunc_size is not None
        or reduced
        or config.is_sequence_parallel
        or config.skip_final_all_reduce
        or not (config.tp_size > 1 or config.ep_size > 1)
        or states.dim() != 2
        or states.dtype != torch.bfloat16
        or not states.is_contiguous()
    ):
        return None
    _LEFT[id(runner)] = states
    return states


def _experts_partial(moe, hidden: torch.Tensor, logits: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """vLLM's experts on all the rows; this rank's partial of their finalized output and True, or, where the runner
    reduced it itself, the ranks' sum and False."""
    runner = moe.experts
    _LEFT[id(runner)] = None
    try:
        out = runner(hidden_states=hidden, router_logits=logits)
        return out, _LEFT[id(runner)] is out
    finally:
        del _LEFT[id(runner)]


def _expanded(vllm, moe, pooled: torch.Tensor) -> torch.Tensor:
    """The experts' input from the pooled rows, as ``MuseSparkMoE._pool`` makes it after its pooler."""
    norm = moe.pre_expert_norm
    if norm is None:
        return pooled
    if moe._experts_take_expanded_input and pooled.is_contiguous():
        return vllm.fused_rmsnorm_expand(
            pooled,
            norm.weight if norm.has_weight else None,
            norm.variance_epsilon,
            norm.fused_gain_center,
            norm.applies_weight_before_norm and norm.has_weight,
            moe.top_k,
        )
    return norm(pooled)


def _attention(attn, attn_input: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """``MuseSparkAttention.forward`` up to this rank's partial of ``o_proj``: its all-reduce is left out."""
    qkv, _ = attn.qkv_proj(attn_input)
    q, k, v, og = attn._qk_norm_rope_kv_insert(qkv, positions)
    if attn.fused_qk_norm_rope_kv_insert:
        attn_output = attn.attn(q, None, None)
    else:
        attn_output = attn.attn(q, k, v)
    return _o_partial(attn, _gated(attn, attn_output, og))


def _o_partial(attn, gated: torch.Tensor) -> torch.Tensor:
    """This rank's partial of ``o_proj``: its GEMM as ``RowParallelLinear.forward`` calls it."""
    o_proj = attn.o_proj
    return o_proj.quant_method.apply(o_proj, gated, None)


def _boundary(vllm, stream, branch, post_norm, connection, pre_norm):
    """vLLM's residual boundary: ``(pre_norm(new stream) in bf16, new stream)``."""
    return vllm.norm_residual_then_norm(
        vllm.MuseSparkResidualStream(
            stream=stream, branch=branch, post_norm=post_norm, connection=connection
        ),
        pre_norm,
        out_dtype=torch.bfloat16,
    )


def _blended(vllm, stream, branch, layer) -> torch.Tensor:
    """The stream after ``layer``'s FFN boundary, as vLLM hands it to a drafter that reads hidden states."""
    return vllm.norm_then_gated_residual(
        vllm.MuseSparkResidualStream(
            stream=stream, branch=branch, post_norm=layer.post_ffn_norm, connection=layer.add_ffn
        )
    )


def _projected(layer, weight: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``x`` through ``layer``'s own GEMM (vLLM's linear method) with ``weight``, all the ranks' weights of it."""
    return layer.quant_method.apply(SimpleNamespace(weight=weight), x, None)


def _attention_rows(
    attn, weights, rows: Rows, attn_input: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """``MuseSparkAttention.forward`` from this rank's rows of its input to this rank's rows of its output, with all
    the ranks' QKV and ``o_proj`` weights: QKV of the rank's rows for every rank's heads, an all-to-all, the
    attention of this rank's heads on all the rows as vLLM runs it, an all-to-all of its gated output, and the
    whole ``o_proj`` on the rank's rows."""
    qkv_all, o_all = weights
    qkv = rows.columns(_projected(attn.qkv_proj, qkv_all, attn_input))
    q, k, v, og = attn._qk_norm_rope_kv_insert(qkv, positions)
    if attn.fused_qk_norm_rope_kv_insert:
        attn_output = attn.attn(q, None, None)
    else:
        attn_output = attn.attn(q, k, v)
    return _projected(attn.o_proj, o_all, rows.rows(_gated(attn, attn_output, og)))


def _gated(attn, attn_output: torch.Tensor, og: torch.Tensor) -> torch.Tensor:
    """The attention's output through its gated O-norm, as ``MuseSparkAttention.back`` hands it to ``o_proj``."""
    vllm = sys.modules[_MODEL]
    gated = vllm.rms_norm_gated(
        attn_output.reshape(-1, attn.num_heads, attn.head_dim),
        og.reshape(-1, attn.num_heads, attn.head_dim),
        None,
        None,
        "sigmoid",
        eps=attn.rms_norm_eps,
    )
    return gated.view(-1, attn.num_heads * attn.head_dim)


def _by_rows(vllm, model, rows: Rows, input_ids, positions, inputs_embeds, linear, weights=None):
    """``MuseSparkModel.forward`` on this rank's rows of the stream; with ``weights`` (each layer's QKV and
    ``o_proj`` weights of all the ranks) the attention's two collectives are all-to-alls of what each rank needs."""
    if inputs_embeds is not None:
        whole = inputs_embeds.to(model.residual_dtype)
    else:
        whole = model.embed_input_ids(input_ids).to(model.residual_dtype)
    aux: list[torch.Tensor] = []
    model._maybe_add_hidden_state(aux, model.start_layer, whole, None)
    stream = rows.own(whole)
    branch = previous = None
    for idx, layer in enumerate(model.layers):
        attn, moe = layer.self_attn, layer.feed_forward
        if previous is None:
            attn_input = attn.pre_qkv_proj_norm(stream, out_dtype=torch.bfloat16)
        else:
            attn_input, stream = _boundary(
                vllm, stream, branch, previous.post_ffn_norm, previous.add_ffn, attn.pre_qkv_proj_norm
            )
        if weights is None:
            attn_out = rows.scatter(_attention(attn, rows.gather(attn_input), positions))
        else:
            attn_out = _attention_rows(attn, weights[idx], rows, attn_input, positions)
        ffn_in, stream = _boundary(
            vllm, stream, attn_out, layer.post_attn_norm, layer.add_attn, layer.pre_ffn_norm
        )
        logits = rows.gather(moe._router_logits(ffn_in))
        pooled = rows.gather(linear(moe.pooler, ffn_in))
        out, is_partial = _experts_partial(moe, _expanded(vllm, moe, pooled), logits)
        branch = linear(moe.unpooler, rows.scatter(out) if is_partial else rows.own(out))
        previous = layer
        if idx + 1 in model.aux_hidden_state_layers:
            aux.append(rows.gather(_blended(vllm, stream, branch, layer)))
    output, _ = _boundary(vllm, stream, branch, previous.post_ffn_norm, previous.add_ffn, model.norm)
    output = rows.gather(output)
    return (output, aux) if aux else output


def _pattern(shape: tuple[int, int], dtype, device, salt: int = 0) -> torch.Tensor:
    """Rows of the start-up check's own, the same on every rank for the same ``salt``: values in [-1, 1) from the
    row and column indices."""
    row = torch.arange(shape[0], device=device, dtype=torch.int64)[:, None]
    column = torch.arange(shape[1], device=device, dtype=torch.int64)[None, :]
    mixed = (row * 2654435761 + column * 40503 + salt * 7919 + 12345) % 65521
    return (mixed.to(torch.float32) / 32760.5 - 1.0).to(dtype)


def _same(ours: torch.Tensor, theirs: torch.Tensor) -> bool:
    """Whether ``ours`` is ``theirs`` within bf16 roundings (2**-7 of each value plus 2**-5 of its row's rms), a
    block of rows at a time. In float64: the stretches are float32 or bf16, and the squares of finite values of
    either overflow float32, which would make the bound infinite and anything agree. A value that is not finite on
    either side does not agree."""
    if ours.shape != theirs.shape:
        return False
    for start in range(0, ours.shape[0], _CHECK_ROWS):
        a, b = ours[start : start + _CHECK_ROWS].double(), theirs[start : start + _CHECK_ROWS].double()
        if not (a.isfinite().all() and b.isfinite().all()):
            return False
        bound = 2.0**-7 * b.abs() + 2.0**-5 * b.square().mean(-1, keepdim=True).sqrt()
        if not ((a - b).abs() <= bound).all():
            return False
    return True


class _Check:
    """One row count of the start-up check: what differed from vLLM's, by stretch."""

    def __init__(self, rows: Rows) -> None:
        self.rows = rows
        self.failed: list[str] = []

    def same(self, what: str, layer: int, ours: torch.Tensor, theirs: torch.Tensor) -> None:
        """``ours`` (this rank's rows) against this rank's rows of ``theirs`` (all the rows)."""
        if not self.failed and not _same(ours, self.rows.own(theirs)):
            self.failed.append(f"{what} of layer {layer}")

    def gathered(self, what: str, layer: int, ours: torch.Tensor, theirs: torch.Tensor) -> None:
        """The all-gather of ``ours`` (this rank's rows) against ``theirs``: every rank's rows in their places. A
        rank whose check already failed still gathers: the others wait for its rows."""
        whole = self.rows.gather(ours)
        if not self.failed and not _same(whole, theirs):
            self.failed.append(f"{what} of layer {layer}, gathered")


def _check_buckets(vllm, model, stream: _Stream, first_rows: int, device, linear):
    """The start-up check, in vLLM's memory profile run: every row bucket from ROW_STREAM_ROWS' rows to the most
    rows a step has, at its first row count and at one that does not divide. The verdicts are the ranks' agreed
    ones, and so is whether a bucket is checked at all: a rank that cannot run the check (no plan, or a partial of
    the bucket's rows that aiter's reduce-scatter takes in no split) says so before the bucket's first collective,
    and then no rank enters one."""
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    cpu_group = tp.cpu_group
    # the rows from which a step exchanges with the weights: past the most rows of a step where it has none
    weights_rows = ROW_WEIGHTS_ROWS.get(model.layers[0].hidden_size, stream.max_rows + 1)
    # the ranks agree that each can keep rows at all before the first collective for the weights
    if (
        env.AKLR_MUSE_ROW_WEIGHTS
        and weights_rows <= stream.max_rows
        and _all_ranks(_plan(stream, first_rows) is not None, cpu_group)
    ):
        stream.weights = _all_weights(model, tp, device)
        if stream.weights is not None:
            stream.sources = [
                (proj, proj.weight, _stamp(proj.weight))
                for layer in model.layers
                for proj in (layer.self_attn.qkv_proj, layer.self_attn.o_proj)
            ]
    for bucket in range(first_rows.bit_length(), stream.max_rows.bit_length() + 1):
        first = max(first_rows, 1 << (bucket - 1))
        last = min(stream.max_rows, (1 << bucket) - 1)
        # the bucket's steps with the weights are checked at their own first row count too
        weights_first = max(first, weights_rows) if stream.weights is not None else last + 1
        counts = {first, min(first + _CHECK_ODD_ROWS, last)}
        if weights_first <= last:
            counts |= {weights_first, min(weights_first + _CHECK_ODD_ROWS, last)}
        failed: list[str] = []
        with_weights: list[str] = []
        here = _usable(model, stream, last, device)
        usable = _all_ranks(here, cpu_group)
        for count in sorted(counts) if usable else ():
            check, weights_check = _Check(_plan(stream, count)), _Check(_plan(stream, count))
            weights = stream.weights if count >= weights_first else None
            _checked(vllm, model, check.rows, check, device, linear, weights, weights_check)
            failed += [f"{what} at {count} rows" for what in check.failed]
            with_weights += [f"{what} at {count} rows" for what in weights_check.failed]
        for count in _weights_counts(weights_first, last, counts) if usable else ():
            weights_check = _Check(_plan(stream, count))
            _checked_weights(model, weights_check, stream.weights, device)
            with_weights += [f"{what} at {count} rows" for what in weights_check.failed]
        agreed = usable and _all_ranks(not failed, cpu_group)
        stream.verdicts[bucket] = agreed
        if weights_first <= last:
            stream.weights_verdicts[bucket] = agreed and _all_ranks(not with_weights, cpu_group)
            _LOGGER.warning(
                "aklr Muse Spark: eager steps of %d to %d rows %s",
                weights_first,
                last,
                "exchange QKV and the attention's output by all-to-all, with every rank's weights"
                if stream.weights_verdicts[bucket]
                else f"keep the attention's all-gather and reduce-scatter (here: {'; '.join(with_weights) or 'agreed'})",
            )
        # warnings, so that the lines show at any vLLM log level: once a row bucket and process
        if agreed:
            _LOGGER.warning(
                "aklr Muse Spark: eager steps of %d to %d rows keep the residual stream by rows across the TP ranks",
                first,
                last,
            )
        elif not usable:
            _LOGGER.warning(
                "aklr Muse Spark: steps of %d to %d rows stay on vLLM's forward: on some TP rank vLLM's TP group is "
                "not eight ranks with aiter's collectives, or aiter's reduce-scatter takes no split of a partial "
                "of these rows (here: %s)",
                first,
                last,
                "usable" if here else "not usable",
            )
        else:
            _LOGGER.warning(
                "aklr Muse Spark: the stream kept by rows differs from vLLM's on some TP rank at %d to %d rows "
                "(here: %s); steps of these rows stay on vLLM's forward",
                first,
                last,
                "; ".join(failed) or "agreed",
            )
    if stream.weights is not None and not any(stream.weights_verdicts.values()):
        stream.weights, stream.sources = None, []  # no row bucket uses them


def _weights_counts(first: int, last: int, checked: set[int]) -> list[int]:
    """The further row counts of ``first`` to ``last`` at which the stretches with the weights are checked. The two
    wide GEMMs (a rank's rows by all the ranks' QKV or ``o_proj`` weight) are shapes vLLM does not call, and
    aiter's tuned table picks their kernel by the rows a rank multiplies: a tuned row count, one padded up to it,
    or its default. So beside the bucket's first row count and one that does not divide, the quarters of the
    bucket up to its last row count, where a rank multiplies the most rows."""
    counts = {
        first + (last - first) * step // _WEIGHTS_CHECK_STEPS for step in range(1, _WEIGHTS_CHECK_STEPS + 1)
    }
    return sorted(counts - checked) if first <= last else []


def _checked_weights(model, check: _Check, weights, device) -> None:
    """The two stretches with the weights at one more row count, each layer's against vLLM's on rows of the
    check's own: QKV of all the rows for this rank's heads against QKV of the rank's rows for every rank's heads
    and the all-to-all; the ranks' sum of the ``o_proj`` partials against the all-to-all of the gated output and
    the whole ``o_proj`` on the rank's rows."""
    rows = check.rows
    for idx, layer in enumerate(model.layers):
        attn = layer.self_attn
        attn_input = _pattern((rows.n, layer.hidden_size), torch.bfloat16, device, salt=idx)
        theirs, _ = attn.qkv_proj(attn_input)
        got = rows.columns(_projected(attn.qkv_proj, weights[idx][0], rows.own(attn_input)))
        if not check.failed and not _same(got, theirs):
            check.failed.append(f"QKV of layer {idx}")
        gated = _pattern(
            (rows.n, attn.num_heads * attn.head_dim), torch.bfloat16, device, salt=1 + idx + 97 * rows.rank
        )
        got = _projected(attn.o_proj, weights[idx][1], rows.rows(gated))
        check.same("the all-to-all and o_proj", idx, got, _reduced(rows, _o_partial(attn, gated)))


def _stamp(weight: torch.Tensor) -> tuple:
    """What a weight shows of a change that did not come through weights_changed: its memory and its version
    (None for a tensor that counts none, i.e. one made in inference mode). It does not show a write through
    ``.data`` or one in inference mode, which is how vLLM's loaders write: those come through weights_changed."""
    try:
        version = weight._version
    except RuntimeError:
        version = None
    return weight.data_ptr(), version


def _current(stream: _Stream) -> bool:
    """Whether the copies are still of the model's weights as far as the weights show (the second guard, behind
    weights_changed): every QKV and ``o_proj`` weight is the tensor, the memory and the version it was gathered
    from. The first step that finds one changed drops the copies for good."""
    if stream.weights is None:
        return False
    if all(proj.weight is weight and _stamp(weight) == stamp for proj, weight, stamp in stream.sources):
        return True
    _drop_weights(stream, "the model's attention weights changed since start-up")
    return False


def _kv_budget(device) -> int:
    """What vLLM's memory budget leaves for the KV cache on this rank as the profile run starts:
    ``gpu_memory_utilization`` of the device's memory less what is in use on it, or, where the server fixes the KV
    cache's size (``--kv-cache-memory-bytes``, which sets that budget aside), the free memory less that size. vLLM
    sizes the KV cache after the profile run from the same budget, so the copies come out of it one for one."""
    from vllm.config import get_current_vllm_config_or_none

    cache = getattr(get_current_vllm_config_or_none(), "cache_config", None)
    free, total = torch.cuda.mem_get_info(device)
    fixed = getattr(cache, "kv_cache_memory_bytes", None)
    if fixed:
        return free - fixed
    utilization = getattr(cache, "resolved_gpu_memory_utilization", None)
    if utilization is None:
        utilization = getattr(cache, "gpu_memory_utilization", None)
    if utilization is None:
        return free
    return int(utilization * total) - (total - free)


def _plain(proj, name: str) -> bool:
    """Whether ``proj`` is vLLM's linear layer of the class ``name`` with a plain bf16 weight its GEMM takes whole:
    no LoRA wrapper (its ``weight`` is the base layer's, and the copies would drop the adapter), vLLM's
    unquantized linear method (a quantized one's weight is not the matrix), no bias."""
    return (
        _vllms_own(proj, name)
        and type(getattr(proj, "quant_method", None)).__name__ == _LINEAR_METHOD
        and getattr(proj, "bias", None) is None
        and isinstance(getattr(proj, "weight", None), torch.Tensor)
        and proj.weight.dim() == 2
        and proj.weight.dtype == torch.bfloat16
    )


def _all_weights(model, tp, device) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
    """Each layer's QKV weight for every rank's heads (the ranks' rows one after the other) and whole ``o_proj``
    weight (the ranks' columns side by side), all-gathered: the size of the model's attention weights over all the
    ranks (the rank's own eighth is in them again), taken in the profile run, before vLLM sizes the KV cache. None,
    on every rank, where a layer's projections are not plain weights of vLLM's unquantized linear method (_plain),
    the TP communicator has no grouped send and receive, or the copies are more than 1/_WEIGHTS_SHARE of what
    vLLM's memory budget leaves for the KV cache on some rank (_kv_budget)."""
    pairs = [(layer.self_attn.qkv_proj, layer.self_attn.o_proj) for layer in model.layers]
    pynccl = getattr(tp.device_communicator, "pynccl_comm", None)
    plain = (
        (pynccl is not None and not getattr(pynccl, "disabled", False))
        and all(_plain(qkv, _QKV_PROJ) and _plain(o, _O_PROJ) for qkv, o in pairs)
        and not any(getattr(qkv, "gather_output", False) for qkv, _ in pairs)
    )
    needed = _TP_SIZE * sum(qkv.weight.nbytes + o.weight.nbytes for qkv, o in pairs) if plain else 0
    budget = _kv_budget(device) if plain else 0
    if not _all_ranks(plain and needed * _WEIGHTS_SHARE <= budget, tp.cpu_group):
        _LOGGER.warning(
            "aklr Muse Spark: the other ranks' attention weights are not taken (here: %s); the row-kept attention "
            "keeps its all-gather and reduce-scatter",
            f"{needed / 2**30:.1f} GiB of the {budget / 2**30:.1f} GiB vLLM's memory budget leaves for the KV cache"
            if plain
            else "the projections or the TP communicator are not the ones the exchange is written for",
        )
        return None
    weights = [
        (tp.all_gather(qkv.weight.detach(), 0), tp.all_gather(o.weight.detach(), 1)) for qkv, o in pairs
    ]
    _LOGGER.warning(
        "aklr Muse Spark: every rank's QKV and o_proj weights are held for the row-kept stream: %.1f GiB on this rank",
        needed / 2**30,
    )
    return weights


def _usable(model, stream: _Stream, n: int, device) -> bool:
    """Whether this rank can keep a step of ``n`` rows by rows: a plan (eight ranks, aiter's collectives), and a
    split of both partials of a layer, the attention's and the MoE's, that aiter's reduce-scatter takes. A block
    aiter takes at ``n`` rows it takes at fewer (it is smaller, and laid out alike), so the last row count of a
    bucket answers for the bucket."""
    rows = _plan(stream, n)
    if rows is None:
        return False
    widths = {layer.hidden_size for layer in model.layers}
    widths |= {layer.feed_forward.unpooler.weight.shape[1] for layer in model.layers}
    return all(
        rows.blocks(torch.empty((rows.padded, width), dtype=torch.bfloat16, device=device)) is not None
        for width in sorted(widths)
    )


def _reduced(rows: Rows, partial: torch.Tensor) -> torch.Tensor:
    """The ranks' sum of ``partial`` on all the rows, for the start-up check: vLLM's all-reduce where that is
    aiter's (the float32 sum, rounded once); where vLLM's goes through RCCL, which rounds the sum to bf16 at every
    hop, the float32 sum itself: all-reduced in float32, then rounded."""
    from vllm.distributed import tensor_model_parallel_all_reduce

    if rows.aiter.should_custom_ar(partial):
        return tensor_model_parallel_all_reduce(partial)
    return tensor_model_parallel_all_reduce(partial.float()).to(partial.dtype)


def _checked(
    vllm, model, rows: Rows, check: _Check, device, linear, weights=None, weights_check=None
) -> None:
    """Every layer's stretches as vLLM computes them on all the rows and, beside each, by rows from the same
    inputs, compared on this rank's rows (and gathered, where the rows are gathered). On rows of the check's own:
    a stream from a pattern, and in place of the attention's output (the profile run has none) a pattern through
    this rank's ``o_proj``. It writes nothing the model keeps."""
    n = rows.n
    stream = _pattern((n, model.layers[0].hidden_size), model.residual_dtype, device)
    branch = previous = None
    for idx, layer in enumerate(model.layers):
        attn, moe = layer.self_attn, layer.feed_forward
        # the FFN boundary of the layer before and this layer's input norm; by rows: the same, then an all-gather
        if previous is None:
            attn_input = attn.pre_qkv_proj_norm(stream, out_dtype=torch.bfloat16)
            ours = attn.pre_qkv_proj_norm(rows.own(stream), out_dtype=torch.bfloat16)
        else:
            ours, _ = _boundary(
                vllm,
                rows.own(stream),
                rows.own(branch),
                previous.post_ffn_norm,
                previous.add_ffn,
                attn.pre_qkv_proj_norm,
            )
            attn_input, stream = _boundary(
                vllm, stream, branch, previous.post_ffn_norm, previous.add_ffn, attn.pre_qkv_proj_norm
            )
        check.same("the input norm", idx, ours, attn_input)
        if idx == 0:  # where the gathered rows land does not depend on the layer
            check.gathered("the input norm", idx, ours, attn_input)
        if weights is not None:
            # QKV of all the rows for this rank's heads; with weights: of the rank's rows for every rank's heads,
            # then the all-to-all
            theirs, _ = attn.qkv_proj(attn_input)
            got = rows.columns(_projected(attn.qkv_proj, weights[idx][0], ours))
            if not weights_check.failed and not _same(got, theirs):
                weights_check.failed.append(f"QKV of layer {idx}")
        # this rank's partial of o_proj, its all-reduce and the boundary; by rows: reduce-scatter, the boundary
        gated = _pattern(
            (n, attn.num_heads * attn.head_dim), torch.bfloat16, device, salt=1 + idx + 97 * rows.rank
        )
        partial = _o_partial(attn, gated)
        reduced = _reduced(rows, partial)
        if weights is not None:
            # with weights: the all-to-all of the gated output, then the whole o_proj on the rank's rows
            got = _projected(attn.o_proj, weights[idx][1], rows.rows(gated))
            weights_check.same("the all-to-all and o_proj", idx, got, reduced)
        ours_in, ours_stream = _boundary(
            vllm,
            rows.own(stream),
            rows.scatter(partial),
            layer.post_attn_norm,
            layer.add_attn,
            layer.pre_ffn_norm,
        )
        ffn_in, stream = _boundary(
            vllm,
            stream,
            reduced,
            layer.post_attn_norm,
            layer.add_attn,
            layer.pre_ffn_norm,
        )
        check.same("the attention's reduce and boundary", idx, ours_in, ffn_in)
        check.same("the stream after the attention", idx, ours_stream, stream)
        # the router and the pooler; by rows: on the rows, then all-gathers
        kept = rows.own(ffn_in)
        logits = moe._router_logits(ffn_in)
        pooled, _ = moe.pooler(ffn_in)
        for what, ours, theirs in (
            ("the router", moe._router_logits(kept), logits),
            ("the pooler", linear(moe.pooler, kept), pooled),
        ):
            check.same(what, idx, ours, theirs)
            if idx == 0:
                check.gathered(what, idx, ours, theirs)
        # the experts once, then their all-reduce and the unpooler; by rows: reduce-scatter, the unpooler on the rows
        out, is_partial = _experts_partial(moe, _expanded(vllm, moe, pooled), logits)
        if is_partial:
            ours = linear(moe.unpooler, rows.scatter(out))
            out = _reduced(rows, out)
        else:
            ours = linear(moe.unpooler, rows.own(out))
        branch, _ = moe.unpooler(out)
        check.same("the MoE's reduce and unpooler", idx, ours, branch)
        previous = layer
        if idx + 1 in model.aux_hidden_state_layers:
            state = _blended(vllm, stream, branch, layer)
            ours = _blended(vllm, rows.own(stream), rows.own(branch), layer)
            check.same("the hidden state for the drafter", idx, ours, state)
            check.gathered("the hidden state for the drafter", idx, ours, state)
    ours, _ = _boundary(
        vllm, rows.own(stream), rows.own(branch), previous.post_ffn_norm, previous.add_ffn, model.norm
    )
    output, _ = _boundary(vllm, stream, branch, previous.post_ffn_norm, previous.add_ffn, model.norm)
    check.same("the output norm", len(model.layers), ours, output)
    check.gathered("the output norm", len(model.layers), ours, output)
