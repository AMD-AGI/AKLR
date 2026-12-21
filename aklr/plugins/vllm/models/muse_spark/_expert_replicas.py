# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's routed experts under TP with expert parallelism, with the next rank's experts on each rank too.

What vLLM runs. Under expert parallelism a rank holds its own experts (Muse Spark under TP8: 32 of a layer's 256)
and computes the step's routes to them. A rank's time in a layer's experts is the weights it reads: about 4 us for
each of its experts that some row routes to (27 MB of MXFP4 weights), whatever the routes. A step's routes fall
unevenly on the ranks' experts: over a layer, the busiest rank has 1.7 times the mean's experts to read at 8 rows
and 1.3 times at 64 (the busiest rank differs from layer to layer), and every layer's all-reduce waits for it.

What this holds. Every rank also holds the routed experts' weights of the next rank of the ring (rank r those of
rank r + 1): as much again as its own (Muse Spark: 0.86 GB a layer, 47.8 GiB over the 60 MXFP4 layers). A kernel
that finds them on a layer's ``w13_weight`` (``ATTRIBUTE``) shares the step's routed experts out between each rank
and the rank before it, from the routes alone, which every rank has alike (``moe_block``'s ``layout.share``): each
routed expert is still computed by exactly one rank, with its owner's weights, and that rank finalizes its routes.
What a step computes is unchanged but for which rank's partial sum a route is rounded in. A prefill step's kernel
(``muse_spark_moe_owned``) shares the step's routes out by whole experts the same way; the route then parks the
step's own mask of the experts the rank wrote (``computed``) for the finalize.

The weights are all-gathered in the model's post-load hook (before vLLM sizes the KV cache, as
``_shard_attention`` gathers the attention's), and only where a kernel will read them (one of the experts' ops is
served on every rank by a kernel that does: ``readers``), on every rank they are at most a third of what vLLM's
memory budget leaves for the KV cache, every rank owns the same number of experts and the ranks' expert masks split
the experts between them. The ranks exchange what each found (the layers, their bytes, the ops) before any gather.
Each replica is checked against its owner's weights by a checksum the ranks exchange. A later call of the hook (a
reload, a weight update) refills them in place; replicas that cannot be refilled are dropped before any kernel
was launched with them. After, they stay (a captured graph replays launches that read them), the update stops and
every step raises until a later load refills them (``_lost``, ``stopped``): vLLM's worker answers a failed update
and serves on, and a step computed then would be of the owners' new weights and the replicas' old ones.

This is a route with no op behind it: it has no contract and no ``aklr validate``, and the ops' contracts state
what their kernels compute without replicas, which is all that validation runs. What a kernel does with them is
checked in the server at the first eager call of each row count: by the MoE block for itself (``moe_block``), here
for ``muse_spark_moe`` and ``muse_spark_moe_owned`` (``shared``); a row count whose check fails is served with
each rank's own experts from then on. ``AKLR_DISABLE=muse_spark_expert_replicas@1.0`` turns the route off (the id
names it for that alone)."""

from __future__ import annotations

import hashlib
import logging
import sys
from collections.abc import Callable

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import DispatcherRegistry, FallbackReason
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.models.muse_spark._shard_attention import _kv_budget

__all__ = [
    "ATTRIBUTE",
    "ROUTE_ID",
    "SHARED_ROWS",
    "Replicas",
    "alone",
    "computed",
    "forget",
    "hold",
    "launched",
    "of",
    "readers",
    "shared",
    "shares",
    "stopped",
]

_LOGGER = logging.getLogger(__name__)
# no contract stands behind the route: this id is how AKLR_DISABLE names it
ROUTE_ID = "muse_spark_expert_replicas@1.0"
# what a kernel reads on a layer's w13_weight
ATTRIBUTE = "_aklr_expert_replicas"
# the replicas are held only where they are at most one in this many of what is left for the KV cache
_WEIGHTS_SHARE = 3
_MODEL = "vllm.models.muse_spark.amd.model"
# on the model: () where nothing is held, else each layer's experts and the w13 tensor its replicas are beside
_HOLDS = "_aklr_expert_replicas_layers"
# the ranks' agreed verdicts on the experts' ops called with replicas (shared), by the call's layout
_VERDICTS: dict = {}
# by the same key, the first eager call's check: whether what the kernel computed with the replicas is what each
# rank's own experts compute, on every rank
_CHECKED: dict = {}
# the experts' ops' operands (muse_spark_moe, muse_spark_moe_owned): the pooled rows, the routes' experts, the
# rank's expert mask and the layer's w13; these and the others up to _READS are only read (the route buffer
# muse_spark_moe_owned writes comes after them)
_ROWS, _IDS, _MASK, _W1, _READS = 0, 2, 3, 4, 8
# muse_spark_moe_owned's route buffer among its operands
_ROUTED = 8
# muse_spark_moe is handed the replicas at up to this many rows, the row counts at which its kernel shares a
# step's experts out (a larger step's build computes a rank's own): each of them is checked at its first step,
# and a prompt's parts, of any row count above, are each rank's own call with nothing to agree on
SHARED_ROWS = 512
# the check's bound for muse_spark_moe, as the block's for its out with the replicas against without
# (moe_block's _MIN_REPLICA_SQNR_DB): a route computed twice or by no rank, or with weights that are not its
# owner's, is far below it
_MIN_ROUTE_SQNR_DB = 35.0
# the check's rows start their routes this many experts apart
_PROBE_STRIDE = 19
# muse_spark_moe_owned's check compares up to this many of the routes each rank wrote for the next rank's experts
_MOVED_ROUTES = 8
# its answer where a step gave it nothing to compare: the row count's next step is checked
_UNCHECKED = "nothing to compare"
# a replica's checksum weighs each word by its place among this many: a prime, so that words moved along by a
# tensor's rows or experts (powers of two) land on other weights
_CHECKSUM_PLACES = 251
_WHAT = "Muse Spark's experts with the next rank's"
# why replicas that steps have run with could not be refilled, once that happened (``_lost``, ``_refilled``): every
# step raises from then on (``stopped``), until a later load refills them. Replicas that do not check out set it
# on every rank at the same point (``_lost``).
_STOPPED: list[str] = []


class Replicas:
    """A layer's replicas on this rank: ``plan`` (int32 [experts]: each expert's (owner's rank) * (a rank's experts)
    + (its slot among its owner's), the same on every rank), this rank's ``rank`` in the group and the next rank's
    ``w1`` (w13), ``w1_scale``, ``w2`` and ``w2_scale``, laid out as this rank's own."""

    __slots__ = ("alone", "launched", "plan", "rank", "w1", "w1_scale", "w2", "w2_scale")

    def __init__(self, plan, rank, w1, w1_scale, w2, w2_scale) -> None:
        self.plan, self.rank = plan, rank
        self.w1, self.w1_scale, self.w2, self.w2_scale = w1, w1_scale, w2, w2_scale
        # the layer's own w13 without the replicas beside it (alone), made at its first use
        self.alone = None
        # whether a kernel was launched with them (launched): a captured graph may hold their addresses since
        self.launched = False


def of(w1: torch.Tensor) -> Replicas | None:
    """The replicas held beside a layer's ``w13_weight``, if any."""
    return getattr(w1, ATTRIBUTE, None)


def alone(w1: torch.Tensor) -> torch.Tensor:
    """``w1`` as a dispatcher and a kernel read it without the replicas beside it: the same storage with the
    layout facts ``w1`` carries, and no replicas."""
    replicas = of(w1)
    if replicas is None:
        return w1
    if replicas.alone is None:
        plain = w1.detach()
        for name, value in w1.__dict__.items():
            if name != ATTRIBUTE:
                setattr(plain, name, value)
        replicas.alone = plain
    return replicas.alone


def launched(w1: torch.Tensor) -> None:
    """Note that a kernel was launched with the replicas beside ``w1``, if any: a graph captured from then on may
    replay it with their addresses and the build that shares the experts out, so they are not freed any more (a
    refill that fails stops the update and every later step instead: ``_lost``, ``stopped``)."""
    replicas = of(w1)
    if replicas is not None:
        replicas.launched = True


def stopped() -> None:
    """Raise where replicas that steps have run with could not be refilled: they stay where captured graphs read
    them, and are not their owners' weights any more. A step raises before a kernel is handed them (``shared``, the
    MoE block's route) and, a replayed graph having launched its kernels already, before its output leaves the
    worker (``after_step``); a later load that refills them lets the steps run again."""
    if _STOPPED:
        raise RuntimeError(_STOPPED[0])


def after_step() -> Callable[[], None] | None:
    """The vLLM plugin's step watch (``AFTER_STEP``), once a step on every rank: ``stopped`` as the check of the
    step's output where the replicas could not be refilled, None before."""
    return stopped if _STOPPED else None


def shares(w1: torch.Tensor, n_tokens: int) -> bool:
    """Whether ``muse_spark_moe`` is handed the replicas beside ``w1`` at a step of ``n_tokens`` rows (``shared``):
    where there are any, at up to SHARED_ROWS rows. Any other step is each rank's own call with ``alone(w1)``."""
    return of(w1) is not None and n_tokens <= SHARED_ROWS


def shared(op, args: tuple, kwargs: dict, n_tokens: int, owned: bool = False):
    """An experts' op's answer to a call with a layer's ``w13_weight`` that has replicas beside it (``owned``: the
    op is ``muse_spark_moe_owned``, whose answer is the routes' slots; else ``muse_spark_moe``, which writes
    ``out``). A kernel that shares a step's experts out counts on every rank doing so, and what a route does next
    (another op, vLLM's experts) is to be the same on every rank, as its next agreement is: the ranks agree on the
    call's verdict at its first call (``ranks.agreed``, by the operands' layout; every rank reaches it at the same
    point of a step). Where every rank's dispatcher serves the call the op runs, with the replicas, and a rank
    whose dispatcher declined it later would leave routes uncomputed: it raises. Where some rank's does not, no
    rank calls the op: every rank answers the ranks' reason. A verdict of the moment (NOT_WARMED, inside a capture)
    is not kept, and the ranks decide the call's next step again.

    The first eager call of a key is checked (``_once`` for the owned op, ``_as_alone`` for the other): no
    contract states what a kernel does with the replicas, so no validation runs it. A key first reached inside a
    graph capture is not captured with the replicas before that: the step is left on every rank (NOT_WARMED).
    Where the check fails on any rank, every rank computes the step again with its own experts alone, and none is
    handed the replicas for that key again: each calls the op with ``alone(w1)``, on its own dispatcher's word, as
    without replicas. The owned op's check computes the step that second time itself, to compare the two: the
    step it checks is each rank's own either way, and one that gave it nothing to compare leaves the key to be
    checked at its next step."""
    from vllm.distributed import get_tp_group

    stopped()
    args = _aligned(args)
    key = _key(op, args, kwargs)
    checked = _CHECKED.get(key)
    if checked is False:
        return op(*_alone(args), **kwargs)
    known = key in _VERDICTS
    if checked is None and torch.cuda.is_current_stream_capturing():
        # the ranks' reason where they declined the key eagerly; else the check runs first, outside a capture
        return _VERDICTS[key][0] if known and _VERDICTS[key][0] is not None else FallbackReason.NOT_WARMED
    tp = get_tp_group()
    reason, package = ranks.agreed(op, args, kwargs, key, tp.cpu_group, _VERDICTS)
    if not known:
        _LOGGER.debug(
            "aklr Muse Spark: the experts of a step of %d rows %s",
            n_tokens,
            "are called with the next rank's beside this rank's own, served by the kernel of "
            f"{package}, which {'reads them' if _package_reads(package) else 'has no code for them'}"
            if reason is None
            else f"are left on every rank by an op one rank's dispatcher declines ({reason.value})",
        )
    if reason is not None:
        return reason
    out = ranks.served(op, args, kwargs, _WHAT, ROUTE_ID)
    launched(args[_W1])
    if checked is None:
        # own: the step as each rank's own experts alone answer it, where the check has launched that
        check, own = None, None
        if owned:
            check, own = _once(op, args, kwargs, out, n_tokens, tp)
        else:
            check = _as_alone(op, args, kwargs, n_tokens, tp)
        if check is _UNCHECKED:
            return out if own is None else own
        _CHECKED[key] = ranks.all_ranks(check is None, tp.cpu_group)
        if not _CHECKED[key]:
            _LOGGER.warning(
                "aklr Muse Spark: the experts shared out with the next rank's differ from each rank's own at %d "
                "rows (here: %s); each rank computes its own at that row count from now on",
                n_tokens,
                check or "as each rank's own, on another rank not",
            )
        if own is not None:
            return own
        if not _CHECKED[key]:
            return op(*_alone(args), **kwargs)
    return out


def _aligned(args: tuple) -> tuple:
    """A call's operands with the ones the op only reads (the first ``_READS``) at addresses a dispatcher takes
    (``ranks.aligned``: a copy of one off its alignment), so that no rank's dispatcher declines a call by an
    address it has alone. An operand that carries what a kernel or a dispatcher reads beside its values (the
    replicas, a layout fact, packed rows) stays as it is, which a copy would not be: a dispatcher that declines
    its address does so at the call's agreement, for every rank."""
    return (
        *(a if not isinstance(a, torch.Tensor) or a.__dict__ else ranks.aligned(a)[0] for a in args[:_READS]),
        *args[_READS:],
    )


def _key(op, args: tuple, kwargs: dict) -> tuple:
    """What a dispatcher reads of a call but its operands' addresses, the key of the ranks' verdict and of the
    first call's check: the op, the device, each operand's shape, strides, dtype and layout fact (``is_shuffled``,
    which the experts' contracts detect on the weights; ``moe_block``'s Point has the same), and the scalars. Two
    layers whose operands differ in any of these are decided apart."""
    tensors = [a for a in (*args, *kwargs.values()) if isinstance(a, torch.Tensor)]
    facts = tuple(getattr(t, "is_shuffled", None) for t in tensors)
    scalars = tuple(sorted((k, v) for k, v in kwargs.items() if not isinstance(v, torch.Tensor)))
    return id(op), tensors[0].device, ranks.layout(*tensors), facts, scalars


def _alone(args: tuple) -> tuple:
    """An experts' op's operands with the layer's ``w13_weight`` alone."""
    return (*args[:_W1], alone(args[_W1]), *args[_W1 + 1 :])


def _package_reads(package: str) -> bool:
    """Whether the kernel whose sources are the modules of ``package`` reads the replicas."""
    return any(
        getattr(module, "REPLICAS", None) == ATTRIBUTE
        for name, module in list(sys.modules.items())
        if name.startswith(f"{package}.")
    )


def _once(op, args: tuple, kwargs: dict, slots: torch.Tensor, n_tokens: int, tp) -> tuple:
    """The first call's check of ``muse_spark_moe_owned`` with replicas, on the step's own rows and routes: every
    route is written by exactly one rank (the ranks' sum of ``slots >= 0``), the ranks hold the same routes, and
    the routes a rank wrote for the next rank's experts hold what their owner writes for them, within
    ``_MIN_ROUTE_SQNR_DB`` (computed with the owner's weights either way: the same bits). For that every rank
    launches the kernel once more, with its own experts alone, into the same route buffer: the routes it wrote for
    the next rank's experts stay there, outside the mask of that second answer, which no finalize reads past.

    (None where it holds, else what is wrong; the op's answer of the second launch, None where there was none), the
    same on every rank. ``_UNCHECKED`` in place of None where the step gave nothing to compare: no route left its
    expert's owner, or the owners' values are zeros or not finite (rows of a warm-up, which are no model's)."""
    ids, replicas = args[_IDS].reshape(-1).long(), of(args[_W1])
    n_experts, local = replicas.plan.numel(), args[_W1].shape[0]
    wrote = slots.reshape(-1) >= 0
    # the route of an id past the experts (the mask's last entry) is no rank's
    planned = ids < n_experts
    owner = replicas.plan[ids.clamp(max=n_experts - 1)] // local
    moved = int((wrote & planned & (owner != replicas.rank)).sum())
    routes = hashlib.sha256(ids.cpu().numpy().tobytes()).digest()
    found = _every_ranks((routes, wrote.cpu(), moved), tp)
    if any(theirs[0] != routes for theirs in found):
        return "the ranks hold other routes", None
    by_rank = torch.stack([theirs[1] for theirs in found])
    wrong = int((by_rank.sum(0) != planned.cpu()).sum())
    if wrong:
        return f"{wrong} of the {ids.numel()} routes are written by no rank or by more than one", None
    # the first routes each rank wrote for an expert of the next rank's, in route order: the same on every rank
    owner, writer = owner.cpu(), by_rank.int().argmax(0)
    left = planned.cpu() & (writer != owner)
    sample = torch.cat(
        [(left & (writer == rank)).nonzero().flatten()[:_MOVED_ROUTES] for rank in range(len(found))]
    )
    sample = sample.sort().values
    if not sample.numel():
        return _UNCHECKED, None
    values = args[_ROUTED].reshape(ids.numel(), -1)

    def held(by: torch.Tensor) -> tuple:
        """The sample's routes that ``by`` gives this rank, and what its route buffer holds of them."""
        mine = sample[by[sample] == replicas.rank]
        return mine, values[mine.to(values.device)].float().cpu()

    with_replicas = held(writer)
    own = ranks.served(op, _alone(args), kwargs, _WHAT, ROUTE_ID)
    everyones = _every_ranks((*with_replicas, *held(owner)), tp)
    sides = []
    for first in (0, 2):
        side = torch.zeros(sample.numel(), values.shape[1], dtype=torch.float64)
        for theirs in everyones:
            side[torch.searchsorted(sample, theirs[first])] = theirs[first + 1].double()
        sides.append(side)
    if not (bool(sides[1].any()) and bool(sides[1].isfinite().all())):
        return _UNCHECKED, own
    db = min(ranks.row_sqnr(*sides))
    if db < _MIN_ROUTE_SQNR_DB:
        return f"{db} dB on a route of the next rank's expert, the bound: {_MIN_ROUTE_SQNR_DB:.0f}", own
    _LOGGER.debug(
        "aklr Muse Spark: first step of %d rows with the next rank's experts: each of the %d routes is written by "
        "one rank, %d of them by the rank before their expert's owner; %d of those against their owner's, least "
        "%s dB (the bound: %.0f)",
        n_tokens,
        ids.numel(),
        sum(theirs[2] for theirs in found),
        sample.numel(),
        db,
        _MIN_ROUTE_SQNR_DB,
    )
    return None, own


def _as_alone(op, args: tuple, kwargs: dict, n_tokens: int, tp) -> str | None:
    """The first call's check of ``muse_spark_moe`` with replicas: the ranks' sum of each route's out with them
    against the sum with each rank's own experts alone, within ``_MIN_ROUTE_SQNR_DB`` (a route is one rank's
    either way, computed with its owner's weights: the two are the same bits). On rows and routes of the check's
    own, the same on every rank (``_probe``): a capture's warm-up hands rows vLLM's all-reduce did not write, zeros
    or whatever the memory held, and routes that fall evenly on the ranks share nothing out. Every rank launches
    the kernel twice more for it. None where the sums agree, else what is wrong; the same answer on every rank."""
    rows, ids = _probe(args[_ROWS], args[_IDS], of(args[_W1]), tp.world_size)
    theirs = args[_MASK][ids.reshape(-1).long()] == 0
    written = []
    for operands in (args, _alone(args)):
        operands = (rows, operands[1], ids, *operands[_IDS + 1 :])
        out = ranks.served(op, operands, {**kwargs, "out": torch.empty_like(kwargs["out"])}, _WHAT, ROUTE_ID)
        routes = out.reshape(ids.numel(), -1)
        index = routes.any(-1).nonzero().flatten()
        written += [index.cpu(), routes[index].cpu()]
    # the routes this rank computed with the replicas for another rank's experts
    moved = int(theirs[written[0].to(theirs.device)].sum())
    ranks_ = _every_ranks((*written, moved), tp)
    sums = []
    for first in (0, 2):
        total = torch.zeros(ids.numel(), written[1].shape[1], dtype=torch.float64)
        for parts in ranks_:
            total.index_add_(0, parts[first], parts[first + 1].double())
        sums.append(total)
    db = min(ranks.row_sqnr(*sums))
    if not bool(sums[1].any()):
        return "each rank's own experts answer zeros for rows that are not"
    if db < _MIN_ROUTE_SQNR_DB:
        return f"{db} dB on a route, the bound: {_MIN_ROUTE_SQNR_DB:.0f}"
    _LOGGER.debug(
        "aklr Muse Spark: first step of %d rows with the next rank's experts, on rows and routes of the check's "
        "own: the ranks' sum of each of the %d routes against its sum with each rank's own experts alone, least "
        "%s dB (the bound: %.0f); %d of them by the rank before their expert's owner",
        n_tokens,
        ids.numel(),
        db,
        _MIN_ROUTE_SQNR_DB,
        sum(parts[4] for parts in ranks_),
    )
    return None


def _probe(rows: torch.Tensor, ids: torch.Tensor, replicas: Replicas, world: int) -> tuple:
    """Rows and routes of the shapes of ``rows`` and ``ids`` for a check, the same on every rank. Row i, column j
    holds ((7 i + j) mod 13 - 6) / 8. A row's routes go to experts apart, among the first of each rank's in the
    plan's order: all of the first rank's and fewer of each next rank's, so that the ranks' counts differ at any
    row count and the ring has experts to share out, the wrap from the last rank to the first among them."""
    i = torch.arange(rows.shape[0], device=rows.device)[:, None]
    values = (((7 * i + torch.arange(rows.shape[1], device=rows.device)[None, :]) % 13 - 6) / 8).to(
        rows.dtype
    )
    n_experts = replicas.plan.numel()
    local = n_experts // world
    # the experts by owner, then by slot
    order = replicas.plan.to(ids.device).argsort()
    slots = [rank * local + slot for rank in range(world) for slot in range(local * (world - rank) // world)]
    if len(slots) < ids.shape[1]:
        slots = list(range(n_experts))
    among = order[torch.tensor(slots, device=ids.device)]
    routes = (
        _PROBE_STRIDE * i.to(ids.device) + torch.arange(ids.shape[1], device=ids.device)[None, :]
    ) % len(slots)
    return values, among[routes].to(ids.dtype)


def forget() -> None:
    """Forget the verdicts the ranks agreed on and the first calls' checks (``shared``), and that a refill failed
    (``stopped``): a call's next step agrees and is checked anew. For tests and a model reloaded in the process, on
    every rank alike and never under a running step."""
    _VERDICTS.clear()
    _CHECKED.clear()
    _STOPPED.clear()


def computed(expert_mask: torch.Tensor, topk_ids: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """A step's mask of the experts whose routes this rank wrote, laid out as ``expert_mask``: 1 for the expert of a
    route with a slot in ``slots`` (what ``muse_spark_moe_owned`` returns: -1 for a route the rank left), else 0.
    With replicas those are the step's share of the rank's own experts and of the next rank's, not the mask's."""
    written = (slots.reshape(-1) >= 0).to(expert_mask.dtype)
    # an expert's routes are all the rank's or none: the routes of one expert scatter one value
    return torch.zeros_like(expert_mask).scatter_(0, topk_ids.reshape(-1).long(), written)


def readers() -> tuple[str, ...]:
    """The experts' ops (their contract ids) that this rank's dispatcher serves at some Point with a kernel that
    reads the replicas: one whose module names what it reads beside ``w1`` (``REPLICAS``), as the committed
    kernels that share a step's experts out do. An op whose dispatcher is closed (``AKLR_DISABLE``, no schema file
    for the device, no workload measured to ``AKLR_MIN_SPEEDUP``), or that serves with other kernels alone, is not
    among them."""
    from aklr.plugins.vllm.models.muse_spark.contract import MUSE_SPARK_MOE
    from aklr.plugins.vllm.models.muse_spark.moe_block.contract import MUSE_SPARK_MOE_BLOCK
    from aklr.plugins.vllm.models.muse_spark.moe_owned.contract import MUSE_SPARK_MOE_OWNED

    found = []
    for contract in (MUSE_SPARK_MOE_BLOCK, MUSE_SPARK_MOE, MUSE_SPARK_MOE_OWNED):
        table = DispatcherRegistry.default().dispatcher(contract).table
        if table is not None and any(_reads(runnable.metadata) for runnable in table.runnables.values()):
            found.append(contract.contract_id)
    return tuple(found)


def _reads(metadata) -> bool:
    """Whether the kernel a dispatcher serves with (its runnable's ``metadata``) reads the replicas."""
    module = sys.modules.get(metadata.misc.get("module_name", ""))
    return getattr(module, "REPLICAS", None) == ATTRIBUTE


def hold(model, readers) -> None:
    """Called behind Muse Spark's post-load hook with its text model, on every rank at the same point of a load or
    a weight update. The first call, before vLLM sizes the KV cache, decides whether the ranks hold replicas,
    gathers and checks them; a later one refills what is held. A model whose first call held nothing holds nothing
    later: the memory is the KV cache's by then. ``readers()``: the experts' ops a kernel of which reads the
    replicas on this rank (``readers``)."""
    layers = model.__dict__.get(_HOLDS)
    if layers is None:
        setattr(model, _HOLDS, _first(model, readers))
    elif layers:
        setattr(model, _HOLDS, _refilled(model, layers))


def _sources(experts) -> tuple:
    """A layer's own (w13, w1_scale, w2, w2_scale)."""
    quant = experts.quant_method.moe_quant_config
    return experts.w13_weight, quant.w1_scale, experts.w2_weight, quant.w2_scale


def _layers(model) -> tuple[list, str]:
    """The routed experts of ``model``'s layers that a rank can hold a replica of (MXFP4 experts under expert
    parallelism, each rank with a mask); else none, and why."""
    vllm = sys.modules.get(_MODEL)
    if vllm is None or type(model) is not vllm.MuseSparkModel:
        return [], "the model is not vLLM's MuseSparkModel"
    found = []
    for layer in model.layers[model.start_layer : model.end_layer]:
        moe = getattr(layer, "feed_forward", None)
        experts = getattr(getattr(moe, "experts", None), "routed_experts", None)
        quant = getattr(getattr(experts, "quant_method", None), "moe_quant_config", None)
        if experts is None or quant is None or not getattr(quant, "use_mxfp4_w4a4", False):
            continue  # the BF16 experts of the first and last layers, a dense layer
        if not getattr(experts, "use_ep", False) or getattr(experts, "expert_mask", None) is None:
            return [], "no expert parallelism"
        if any(t is None for t in _sources(experts)):
            return [], "experts without their weights or scales"
        if experts.w13_weight.data_ptr() % ranks.ALIGN:
            # the routes would hand the kernels a copy, without the replicas beside it, on this rank alone
            return [], "experts' weights off the kernels' alignment"
        if not all(t.is_contiguous() for t in _sources(experts)):
            # a replica is its owner's values in order, which a kernel reads by address, laid out as its own
            return [], "experts' weights or scales that are not contiguous"
        found.append(experts)
    if not found:
        return [], "the model has no MXFP4 routed experts"
    return found, ""


def _plan(experts, tp) -> torch.Tensor | None:
    """The layer's plan from every rank's expert mask, the same on every rank; None where the masks do not split the
    experts between the ranks, the same number each."""
    world = tp.world_size
    mask = experts.expert_mask
    flags = tp.all_gather((mask[:-1] != 0).to(torch.int32), 0).view(
        world, -1
    )  # the last entry is never owned
    owners = flags.sum(0)
    local = experts.w13_weight.shape[0]
    if not bool((owners == 1).all()) or not bool((flags.sum(1) == local).all()):
        return None
    owner = flags.argmax(0)
    slot = (flags.cumsum(1) - 1).gather(0, owner[None, :])[0]
    return (owner * local + slot).to(torch.int32).contiguous()


def _next_rank(tensor: torch.Tensor, tp) -> torch.Tensor:
    """The next rank's ``tensor`` (the ring's: rank r gets rank r + 1's), every rank calling it at the same point."""
    world, rank = tp.world_size, tp.rank_in_group
    flat = tensor.detach().reshape(-1).view(torch.uint8)
    gathered = tp.all_gather(flat, 0).view(world, -1)
    return gathered[(rank + 1) % world].clone().view(tensor.dtype).view(tensor.shape)


def _checksum(tensors) -> list[tuple[int, int]]:
    """Each tensor's bytes as int32 words (as bytes where they are not whole words): their sum, and their sum with
    each word weighted by its place modulo ``_CHECKSUM_PLACES``, which the same words in other places change (a
    plain sum does not see them). Exact integers: the words of each place summed in int64, the weights applied
    to those sums as Python ints."""
    sums = []
    for t in tensors:
        flat = t.detach().reshape(-1).view(torch.uint8)
        words = flat.view(torch.int32) if flat.numel() % 4 == 0 else flat
        whole = words.numel() - words.numel() % _CHECKSUM_PLACES
        places = words[:whole].view(-1, _CHECKSUM_PLACES).sum(0, dtype=torch.int64).tolist()
        for place, word in enumerate(words[whole:].tolist()):
            places[place] += word
        sums.append((sum(places), sum(place * of_place for place, of_place in enumerate(places, 1))))
    return sums


def _every_ranks(value, tp) -> list:
    """``value`` as every rank of the TP group has it, in rank order; every rank calls it at the same point."""
    import torch.distributed as dist

    values = [None] * tp.world_size
    dist.all_gather_object(values, value, group=tp.cpu_group)
    return values


def _same_as_owner(layers: list, tp) -> bool:
    """Whether every layer's replicas on this rank have the checksums of the next rank's own weights."""
    world, rank = tp.world_size, tp.rank_in_group
    theirs = _every_ranks([_checksum(_sources(experts)) for experts in layers], tp)
    for experts, sums in zip(layers, theirs[(rank + 1) % world], strict=True):
        held = of(experts.w13_weight)
        if _checksum((held.w1, held.w1_scale, held.w2, held.w2_scale)) != sums:
            return False
    return True


def _first(model, readers) -> tuple:
    """Gather and check the replicas of ``model``'s layers; the layers' experts where every rank holds them, else
    (). They are held only where a kernel will read them: where one of the experts' ops is served on every rank by
    a kernel that does (``readers``)."""
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    if tp.world_size == 1 or ROUTE_ID in env.disabled_contracts():
        return ()
    layers, why = _layers(model)
    # a model the replicas are not written for says so at debug level: nothing was to be expected of it
    level = logging.DEBUG if why else logging.WARNING
    needed, reading = 0, ()
    if layers:
        needed = sum(t.nbytes for experts in layers for t in _sources(experts))
        budget = _kv_budget(layers[0].w13_weight.device)
        reading = tuple(readers())
        if needed * _WEIGHTS_SHARE > budget:
            why = (
                f"{needed / 2**30:.1f} GiB of the {budget / 2**30:.1f} GiB vLLM's memory budget leaves for the "
                "KV cache"
            )
        elif not reading:
            why = "no kernel that reads them serves the experts' ops on this rank"
    # what each rank found, before any gather: the gathers are a layer's each, the same ones on every rank
    found = _every_ranks((why, len(layers), needed, reading), tp)
    reading = tuple(op for op in reading if all(op in theirs[3] for theirs in found))
    if not why:
        if any(theirs[0] for theirs in found):
            why = "this rank could hold them, another not"
        elif any(theirs[1:3] != found[0][1:3] for theirs in found):
            why = f"the ranks found other layers to hold (here: {len(layers)}, {needed} bytes)"
        elif not reading:
            why = "no op is served on every rank by a kernel that reads them"
    if why:
        _LOGGER.log(
            level,
            "aklr Muse Spark: the next rank's experts stay with it (here: %s); each rank computes its own",
            why,
        )
        return ()
    plans = [_plan(experts, tp) for experts in layers]
    if not ranks.all_ranks(all(plan is not None for plan in plans), tp.cpu_group):
        _LOGGER.warning(
            "aklr Muse Spark: the ranks' expert masks do not split the experts evenly; each rank computes its own"
        )
        return ()
    for experts, plan in zip(layers, plans, strict=True):
        replicas = Replicas(plan, tp.rank_in_group, *(_next_rank(t, tp) for t in _sources(experts)))
        setattr(experts.w13_weight, ATTRIBUTE, replicas)
    held = tuple((experts, experts.w13_weight) for experts in layers)
    same = ranks.all_ranks(_same_as_owner(layers, tp), tp.cpu_group)
    # the gathers' blocks back to the device before vLLM measures what the KV cache can take
    torch.cuda.empty_cache()
    if not same:
        _drop(held, "a replica is not its owner's weights")
        return ()
    _LOGGER.warning(
        "aklr Muse Spark: the next rank's routed experts are held beside this rank's own in %d layers: %.1f GiB on "
        "this rank, read by the kernels of %s",
        len(layers),
        needed / 2**30,
        ", ".join(reading),
    )
    from aklr.plugins import vllm as plugin

    if after_step not in plugin.AFTER_STEP:
        plugin.AFTER_STEP.append(after_step)
    return held


def _refilled(model, held: tuple) -> tuple:
    """``_refill``, and what it means for the steps (``stopped``): replicas refilled and checked let them run
    again; a refill that raised on the way (a gather that failed) after a kernel was launched with them left them
    part old and part new, and stops the steps as replicas that do not check out do (``_lost``)."""
    try:
        held = _refill(model, held)
    except Exception as error:
        if not _STOPPED and _launched(held):
            _STOPPED.append(
                f"aklr Muse Spark: the next rank's experts were not refilled ({error!r}) and steps have run with "
                f"them, which captured graphs replay: stopping (AKLR_DISABLE={ROUTE_ID} loads without them)"
            )
        raise
    _STOPPED.clear()
    return held


def _launched(held: tuple) -> bool:
    """Whether a kernel was launched on this rank with any of the replicas ``held``."""
    return any(replicas.launched for replicas in (of(tensor) for _, tensor in held) if replicas is not None)


def _refill(model, held: tuple) -> tuple:
    """The replicas again from their owners' weights after a reload or a weight update, in place, and checked
    again. Where a layer is no longer what its replicas were gathered for, or the refill does not check out, they
    are lost on every rank (``_lost``)."""
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    layers, _ = _layers(model)
    fits = len(layers) == len(held) and all(
        experts is kept and experts.w13_weight is tensor
        for experts, (kept, tensor) in zip(layers, held, strict=True)
    )
    if not ranks.all_ranks(fits, tp.cpu_group):
        return _lost(held, "the model's experts are not the ones the replicas were gathered for", tp)
    plans = [_plan(experts, tp) for experts in layers]
    if not ranks.all_ranks(all(plan is not None for plan in plans), tp.cpu_group):
        return _lost(held, "the ranks' expert masks no longer split the experts evenly", tp)
    for experts, plan in zip(layers, plans, strict=True):
        kept = of(experts.w13_weight)
        kept.plan.copy_(plan)
        for old, new in zip((kept.w1, kept.w1_scale, kept.w2, kept.w2_scale), _sources(experts), strict=True):
            old.copy_(_next_rank(new, tp))
        # the layer's w13 may be on other memory, with other layout facts: its view alone is made again
        kept.alone = None
    if not ranks.all_ranks(_same_as_owner(layers, tp), tp.cpu_group):
        return _lost(held, "a replica is not its owner's weights", tp)
    return held


def _lost(held: tuple, why: str, tp) -> tuple:
    """What becomes of replicas that can no longer be refilled (``why``, which the ranks agreed on). Before any
    kernel was launched with them they are dropped, and each rank computes its own experts. After, a captured graph
    may replay a launch with their addresses and the share-out's build: freed, its replays would read memory torch
    has handed out again, so they stay, the update stops and so does every step from then on (``stopped``), on
    every rank: vLLM's worker answers a failed update and serves on, with the owners' new weights."""
    if not ranks.all_ranks(not _launched(held), tp.cpu_group):
        _STOPPED[:] = [
            f"aklr Muse Spark: the next rank's experts cannot be refilled ({why}) and steps have run with them, "
            f"which captured graphs replay: stopping (AKLR_DISABLE={ROUTE_ID} loads without them)"
        ]
        stopped()
    _drop(held, why)
    return ()


def _drop(held: tuple, why: str) -> None:
    """Take the replicas off the tensors they were put beside, whichever tensor a layer has by now: nothing else
    holds their memory."""
    for _, tensor in held:
        if of(tensor) is not None:
            delattr(tensor, ATTRIBUTE)
    _LOGGER.warning(
        "aklr Muse Spark: the next rank's experts are dropped (%s); each rank computes its own", why
    )
