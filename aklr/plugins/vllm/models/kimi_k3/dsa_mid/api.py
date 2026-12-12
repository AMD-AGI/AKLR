# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA mid op's api and the hand-over that runs it in a served DSA layer.

A DSA layer's multi-stream decode in vLLM's Kimi-K3.1 image (``models/kimi_k3/amd/dsa.py``) runs, after its head
(the attention residual, qkv_a, the prologue, g_proj):

- on the main stream ``_ms_q``: the query gather (``akr_dsa.qgather``), then the event ev_qg;
- on the auxiliary stream ``_ms_indexer``, once the prologue's event ev_q is there: the index query's projection
  (``wq_index``), its preparation (``akr_dsa.prologue_b``) and the indexer (``_fp4_indexer``); then, once ev_qg is
  there, the DCP top-k merge and ev_merge, then g_proj and ev_done;
- on the main stream again: the sparse MLA, which waits for ev_merge, and the combine, which waits for ev_done.

The op is the query gather, the projection and the indexer in one launch on the main stream. It runs only where
``kimi_k3_dsa_pre`` ran the layer's head: the layer kernels' route (``layer_post.api.dsa_head``) then holds q_c,
the index keys and the head weights before vLLM's forward of the layer starts, and asks ``hand_over`` here. Where
the op takes the step it is launched there, right behind the head's launch, and vLLM's forward of the layer is
handed its results at the four calls it would have launched, none of whose bodies is replaced:

``akr_dsa.qgather`` (the DSA back's route of it, ``dsa_back.api.query_gather``, which asks ``query_gathered``)
    hands back the rows of vLLM's query buffer, which the op wrote; nothing is launched.
``wq_index`` (the indexer's module, for the length of the layer's forward: ``layer_post.api._HandsOver``)
    hands back a tensor nothing wrote, in the index query's place.
``akr_dsa.prologue_b`` (the DSA prologue's route of it, which asks ``prepared``)
    called with that tensor, hands back the op's q_payload and q_scales; nothing is launched.
``_fp4_indexer`` (the indexer's route, which asks ``indexed``)
    called with that q_payload, launches nothing: the op stored the keys and wrote vLLM's top-k and score rows.

What is left of the layer is the DSA back's stretch. The events, in the four combinations of the two ops (the
head on ``kimi_k3_dsa_pre`` in all four, so g_proj hands the gate back and launches nothing):

    mid and back  main: head, mid, [ev_q, ev_qg recorded], wait ev_merge, wait ev_done, back.
                  aux: wait ev_q, wait ev_qg, record ev_merge, record ev_done; no launch.
    mid alone     main: head, mid, [ev_q, ev_qg], wait ev_merge, sparse MLA, wait ev_done, combine.
                  aux: wait ev_q, wait ev_qg (the op's launch, so the merge reads its scores), the merge,
                  record ev_merge, record ev_done.
    back alone    main: head, [ev_q], query gather, [ev_qg], wait ev_merge, wait ev_done, back.
                  aux: wait ev_q, wq_index, the indexer, wait ev_qg, record ev_merge, record ev_done.
    neither       today's: the query gather on main; wq_index, the indexer and the merge on aux; the sparse MLA
                  and the combine on main behind ev_merge and ev_done.

All four events are still recorded and waited for, by vLLM's own code. With both ops serving the auxiliary stream
is only waited on and recorded on: vLLM's two tensors for the merge (the rows' page table, once a step, and the
key-width vector, once a process), which ``_ms_indexer`` makes on the auxiliary stream where it finds none, are made
by ``hand_over`` on the main stream and left where ``_ms_indexer`` looks for them first. The op's warm-up launches
(below) are on the main stream too.

A step is taken where all of this holds, read where ``hand_over`` is asked: the step is being captured into a
graph; the three routes above are applied; vLLM's forward will call the query gather (its ``qgather_runtime_ok``);
the layer's q_b and wq_index are plain bf16 weights and its index is the MXFP4 one of 32 heads; the step is one of
decodes alone whose requests have one row count each and whose rows' bounds the metadata holds expanded; it is one
of the committed schemas' steps (decode rows and requests: 5 rows of one request, 10 of two); every DCP rank's
dispatcher serves the op on the step's tensors (the ranks agree with a collective at a step shape's first call);
and the op's group is set up and its committed steps warmed, which the first eager step of a layer the op can take
does (a capture that comes before any is left to today's path). Everything else stays today's path.
``AKLR_DISABLE=kimi_k3_dsa_mid@1.0`` closes the dispatcher, so no step is taken.

An eager step is never taken, whatever it is. A dispatcher serves a Point inside a capture only once it ran
outside one, and the ops this one stands for in a capture are still asked there: the layer kernels' route runs a
layer's head only where ``kimi_k3_fp4_indexer_decode_prep`` would serve the index's preparation
(``dsa_prologue.handed_reason``), and a step this op declines in a capture is the index's own ops'. They run
outside a capture only in an eager step whose index this op does not run: so an eager step (vLLM runs each step's
shape eagerly before it captures it) is today's path, the op's own Points having run in its warm-up.

Once the op ran, vLLM's forward must take what it is handed: ``withdraw`` tells the layer kernels' route whether it
did, which stops the step where it did not (the index query is then a tensor nothing wrote). What is kept of a step
is dropped there: it holds the step's tensors no longer than the layer's forward.

The kernel keeps its group's state in its own sources (their ``runtime.py``), set up over vLLM's DCP group through
the module of the kernel the dispatcher serves with; its in-kernel waits last as long as vLLM waits for a step, and
its FAILED word is watched after every step (the merge's ``failstop``). Logged, once a worker and row count:
``aklr DSA mid route serves: first at <rows> rows (<requests> requests) in a graph capture``; once a reason:
``aklr DSA mid route falls back: <reason>``; once a worker: ``aklr DSA mid route leaves eager steps to vLLM's query
gather and index ...``; and ``aklr DSA mid: <n> steps run eagerly ...`` for its warm-up."""

from __future__ import annotations

import functools
import importlib
import json
import logging

import torch
import torch.distributed as dist

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original
from aklr.plugins.vllm.models.kimi_k3.dcp_topk_merge import failstop
from aklr.plugins.vllm.models.kimi_k3.dsa_mid.contract import KIMI_K3_DSA_MID
from aklr.plugins.vllm.models.kimi_k3.dsa_mid.reference import (
    INDEX_HEADS,
    KV_LORA_RANK,
    LOCAL_HEADS,
    NOPE_DIM,
    Q_LORA_RANK,
    ROPE_DIM,
)
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.reference import HEAD_DIM

__all__ = ["hand_over", "indexed", "kimi_k3_dsa_mid", "prepared", "query_gathered", "withdraw"]

_LOGGER = logging.getLogger(__name__)
_SWITCH = "AKLR_DISABLE=kimi_k3_dsa_mid@1.0 runs vLLM's three launches"
_STOPPED = (
    "Kimi-K3 DSA mid: a DCP rank gave up an in-kernel wait in this step or before (each rank's MidGroup.health "
    f"records its own); stopping ({_SWITCH})"
)
_SEEN: set[str] = set()
# the row counts whose first served step this worker has logged
_SERVED: set[int] = set()
# the group state by (device, the serving kernel's package), None where the ranks agreed it cannot be set up
_GROUPS: dict[tuple[torch.device, str], object | None] = {}
# the devices whose committed steps every rank has run eagerly (``_warm``)
_WARMED: set[torch.device] = set()
# the dispatcher's agreed verdict by (device, rows, requests, a capture's or the warm-up's): (None, the serving
# kernel's package) where it serves the step, else (the reason, None)
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}


class _Step:
    """The layer whose step the op ran, until the layer kernels' route withdraws it: the op's call, the tensor
    wq_index hands back in the index query's place, the op's MXFP4 query, and whether vLLM's indexer call was
    answered."""

    layer = None
    call: dict | None = None
    index_q = None
    query: tuple | None = None
    is_done = False


_STEP = _Step()


@api(KIMI_K3_DSA_MID)
def kimi_k3_dsa_mid(
    q_c,
    q_b_weight,
    w_uk,
    wq_weight,
    keys,
    slots,
    weights,
    cache,  # the step's keys stored in place
    block_table,
    row_ends,
    indices,
    scores,
    dcp_size=8,
    storage="row_major",
    weight_scale=0.015625,
    q_lat=None,
    q_payload=None,
    q_scales=None,
): ...


def _once(reason: str) -> None:
    """Log each distinct reason the hand-over leaves a step to today's path, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.warning("aklr DSA mid route falls back: %s", reason)


@functools.cache
def _committed_steps() -> frozenset[tuple[int, int]]:
    """The steps the committed schemas serve, (decode rows, requests): any other stays today's path before the
    dispatcher's verdict, which every rank agrees on with a collective at each new step."""
    paths = committed_schema_paths(op_dir(KIMI_K3_DSA_MID.op_package))
    workloads = [w["axes"] for path in paths for w in json.loads(path.read_text())["workloads"]]
    return frozenset((axes["n_rows"], axes["n_seqs"]) for axes in workloads)


def _dcp():
    """vLLM's DCP group."""
    from vllm.distributed import get_dcp_group

    return get_dcp_group()


def _wait_seconds(least: float) -> float:
    """How long a wait of the kernel on the other ranks lasts before it gives up and fail-stops the server: as long
    as vLLM itself waits for a step (``VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS``), and no less than the kernel's own
    ``least`` (the merge's route's bound, for the merge's reason)."""
    from vllm import envs

    return max(float(least), float(envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS))


def _group(device: torch.device, package: str, dcp):
    """The group state on ``device`` of the kernel in ``package``, set up through that kernel's runtime over vLLM's
    DCP group by the first call that gets here (every rank's, outside a capture), its waits bound as vLLM's step
    and its fail-stop watched after every step; None where the ranks agreed it cannot be."""
    key = (device, package)
    if key not in _GROUPS:
        runtime = importlib.import_module(f"{package}.runtime")
        group = runtime.setup(dcp.cpu_group, dcp.rank_in_group, dcp.world_size, device)
        if group is not None:
            group.wait_seconds = _wait_seconds(group.wait_seconds)
            failstop.watch(group, _STOPPED)
        _GROUPS[key] = group
    return _GROUPS[key]


def _capturing(tensor) -> bool:
    """Whether the stream ``tensor``'s kernels are launched on is being captured into a CUDA graph."""
    return tensor.is_cuda and torch.cuda.is_current_stream_capturing()


def _same(a, b) -> bool:
    """Whether ``a`` is ``b``'s bytes from their first: vLLM slices a buffer anew at each call."""
    return a.data_ptr() == b.data_ptr() and a.dtype == b.dtype


def _layout(call: dict) -> str:
    """The call as the dispatch key reads it: each tensor's shape, strides, dtype and first byte's offset past 16."""
    parts = []
    for name, value in call.items():
        if hasattr(value, "data_ptr"):
            dtype = str(value.dtype).removeprefix("torch.")
            parts.append(
                f"{name} {tuple(value.shape)}/{tuple(value.stride())} {dtype} +{value.data_ptr() % 16}"
            )
        else:
            parts.append(f"{name}={value!r}")
    return ", ".join(parts)


def _is_hooked() -> bool:
    """Whether the three routes that hand vLLM's forward the op's results are applied."""
    from aklr.plugins.vllm.models.kimi_k3.dsa_back import api as back
    from aklr.plugins.vllm.models.kimi_k3.dsa_prologue import api as prologue
    from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep import api as indexer

    try:
        for route in (back.query_gather, prologue._prologue_b, indexer._fp4_indexer):
            original(route)
    except (RuntimeError, ValueError):  # not applied, not declared
        return False
    return True


def _is_plain(linear, rows: int, columns: int) -> bool:
    """Whether a layer's projection is an unquantized bf16 weight of this shape, read as it lies."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    weight = getattr(linear, "weight", None)
    return (
        isinstance(getattr(linear, "quant_method", None), UnquantizedLinearMethod)
        and weight is not None
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (rows, columns)
        and weight.is_contiguous()
    )


def _step_call(w, q_c, keys, weights, aligned, world: int) -> dict | None:
    """The op's call of layer ``w``'s step from its head's q_c, index keys and head weights: vLLM's own tensors
    of the step (its query buffer's rows, its top-k and score rows, the layer's index cache, the step's slot
    mapping, block table and rows' bounds, the three dense and aligned by ``aligned``). None where the step is not
    one the op can take whatever the dispatcher's verdict, with the reason logged once where it is worth a line."""
    from vllm.forward_context import get_forward_context
    from vllm.models.kimi_k3.amd import akr_dsa

    index = w.indexer
    rows = q_c.shape[0]
    packed = getattr(getattr(w, "akr_w", None), "w_uk96", None)
    # vLLM's forward calls amd_kernels' query gather for the step: the call the op's rows are handed back at
    if not getattr(w, "akr_qg", False) or packed is None or not akr_dsa.qgather_runtime_ok(w, rows):
        _once("vLLM's forward of the layer does not call amd_kernels' query gather")
        return None
    if (
        packed.shape[0] != LOCAL_HEADS * world
        or not _is_plain(w.q_b_proj, LOCAL_HEADS * (NOPE_DIM + ROPE_DIM), Q_LORA_RANK)
        or not _is_plain(index.wq_index, INDEX_HEADS * HEAD_DIM, Q_LORA_RANK)
    ):
        _once(
            "the layer's q_b or wq_index is not a plain bf16 weight of the op's shape, or W_UK not the group's"
        )
        return None
    if not index.use_fp4 or (index.index_num_heads, index.index_head_dim) != (INDEX_HEADS, HEAD_DIM):
        _once("the layer's index is not the MXFP4 one of the op's heads")
        return None
    metadata = get_forward_context().attn_metadata[index.k_cache.prefix]
    decode = getattr(metadata, "decode", None)
    if (
        metadata.num_prefills
        or not metadata.num_decodes
        or metadata.block_table is None
        or decode is None
        or metadata.num_decode_tokens != rows
        or metadata.slot_mapping.numel() != rows
    ):
        # (a step that stores a key a row: the committed schemas')
        return None
    # requests of one row count each, their rows' bounds expanded and localized by the builder (what
    # kimi_k3_fp4_indexer_decode's route takes without a launch of vLLM's layout)
    requests, per_request = metadata.num_decodes, decode.write_max_decode_len
    if (
        decode.requires_padding
        or not per_request
        or requests * per_request != rows
        or decode.query_start_loc is None
        or decode.query_start_loc.numel() - 1 != requests
        or decode.seq_lens.numel() != rows
    ):
        _once(f"{rows} rows of {requests} requests whose rows' bounds vLLM has yet to lay out")
        return None
    q_lat = akr_dsa.ensure_q_buffer(w)
    if q_lat.shape[0] < rows or index.dcp_scores.shape[0] < rows or index.topk_indices_buffer.shape[0] < rows:
        return None
    return dict(
        q_c=q_c,
        q_b_weight=w.q_b_proj.weight,
        w_uk=packed,
        wq_weight=index.wq_index.weight,
        keys=keys[:rows],
        slots=aligned(metadata.slot_mapping),
        weights=weights,
        cache=index.k_cache.kv_cache,
        block_table=aligned(metadata.block_table[:requests]),
        row_ends=aligned(decode.seq_lens.reshape(-1)),
        indices=index.topk_indices_buffer[:rows],
        scores=index.dcp_scores[:rows],
        dcp_size=world,
        storage="strided_rows",
        weight_scale=index.indexer_weight_scale * index.index_softmax_scale,
        q_lat=q_lat[:rows],
    )


def _agreed(call: dict, key, cpu_group) -> tuple[FallbackReason | None, str | None]:
    """The dispatcher's verdict on the call, the same on every rank of ``cpu_group``: (None, the package of the
    kernel it serves the call with) where every rank's serves it, else (the reason of the first rank, in rank
    order, whose declines it, None), logged once with the rule the call breaks where it is out of the contract.
    Agreed at a key's first call, which every rank reaches at the same point, and kept for the key's later calls,
    but for NOT_WARMED: a Point warms at its first eager call."""
    if key in _VERDICTS:
        return _VERDICTS[key]
    served = kimi_k3_dsa_mid.serving(**call)
    local = served.value if isinstance(served, FallbackReason) else None
    reasons = [local]
    if cpu_group is not None:
        reasons = [None] * dist.get_world_size(cpu_group)
        dist.all_gather_object(reasons, local, group=cpu_group)
    verdict = next((FallbackReason(r) for r in reasons if r is not None), None)
    if verdict is not None:
        rule = ""
        if verdict is FallbackReason.OUT_OF_CONTRACT:
            from aklr.plugins.vllm.models.kimi_k3.layer_post.api import declined_rule

            rule = f" ({declined_rule(KIMI_K3_DSA_MID, call)})"
        _once(f"the dispatcher's verdict: {verdict.value}{rule}: {_layout(call)}")
    # the kernel's module (aklr's Python builders' metadata): its package holds the kernel's other sources
    package = None if verdict is not None else served.misc["module_name"].rpartition(".")[0]
    if verdict is not FallbackReason.NOT_WARMED:
        _VERDICTS[key] = (verdict, package)
    return verdict, package


def _served(call: dict) -> dict:
    """The op's outputs, by name, on a call every rank's dispatcher agreed to serve: this rank declining it now
    would leave the others waiting in the kernel, so it raises instead."""
    result = kimi_k3_dsa_mid(**call)
    if isinstance(result, FallbackReason):
        raise RuntimeError(
            f"aklr DSA mid: this rank's dispatcher declines ({result.value}) a step every DCP rank's agreed to "
            f"serve; the other ranks have launched it: {_layout(call)} ({_SWITCH})"
        )
    return KIMI_K3_DSA_MID.outputs_by_name(result)


def _warm(call: dict, dcp) -> None:
    """Every committed step run once, eagerly, through the dispatcher (which serves a Point inside a graph capture
    only once it ran outside one), the kernel's group set up before the first: on every rank at the same point, in
    the same order, at the first eager step of a layer the op can take, whatever that step's rows (a capture of a
    committed step may come before any eager one). On the layer's own weights and index cache, of which nothing
    is written (every slot negative) and one key a row is read; a rank's other operands: a zero q_c, keys and head
    weights, requests of equal rows on the cache's first page, outputs of its own."""
    device = call["q_c"].device
    _WARMED.add(device)
    topk, heads, table_pages = call["indices"].shape[1], call["w_uk"].shape[0], call["block_table"].shape[1]
    warmed = []
    for rows, requests in sorted(_committed_steps()):
        step = call | dict(
            q_c=torch.zeros(rows, Q_LORA_RANK, dtype=torch.bfloat16, device=device),
            keys=torch.zeros(rows, HEAD_DIM, dtype=torch.bfloat16, device=device),
            slots=torch.full((rows,), -1, dtype=torch.int64, device=device),
            weights=torch.zeros(rows, INDEX_HEADS, dtype=torch.bfloat16, device=device),
            block_table=torch.zeros(requests, table_pages, dtype=torch.int32, device=device),
            row_ends=torch.ones(rows, dtype=torch.int32, device=device),
            indices=torch.empty(rows, topk, dtype=torch.int32, device=device),
            scores=torch.empty(rows, topk, dtype=torch.float32, device=device),
            q_lat=torch.empty(rows, heads, KV_LORA_RANK + ROPE_DIM, dtype=torch.bfloat16, device=device),
        )
        reason, package = _agreed(step, (device, rows, requests, "warm-up"), dcp.cpu_group)
        if reason is None and _group(device, package, dcp) is not None:
            _served(step)
            warmed.append(f"{rows} rows of {requests}")
    _LOGGER.warning(
        "aklr DSA mid: %d steps run eagerly before any graph capture (%s)", len(warmed), ", ".join(warmed)
    )


def _merge_inputs(w, rows: int, world: int) -> None:
    """vLLM's two tensors for the layer's merge (``_ms_indexer``'s ``merge_inputs``), made on the calling stream
    where there is none yet and left where ``_ms_indexer`` looks first: the key-width vector of the sparse backend
    (once a process) and the rows' page table on the attention's metadata (once a step). vLLM makes them on the
    auxiliary stream; with them there, a layer whose index the op ran launches nothing on it before its merge."""
    from vllm.forward_context import get_forward_context

    backend = importlib.import_module("vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse")
    scores = w.indexer.dcp_scores
    width = world * w.indexer.topk_indices_buffer.shape[1]
    widths = backend._score_widths.get((scores.device, width))
    if widths is None or widths.numel() < rows:
        backend._score_widths[(scores.device, width)] = torch.full(
            (max(rows, 1024),), width, dtype=torch.int32, device=scores.device
        )
    metadata = get_forward_context().attn_metadata[w.mla_attn.layer_name]
    pages = getattr(metadata, "_dcp_token_pages", None)
    if pages is None or pages.shape[0] != rows:
        metadata._dcp_token_pages = metadata.block_table[metadata.req_id_per_token[:rows]]


def hand_over(w, q_c, keys, weights, aligned):
    """Asked by the layer kernels' route once ``kimi_k3_dsa_pre`` ran layer ``w``'s head (its q_c, normalized
    index keys and head weights), before vLLM's forward of the layer: where the op takes the step it is launched
    here, on the calling stream, and what comes back is the tensor ``wq_index`` is to hand vLLM in the index
    query's place (nothing writes it); the query gather, the index's preparation and the indexer are then
    answered from the op's results (``query_gathered``, ``prepared``, ``indexed``). Else None, nothing launched or
    kept: the layer's forward runs as before, as in every eager step (the first of which warms the op).
    ``aligned``: a tensor dense and 16-byte aligned, the route's own copy of one that is not (kept for its step).
    The caller withdraws the step after the forward (``withdraw``)."""
    step = _STEP
    step.layer = step.call = step.index_q = step.query = None
    step.is_done = False
    if not _is_hooked():
        return None
    dcp = _dcp()
    call = _step_call(w, q_c, keys, weights, aligned, dcp.world_size)
    if call is None:
        return None
    device, rows, requests = q_c.device, q_c.shape[0], call["block_table"].shape[0]
    capturing = _capturing(q_c)
    if not capturing and device not in _WARMED:
        _warm(call, dcp)
    if (rows, requests) not in _committed_steps():
        _once(f"{rows} rows of {requests} requests, none of the committed schemas' steps")
        return None
    if not capturing:
        if "eager" not in _SEEN:
            _SEEN.add("eager")
            _LOGGER.warning(
                "aklr DSA mid route leaves eager steps to vLLM's query gather and index (first: %d rows): it "
                "takes a step inside a graph capture",
                rows,
            )
        return None
    reason, package = _agreed(call, (device, rows, requests, "capture"), dcp.cpu_group)
    if reason is not None:
        return None
    if (device, package) not in _GROUPS:
        _once(
            f"first reached inside a graph capture ({rows} rows): the peer memory is set up, and every committed "
            "step warmed, at an eager call"
        )
        return None
    if _group(device, package, dcp) is None:
        return None
    _merge_inputs(w, rows, dcp.world_size)
    outputs = _served(call)
    step.layer, step.call = w, call
    step.query = (outputs["q_payload"], outputs["q_scales"])
    step.index_q = torch.empty(rows, INDEX_HEADS * HEAD_DIM, dtype=torch.bfloat16, device=device)
    if rows not in _SERVED:
        _SERVED.add(rows)
        _LOGGER.warning(
            "aklr DSA mid route serves: first at %d rows (%d requests) in a graph capture", rows, requests
        )
    return step.index_q


def _held(step: _Step, what: str) -> RuntimeError:
    """The error of a call of the layer's forward that is not the one the op's results were to be handed at."""
    return RuntimeError(
        f"aklr DSA mid: the op ran the layer's query gather and index, and {what}; vLLM's own launch would read "
        f"what nothing wrote: {_layout(step.call)} ({_SWITCH})"
    )


def query_gathered(w, q_c):
    """Asked by the query gather's route: the rows of vLLM's query buffer where the op ran layer ``w``'s step on
    ``q_c`` (nothing is launched), else None, and the query gather is vLLM's as before."""
    step = _STEP
    if step.layer is None or step.layer is not w:
        return None
    if not _same(q_c, step.call["q_c"]) or q_c.shape != step.call["q_c"].shape:
        raise _held(step, "the query gather's call is of another q_c")
    return step.call["q_lat"]


def prepared(w, index_q):
    """Asked by the DSA prologue's route of ``akr_dsa.prologue_b``: the op's (q_payload, q_scales) where it ran
    layer ``w``'s step and ``index_q`` is the tensor ``hand_over`` gave for the index query (nothing is launched:
    vLLM passes them on to ``_fp4_indexer``, whose route answers with ``indexed``), else None."""
    step = _STEP
    if step.layer is None or step.layer is not w:
        return None
    if not _same(index_q, step.index_q):
        raise _held(step, "the index's preparation is called with another index query")
    return step.query


def indexed(q_payload, out, scores) -> bool:
    """Asked by the indexer's route: whether the call's q_payload is the op's of a step it ran, whose keys it
    stored and whose top-k and score rows (``out``, ``scores``: vLLM's buffers, whose first rows the op wrote) it
    filled: nothing is left to launch."""
    step = _STEP
    if step.layer is None or q_payload is not step.query[0]:
        return False
    if not _same(out, step.call["indices"]) or scores is None or not _same(scores, step.call["scores"]):
        raise _held(step, "the indexer's call is on other top-k or score rows")
    step.is_done = True
    return True


def withdraw(w) -> bool:
    """Forget layer ``w``'s step; whether the op ran it and vLLM's forward left its results untaken (its indexer
    was not called with the op's query): the forward then launched on tensors nothing wrote, or not at all."""
    step = _STEP
    is_untaken = step.layer is w and not step.is_done
    step.layer = step.call = step.index_q = step.query = None
    step.is_done = False
    return is_untaken
