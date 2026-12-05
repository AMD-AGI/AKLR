# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA back op's api and its vLLM routes.

A DSA layer's multi-stream decode in vLLM's Kimi-K3.1 image (``models/kimi_k3/amd/dsa.py``) runs, after the query
gather on the main stream (``_ms_q``: ``akr_dsa.qgather``):

- on the auxiliary stream (``_ms_indexer``): the index's query projection and the FP4 indexer, then the DCP top-k
  merge (``akr_dsa.gather_merge``, AKLR's ``kimi_k3_dcp_topk_merge`` where its route serves) and the event
  ev_merge, then g_proj (the output gate) and the event ev_done;
- on the main stream (``MLAAttention._akr_decode``): the sparse backend's ``forward_mqa``, which waits for
  ev_merge and takes the merge's slots (``take_pending``) for the sparse MLA (``akr_dsa.sparse_mla_decode``), then
  ``akr_dsa.combine``, which waits for ev_done and launches the DCP combine with the gate folded in.

The op is the merge, the sparse MLA and the combine in one launch. No function of vLLM's is replaced: four of the
calls above are handed over, and vLLM's own code around them runs as it is.

``akr_dsa.qgather`` (``query_gather``)
    vLLM's own query gather (or ``kimi_k3_dsa_mid``'s rows of the query buffer, where that op ran the layer's
    query gather and index: ``dsa_mid.api``); the route only notes which layer it ran for and the query it
    gathered, for the three calls that follow in that layer's step.
``akr_dsa.gather_merge`` (the merge's route, ``dcp_topk_merge.api``, which asks ``merge_handed``)
    asked only for a call the merge's own route would serve with its kernel (the rows of its committed schemas, a
    DCP group of 8, its group set up, its rows warmed and checked). Where this op takes the layer's step, nothing
    is launched on the auxiliary stream: the route keeps the merge's operands and hands vLLM two empty tensors in
    the slots' and the row pointer's place. vLLM records ev_merge behind the indexer and runs g_proj as before.
``akr_dsa.sparse_mla_decode`` (``sparse_mla_decode``)
    reached once ``take_pending`` has made the main stream wait for ev_merge, that is for the indexer's scores:
    the one join that is left while the index runs on the auxiliary stream. Called with the two empty tensors, it
    launches nothing: it keeps the query, the cache's rows and the scale, and hands back two empty tensors in the
    partial output's and the LSE's place.
``akr_dsa.combine`` (``combine``)
    called with those two, it makes the main stream wait for ev_done (the gate: g_proj's, or the tensor
    ``kimi_k3_dsa_pre`` made at the layer's head, which g_proj then only hands back), marks the layer joined,
    launches the op on the main stream into the layer's output, and marks the gate folded, as vLLM's combine does:
    ``_ms_join`` then has nothing to wait for and no gate to apply.

A step is taken where the merge's call is the noted layer's and all of this holds, read where the merge is called:
the layer is in its multi-stream decode with the gathered query pending and amd_kernels' sparse MLA and combine
on; the step is one of the committed schemas' (decode rows and requests: 5 rows of one request, 10 of two, 40
of eight); every
DCP rank's dispatcher serves the op on the step's tensors (the real ones but the gate and the output, which do not
exist yet and are stood in for by shape; the ranks agree with a collective at a step shape's first call); and the
op's group is set up and its committed steps warmed, which the first eager merge of a layer the op can take does
whatever that step's rows (a capture that comes before any is left to today's path). Everything else stays
today's path: AKLR's merge on the auxiliary stream, amd_kernels' sparse MLA and combine. ``AKLR_DISABLE=kimi_k3_dsa_back@1.0`` closes the dispatcher, so no step is
taken.

Once the merge is handed over nothing has made the layer's slots, so the two calls that follow must be the ones
they were handed for: a call that carries the handed tensors but another query, cache or layer raises, as does a
dispatcher that declines the launch every rank agreed to (the other ranks have launched it). What the routes keep
is dropped when the combine takes it, at the layer's next query gather and at the next merge call: it holds the
step's tensors no longer than the step's layer needs them.

A step the op does not take (any other row count) runs vLLM's three launches, the merge on the auxiliary stream:
in a captured graph each of the main stream's two waits for that stream (for ev_merge before the sparse MLA, for
ev_done before the combine) cuts the graph where it joins, and the launch behind a join starts some 6 to 8 us
after the one before it ended, although what it waits for is long done. The routes move what those waits are for
onto the main stream (``AKLR_VLLM_DSA_ON_MAIN``, a comma list of ``merge`` and ``gate``, names the ones to move:
unset, both; ``none``, neither, vLLM's placement):

``merge``
    the merge's route (``merge_on_main``) keeps its launch, and this module's route of the sparse backend's
    call makes it right before the sparse MLA, on the stream that has by then waited for ev_merge (now only the
    indexer's scores): no join lies between the merge and the sparse MLA.
``gate``
    from the layer's query gather to its sparse backend's call, the layer's g_proj is one that launches on the
    stream the query gather ran on wherever it is called (``_OnStream``; vLLM calls it on the auxiliary stream,
    behind the index): the gate is then made behind the query gather, beside the auxiliary stream's index, and
    vLLM's combine runs without its wait for ev_done (``combine``): no join lies between the sparse MLA and the
    combine.

The route logs, once a placement, row count and capture, ``aklr DSA placement: <what>, at <rows> rows (<in a
graph capture | eager>)``.

The kernel keeps its group's state in its own sources (their ``runtime.py``), set up over vLLM's DCP group
through the module of the kernel the dispatcher serves with; its in-kernel waits last as long as vLLM waits for a
step, and its FAILED word is watched after every step (the merge's ``failstop``). The route logs, once a worker
and row count, ``aklr DSA back route serves: first at <rows> rows (<requests> requests)``; once a reason,
``aklr DSA back route falls back: <reason>``; and ``aklr DSA back: <n> steps run eagerly ...`` for its warm-up."""

from __future__ import annotations

import functools
import importlib
import json
import logging
import os

import torch
import torch.distributed as dist

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.dcp_topk_merge import failstop
from aklr.plugins.vllm.models.kimi_k3.dsa_back.contract import KIMI_K3_DSA_BACK
from aklr.plugins.vllm.models.kimi_k3.dsa_back.reference import (
    KV_LORA_RANK,
    LOCAL_HEADS,
    ROPE_DIM,
    V_HEAD_DIM,
)
from aklr.plugins.vllm.models.kimi_k3.dsa_mid import api as dsa_mid

__all__ = ["kimi_k3_dsa_back"]

_LOGGER = logging.getLogger(__name__)
_VERSIONS = ("0.0.0+kk31.020490a.rocm100.rocm100",)
_GROUP = "kimi_k3.dsa_back"
_AKR_DSA = "vllm.models.kimi_k3.amd.akr_dsa"
_RECORD = KV_LORA_RANK + 16 + 2 * ROPE_DIM
_SWITCH = "AKLR_DISABLE=kimi_k3_dsa_back@1.0 runs vLLM's three launches"
_STOPPED = (
    "Kimi-K3 DSA back: a DCP rank gave up an in-kernel wait in this step or before (each rank's BackGroup.health "
    f"records its own); stopping ({_SWITCH})"
)
_SEEN: set[str] = set()
# the row counts whose first served step this worker has logged
_SERVED: set[int] = set()
# the group state by (device, the serving kernel's package), None where the ranks agreed it cannot be set up
_GROUPS: dict[tuple[torch.device, str], object | None] = {}
# the devices whose committed steps every rank has run eagerly (``_warm``)
_WARMED: set[torch.device] = set()
# the dispatcher's agreed verdict by (device, rows, requests, capturing or the warm-up): (None, the serving kernel's
# package) where it serves the step, else (the reason, None)
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}


class _Step:
    """A DSA layer's step between its query gather and its combine: the layer whose query gather ran last and
    the query it gathered; once the merge's call is handed over, what the calls after it are held to and the
    op's call as far as it is known (``kept``); a merge whose launch is the sparse backend's route's to make
    (``merge``: its slots, its row pointer, the launch, its rows); the layer whose g_proj is an ``_OnStream`` for
    now, with its own (``swapped``); and the gate that one made on the main stream (``gate``)."""

    layer = None
    q = None
    kept: dict | None = None
    merge: dict | None = None
    swapped: tuple | None = None
    gate = None


_STEP = _Step()
_ON_MAIN = "AKLR_VLLM_DSA_ON_MAIN"
# what the routes place on a DSA layer's main stream unless _ON_MAIN lists otherwise
_PLACEMENTS = frozenset({"merge", "gate"})
# the placements logged, each once
_PLACED: set[tuple] = set()
# an event that is never recorded: a stream's wait for it is none
_UNRECORDED: list = []


def _on_main() -> frozenset[str]:
    """What moves from a DSA layer's auxiliary stream to its main stream: "merge" and "gate", or, where
    ``AKLR_VLLM_DSA_ON_MAIN`` is set, the ones it lists (``none``: neither)."""
    listed = os.environ.get(_ON_MAIN)
    if listed is None:
        return _PLACEMENTS
    asked = frozenset(listed.replace(" ", "").split(",")) - {"", "none"}
    if asked - _PLACEMENTS:
        _once(f"{_ON_MAIN}={listed}: only merge, gate and none are placements")
    return asked & _PLACEMENTS


def _placed(what: str, rows: int) -> None:
    """Log a placement a step got, once a placement, row count and capture."""
    key = (what, rows, torch.cuda.is_current_stream_capturing())
    if key not in _PLACED:
        _PLACED.add(key)
        _LOGGER.warning(
            "aklr DSA placement: %s, at %d rows (%s)", what, rows, "in a graph capture" if key[2] else "eager"
        )


def merge_on_main(scores, slots, indptr, launch) -> bool:
    """Asked by the merge's route (``dcp_topk_merge.api.gather_merge``) of a call it is about to launch on the
    layer's auxiliary stream, into ``slots`` and ``indptr``: where the merge is one ``_on_main`` places and
    the call is the noted layer's merge in its multi-stream decode, whose sparse backend asks amd_kernels'
    sparse MLA with that merge's slots (so this module's route of that call is reached, on the main stream,
    behind its wait for ev_merge), ``launch`` is kept for that route, which makes it there. True where it is
    kept: the route then launches nothing and hands vLLM ``slots`` and ``indptr`` as they are."""
    step = _STEP
    step.merge = None
    w = step.layer
    state = getattr(w, "ms_state", None)
    if (
        "merge" not in _on_main()
        or state is None
        or state.stage != 1
        or state.q_lat is None
        or state.q_lat is not step.q
        or scores.data_ptr() != w.indexer.dcp_scores.data_ptr()
        or getattr(w.mla_attn.impl, "_akr_dsa", None) is None
    ):
        return False
    step.merge = dict(slots=slots, indptr=indptr, launch=launch, rows=scores.shape[0])
    return True


class _OnStream(torch.nn.Module):
    """A layer's g_proj from its query gather to its sparse backend's call: called on another stream than
    ``stream`` (on the auxiliary stream of a multi-stream decode), it launches on ``stream`` and notes its result
    as the gate made there; called on ``stream`` it is the layer's own. What else is read of it is the layer's
    own."""

    def __init__(self, module, stream):
        super().__init__()
        self.module, self.stream = module, stream

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("module"), name)

    def forward(self, x):
        if torch.cuda.current_stream() == self.stream:
            return self.module(x)
        with torch.cuda.stream(self.stream):
            result = self.module(x)
        _STEP.gate = result[0]
        return result


def _gate_onto_this_stream(w) -> None:
    """Where the gate is one ``_on_main`` places and layer ``w`` is in its multi-stream decode: its g_proj is,
    from here (its query gather, on the main stream) until ``_gate_back``, one that launches on this stream."""
    step = _STEP
    step.gate = None
    state, g_proj = getattr(w, "ms_state", None), getattr(w, "g_proj", None)
    if "gate" in _on_main() and g_proj is not None and state is not None and state.stage == 1:
        w.g_proj = _OnStream(g_proj, torch.cuda.current_stream())
        step.swapped = (w, g_proj, w.g_proj)


def _gate_back() -> None:
    """The layer's own g_proj again, where ``_gate_onto_this_stream`` put another and it is still there: at the
    layer's sparse backend's call (vLLM has called g_proj by then), at its combine and at the next query
    gather."""
    swapped, _STEP.swapped = _STEP.swapped, None
    if swapped is not None and swapped[0].g_proj is swapped[2]:
        swapped[0].g_proj = swapped[1]


@api(KIMI_K3_DSA_BACK)
def kimi_k3_dsa_back(
    scores,
    local_idx,
    block_table,
    q,
    kv_latent,
    kv_scale,
    kv_rope,
    w_uv_t,
    gate,
    seq_lens,
    query_start_loc,
    dcp_size=8,
    page_size=1152,
    storage="row_major",
    block_stride=64,
    sm_scale=576**-0.5,
    out=None,
): ...


def _once(reason: str) -> None:
    """Log each distinct reason the route leaves a step to today's path, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.warning("aklr DSA back route falls back: %s", reason)


@functools.cache
def _committed_steps() -> frozenset[tuple[int, int]]:
    """The steps the committed schemas serve, (decode rows, requests): any other stays today's path before the
    dispatcher's verdict, which every rank agrees on with a collective at each new step."""
    paths = committed_schema_paths(op_dir(KIMI_K3_DSA_BACK.op_package))
    workloads = [w["axes"] for path in paths for w in json.loads(path.read_text())["workloads"]]
    return frozenset((axes["n_rows"], axes["n_seqs"]) for axes in workloads)


def _dcp():
    """vLLM's DCP group."""
    from vllm.distributed import get_dcp_group

    return get_dcp_group()


def _wait_seconds(least: float) -> float:
    """How long a wait of the kernel on the other ranks lasts before it gives up and fail-stops the server: as long
    as vLLM itself waits for a step (``VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS``), and no less than the kernel's own
    ``least`` (the merge's route's bound, for the merge's reason: a rank's host can stall for longer than the
    kernel's 10 s with nothing wrong)."""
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


def _parts(kv_rows) -> dict | None:
    """The op's three parts of vLLM's flat rows of fp8_ds_mla records, each a view of the rows' bytes; None where
    the rows are not records the op can view (another width or element, rows not whole 4 bytes apart or from
    their storage's start: a record's scales are read as float32)."""
    if (
        kv_rows.dim() != 2
        or kv_rows.shape[1] != _RECORD
        or kv_rows.element_size() != 1
        or kv_rows.stride(1) != 1
        or kv_rows.stride(0) % 4
        or kv_rows.storage_offset() % 4
    ):
        return None
    rows = kv_rows.view(torch.uint8)
    return dict(
        kv_latent=rows[:, :KV_LORA_RANK].view(torch.float8_e4m3fn).unsqueeze(1),
        kv_scale=rows[:, KV_LORA_RANK : KV_LORA_RANK + 16].view(torch.float32).unsqueeze(1),
        kv_rope=rows[:, KV_LORA_RANK + 16 :].view(torch.bfloat16).unsqueeze(1),
    )


def _same(a, b) -> bool:
    """Whether ``a`` is ``b``'s bytes: vLLM slices a buffer anew at each call."""
    return a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.dtype == b.dtype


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


def _step_call(step, scores, local_idx, token_pages, page_size, block_stride_rows, world) -> dict | None:
    """The op's call of the noted layer's step whose merge vLLM calls with these operands: the step's own tensors,
    and stand-ins by shape for the gate and the output, which vLLM has not made yet. None where the layer's step
    is not one the op can take whatever its rows and the dispatcher's verdict, with the reason logged once where
    it is worth a line."""
    w = step.layer
    state = getattr(w, "ms_state", None)
    # the noted layer is in its multi-stream decode, between its query gather and its attention, and this is its
    # merge: the calls that follow are then the sparse backend's and the combine's on the gathered query
    if (
        w is None
        or state is None
        or state.stage != 1
        or state.q_lat is None
        or state.q_lat is not step.q
        or scores.dim() != 2
        or scores.shape[0] != state.rows
        or step.q.shape[0] != state.rows
        or scores.data_ptr() != w.indexer.dcp_scores.data_ptr()
    ):
        return None
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.attention.attention import get_attention_context
    from vllm.models.kimi_k3.amd import akr_dsa
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    rows = scores.shape[0]
    attention = w.mla_attn
    w_uv_t = getattr(attention, "akr_w_uv_t", None)
    if w_uv_t is None or not (akr_dsa.on("SPARSE_MLA") and akr_dsa.on("COMBINE")):
        _once("amd_kernels' sparse MLA or combine is off, or the layer has no W_UV of theirs")
        return None
    metadata = get_forward_context().attn_metadata[attention.layer_name]
    if metadata.num_prefills:
        return None
    # the requests' tables as vLLM's decode hands them to its combine (``MLAAttention._akr_decode``)
    decode = getattr(metadata, "decode", None)
    seq_lens = decode.seq_lens if decode is not None else metadata.seq_lens[: metadata.num_decodes]
    query_start_loc = metadata.query_start_loc[: metadata.num_decodes + 1]
    _, _, kv_cache, _ = get_attention_context(attention.layer_name)
    kv_rows, stride_rows = flat_kv_row_view(kv_cache, metadata.block_size)
    parts = _parts(kv_rows)
    if parts is None or stride_rows != block_stride_rows or metadata.block_size != page_size:
        _once(
            f"a cache the op does not read: rows {tuple(kv_rows.shape)}/{tuple(kv_rows.stride())} "
            f"{str(kv_rows.dtype).removeprefix('torch.')}, pages of {metadata.block_size} tokens {stride_rows} rows "
            f"apart (the merge's call: {page_size}, {block_stride_rows})"
        )
        return None
    return dict(
        scores=scores,
        local_idx=local_idx,
        block_table=token_pages,
        q=step.q,
        **parts,
        w_uv_t=w_uv_t,
        gate=torch.empty(rows, LOCAL_HEADS * V_HEAD_DIM, dtype=torch.bfloat16, device=scores.device),
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        dcp_size=world,
        page_size=int(page_size),
        storage="strided_rows",
        block_stride=int(block_stride_rows),
        sm_scale=float(attention.impl.scale),
        out=torch.empty(rows, LOCAL_HEADS, V_HEAD_DIM, dtype=torch.bfloat16, device=scores.device),
    )


def _agreed(call: dict, key, cpu_group) -> tuple[FallbackReason | None, str | None]:
    """The dispatcher's verdict on the call, the same on every rank of ``cpu_group``: (None, the package of the
    kernel it serves the call with) where every rank's serves it, else (the reason of the first rank, in rank
    order, whose declines it, None), logged once with the rule the call breaks where it is out of the contract. Agreed at a key's first call, which every rank reaches at the
    same point, and kept for the key's later calls, but for NOT_WARMED: a Point warms at its first eager call."""
    if key in _VERDICTS:
        return _VERDICTS[key]
    served = kimi_k3_dsa_back.serving(**call)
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

            rule = f" ({declined_rule(KIMI_K3_DSA_BACK, call)})"
        _once(f"the dispatcher's verdict: {verdict.value}{rule}: {_layout(call)}")
    # the kernel's module (aklr's Python builders' metadata): its package holds the kernel's other sources
    package = None if verdict is not None else served.misc["module_name"].rpartition(".")[0]
    if verdict is not FallbackReason.NOT_WARMED:
        _VERDICTS[key] = (verdict, package)
    return verdict, package


def _served(call: dict) -> None:
    """The op on a call every rank's dispatcher agreed to serve: this rank declining it now would leave the others
    waiting in the kernel, so it raises instead."""
    out = kimi_k3_dsa_back(**call)
    if isinstance(out, FallbackReason):
        raise RuntimeError(
            f"aklr DSA back: this rank's dispatcher declines ({out.value}) a step every DCP rank's agreed to serve; "
            f"the other ranks have launched it: {_layout(call)} ({_SWITCH})"
        )


def _warm(call: dict, dcp) -> None:
    """Every committed step run once, eagerly, through the dispatcher (which serves a Point inside a graph capture
    only once it ran outside one), the kernel's group set up before the first: on every rank at the same point, in
    the same order, at the first eager merge of a layer the op can take, whatever that step's rows (a capture of a
    committed step may come before any eager one). On the layer's own cache and W_UV; a rank's other operands:
    its own distinct real scores (a ramp offset by its rank), every candidate live in the cache's first page, a
    zero query and gate, requests of equal rows."""
    device = call["scores"].device
    _WARMED.add(device)
    topk, page, world = call["scores"].shape[1], call["page_size"], dcp.world_size
    ramp = torch.arange(topk, device=device, dtype=torch.float32) * world + dcp.rank_in_group
    tokens = torch.arange(topk, device=device, dtype=torch.int32) % page
    warmed = []
    for rows, requests in sorted(_committed_steps()):
        step = call | dict(
            scores=ramp.expand(rows, topk).contiguous(),
            local_idx=tokens.expand(rows, topk).contiguous(),
            block_table=torch.zeros(rows, 1, dtype=torch.int32, device=device),
            q=torch.zeros(rows, *call["q"].shape[1:], dtype=call["q"].dtype, device=device),
            gate=torch.zeros(rows, LOCAL_HEADS * V_HEAD_DIM, dtype=torch.bfloat16, device=device),
            seq_lens=torch.ones(requests, dtype=torch.int32, device=device),
            query_start_loc=torch.arange(requests + 1, dtype=torch.int32, device=device) * (rows // requests),
            out=torch.empty(rows, LOCAL_HEADS, V_HEAD_DIM, dtype=torch.bfloat16, device=device),
        )
        reason, package = _agreed(step, (device, rows, requests, "warm-up"), dcp.cpu_group)
        if reason is None and _group(device, package, dcp) is not None:
            _served(step)
            warmed.append(f"{rows} rows of {requests}")
    _LOGGER.warning(
        "aklr DSA back: %d steps run eagerly before any graph capture (%s)", len(warmed), ", ".join(warmed)
    )


@vllm_route("vllm.models.kimi_k3.amd.dsa._ms_q", f"{_AKR_DSA}.qgather", versions=_VERSIONS, group=_GROUP)
def query_gather(w, q_c):
    """The query gather of layer ``w``: vLLM's own, or, where ``kimi_k3_dsa_mid`` ran the layer's query gather
    and index already (``dsa_mid.api.hand_over``), the rows of vLLM's query buffer it wrote, with no launch. Notes
    the layer and the query gathered for the three calls that follow in the layer's step, and drops what an
    earlier step left. Behind vLLM's own gather the layer's gate is placed on this stream where that is asked
    for (``_gate_onto_this_stream``)."""
    step = _STEP
    step.layer = step.q = step.kept = step.merge = None
    _gate_back()
    q = dsa_mid.query_gathered(w, q_c)
    step.layer = w
    if q is None:
        q = original(query_gather)(w, q_c)
        # (a layer whose gather kimi_k3_dsa_mid ran has its gate from kimi_k3_dsa_pre: nothing to place)
        _gate_onto_this_stream(w)
    step.q = q
    return q


def merge_handed(scores, local_idx, token_pages, page_size, block_stride_rows, capturing):
    """Asked by the merge's route (``dcp_topk_merge.api.gather_merge``) of a call it would serve with its own
    kernel: where this op takes the layer's step, the two empty tensors the route hands vLLM in the slots' and the
    row pointer's place (nothing is launched: the op's launch, at the combine, has the merge in it), the merge's
    operands kept for it; else None, and the merge's route serves the call as before."""
    step = _STEP
    step.kept = None
    if step.layer is None:
        return None
    dcp = _dcp()
    call = _step_call(step, scores, local_idx, token_pages, page_size, block_stride_rows, dcp.world_size)
    if call is None:
        return None
    device, rows, requests = scores.device, scores.shape[0], call["seq_lens"].shape[0]
    if not capturing and device not in _WARMED:
        _warm(call, dcp)
    if (rows, requests) not in _committed_steps():
        _once(f"{rows} rows of {requests} requests, none of the committed schemas' steps")
        return None
    reason, package = _agreed(call, (device, rows, requests, capturing), dcp.cpu_group)
    if reason is not None:
        return None
    if capturing and (device, package) not in _GROUPS:
        _once(
            f"first reached inside a graph capture ({rows} rows): the peer memory is set up, and every committed "
            "step warmed, at an eager call"
        )
        return None
    if _group(device, package, dcp) is None:
        return None
    slots = torch.empty(0, dtype=torch.int32, device=device)
    indptr = torch.empty(0, dtype=torch.int32, device=device)
    step.kept = dict(call=call, attention=step.layer.mla_attn, slots=slots, indptr=indptr, partial=None)
    return slots, indptr


def _held(kept: dict, what: str) -> RuntimeError:
    """The error of a call that carries a handed-over step's tensors and is not the call they were handed for."""
    return RuntimeError(
        f"aklr DSA back: the layer's merge was handed over to the op, and {what}; nothing has made the layer's "
        f"slots: {_layout(kept['call'])} ({_SWITCH})"
    )


@vllm_route(
    "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse.ROCMAiterMLASparseImpl.forward_mqa",
    f"{_AKR_DSA}.sparse_mla_decode",
    versions=_VERSIONS,
    group=_GROUP,
)
def sparse_mla_decode(q, kv_rows, indptr, slots, scale, out_dtype):
    """The sparse backend's call for a step whose merge was handed over (its slots and row pointer are the two
    empty tensors ``merge_handed`` gave): nothing is launched; the query, the cache's rows and the scale are held
    to the step's and kept, and two empty tensors go back in the partial output's and the LSE's place. Any other
    call is amd_kernels' (or the stock kernel's) as before; where the call's slots and row pointer are those of
    a merge whose launch was kept for here (``merge_on_main``), that launch is made first, on this stream."""
    _gate_back()
    merge, _STEP.merge = _STEP.merge, None
    if merge is not None and slots is merge["slots"] and indptr is merge["indptr"]:
        merge["launch"]()
        _placed("the merge on the sparse MLA's stream", merge["rows"])
    kept = _STEP.kept
    if kept is None or slots is not kept["slots"] or indptr is not kept["indptr"]:
        _STEP.kept = None
        return FallbackReason.OUT_OF_CONTRACT
    call = kept["call"]
    rows = _parts(kv_rows)
    if (
        not _same(q, call["q"])
        or rows is None
        or not _same(rows["kv_latent"], call["kv_latent"])
        or out_dtype != torch.bfloat16
    ):
        _STEP.kept = None
        raise _held(kept, f"the sparse backend's call is of another query, cache or output ({out_dtype})")
    call["sm_scale"] = float(scale)
    kept["partial"] = (
        torch.empty(0, dtype=torch.bfloat16, device=q.device),
        torch.empty(0, dtype=torch.float32, device=q.device),
    )
    return kept["partial"]


@vllm_route(
    "vllm.model_executor.layers.attention.mla_attention.MLAAttention._akr_decode",
    f"{_AKR_DSA}.combine",
    versions=_VERSIONS,
    group=_GROUP,
)
def combine(layer, attn_out, lse, out3d, seq_lens, query_start_loc):
    """The combine's call for a step whose merge and sparse MLA were handed over (its partial output and LSE are
    the two empty tensors ``sparse_mla_decode`` gave): the op's launch, on the calling stream, into ``out3d``,
    the gate folded in. As vLLM's combine with a gate does, the stream first waits for the auxiliary stream's
    ev_done (unless the gate is one g_proj launched on this stream) and the layer is marked joined, and after
    the launch its gate is marked folded. Returns True, as
    vLLM's combine that ran. Any other call is vLLM's own combine as before; where the layer's gate is the one
    g_proj made on this stream (``_OnStream``), that combine runs without its wait for ev_done."""
    step = _STEP
    _gate_back()
    kept, step.kept = step.kept, None
    made, step.gate = step.gate, None
    if (
        kept is None
        or kept["partial"] is None
        or attn_out is not kept["partial"][0]
        or lse is not kept["partial"][1]
    ):
        state = getattr(layer, "_akr_ms_state", None)
        if made is None or state is None or state.gate is not made:
            return FallbackReason.OUT_OF_CONTRACT
        return _unjoined(layer, state, attn_out, lse, out3d, seq_lens, query_start_loc)
    step.layer = step.q = None
    call = kept["call"]
    rows = call["scores"].shape[0]
    state = getattr(layer, "_akr_ms_state", None)
    gate = None if state is None else state.gate
    if layer is not kept["attention"] or gate is None or gate.shape[0] < rows or seq_lens is None:
        raise _held(kept, "the combine's call is another layer's, or has no gate or no requests' lengths")
    call = call | dict(gate=gate[:rows], seq_lens=seq_lens, query_start_loc=query_start_loc, out=out3d)
    # a gate of the auxiliary stream's: join it before the launch, as vLLM's combine does. One g_proj launched on
    # this stream (``_OnStream``) needs no join: the launch then follows the wait for the indexer's scores alone
    if made is None or made is not gate:
        torch.cuda.current_stream().wait_event(state.ev_done)
    else:
        _placed("the gate on this stream and the op without the join", rows)
    state.joined = True
    _served(call)
    state.folded = True
    if rows not in _SERVED:
        _SERVED.add(rows)
        _LOGGER.warning("aklr DSA back route serves: first at %d rows (%d requests)", rows, seq_lens.shape[0])
    return True


def _unjoined(layer, state, attn_out, lse, out3d, seq_lens, query_start_loc):
    """vLLM's combine of a step whose gate was launched on this stream: as it is, but that its wait for the
    auxiliary stream's ev_done before the launch is none (for the length of the call the layer's ev_done is an
    event never recorded): this stream has run all the combine reads. The layer is marked joined by that combine
    as ever; where it does not take the gate, vLLM's join waits for the real event afterwards."""
    if not _UNRECORDED:
        _UNRECORDED.append(torch.cuda.Event())
    recorded, state.ev_done = state.ev_done, _UNRECORDED[0]
    try:
        done = original(combine)(layer, attn_out, lse, out3d, seq_lens, query_start_loc)
    finally:
        state.ev_done = recorded
    if done:
        _placed("the gate on the sparse MLA's stream and the combine without its join", attn_out.shape[0])
    return done
