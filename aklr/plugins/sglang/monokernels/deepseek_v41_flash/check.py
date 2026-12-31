# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The check switch (AKLR_PLUGIN_SGLANG_MONO_CHECK=1) for DeepSeek-V4.1-Flash: a step sglang hands over is
computed by sglang's own code, whose results are the step's. Each part AKLR has a kernel for is computed by
the kernel too, on the inputs sglang's is given, and the log tells how the two compare. The draft model's
steps alike (CheckedDraftMonoRunner).

It judges nothing: whether a kernel is right is told by its evaluation against the Reference.

A step captured into a CUDA graph is run by Python once, so nothing of it can be compared: start the server
with --disable-decode-cuda-graph.
"""

from collections.abc import Callable
from typing import Any

import torch
from sglang.kernels.ops.layernorm.mhc import hc_broadcast, mhc_combine, mhc_stream_mean
from sglang.srt.distributed import get_tp_group
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.models.deepseek_v4_mhc import HcPending, HcState
from sglang.srt.models.deepseek_v4_platform_stage import forward_layer_fused_boundary
from sglang.srt.runtime_context import get_exec, get_parallel

from aklr.core.logger import logger
from aklr.plugins.sglang.monokernels.choose import CHECK_ENV
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.draft import LAYER_KIND, DraftMonoRunner
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.layers.reference import (
    CANDIDATE_BLOCKS,
    RECORD_BYTES,
    SCALE_BYTES,
    STREAMS,
)
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.spec import (
    MonoRunner,
    StreamState,
    StreamStateMaker,
    add_mlp_out,
)

COMPARED_STEPS = 10  # the steps compared of each number of rows: a step logs a line a layer
COLUMNS = ("out dB (worst)", "added dB (worst)", "pre", "KV", "top-k")
LEGEND = (
    "A step's lines tell how AKLR's kernel of a layer compares with sglang's own layer on the same inputs:"
    " out is the streams the layer leaves, its MoE's output added, and added what it added to the streams it"
    " was given, by the SNR in dB of all rows and of the worst one; pre, the largest difference of what it"
    " weighs them by for the next layer; KV, the bytes alike of the entries it wrote of its window and of the"
    " compressed KV; top-k, the slots alike it selected. embed, engram and final, which are no layers, have"
    " their output's SNR alone. no kernel: none was picked for a call like it when the server started."
)


# ---- Comparing a kernel's result with sglang's own ----


def _format_line(index: Any, part: str, cells: list[str]) -> str:
    return (f"{index:>4} {part:<23}" + "".join(f"{cell:<20}" for cell in cells)).rstrip()


def _format_snr(ours: torch.Tensor, theirs: torch.Tensor) -> str:
    """The SNR in dB of ours against theirs, and of the worst row of it."""
    if torch.equal(ours, theirs):
        return "same"
    ours, theirs = ours.float().flatten(1), theirs.float().flatten(1)
    signal, noise = theirs.square().sum(-1), (ours - theirs).square().sum(-1)
    every, worst = 10 * torch.log10(signal.sum() / noise.sum()), 10 * torch.log10(signal / noise).min()
    return f"{every:.1f} ({worst:.1f})"


def _format_alike(alike: torch.Tensor) -> str:
    return f"{100 * alike.float().mean():.1f}%"


def _add_mlp_out_copy(stream: StreamState, layer: Any) -> torch.Tensor:
    """add_mlp_out, the stream left as it is: the sum over the ranks may be made in place."""
    return add_mlp_out(stream._replace(mlp_out=stream.mlp_out.clone()), layer)


def _written_entries(call: dict[str, Any]) -> list[tuple[str, torch.Tensor, Any]]:
    """What a call writes of sglang's caches: (the input's name, a view of it, the places written of that)."""
    written: list[tuple[str, torch.Tensor, Any]] = []

    def kv_entries(name: str, slots: torch.Tensor) -> None:
        cache = call[name].view(torch.uint8)
        page_bytes, values = cache.shape[1], RECORD_BYTES - SCALE_BYTES
        entries = page_bytes // RECORD_BYTES
        page, entry = slots.long() // entries, slots.long() % entries
        # a page holds its entries' values, then their scale codes
        for start, size in ((0, values), (entries * values, SCALE_BYTES)):
            first = page * page_bytes + start + entry * size
            written.append((name, cache.view(-1), first[:, None] + torch.arange(size, device=first.device)))

    kv_entries("window_cache", call["window_out_slots"])
    if "token_slots" in call:
        kv_entries("kv_cache", call["token_slots"] // (2 if "pending_pairs" in call else 1))
        slots = call["index_out_slots"].clamp(min=0)
        for name in ("index_keys", "index_key_codes"):
            keys = call[name].view(torch.uint8).flatten(0, 1).transpose(1, 2)  # a key a line of a page
            written.append((name, keys, (slots // keys.shape[1], slots % keys.shape[1])))
    if "pending_pairs" in call:
        places = call["row_requests"] * call["ring_size"] + call["positions"] % call["ring_size"]
        written.append(("pending_pairs", call["pending_pairs"], places))
    if "page_table" in call:
        written.append(("topk_slots", call["topk_slots"], slice(None)))
    return written


def _compare_layer(
    kernel: Callable[..., Any] | None,
    call: dict[str, Any],
    layer: Any,
    sglang_layer: Callable[[], StreamState],
) -> tuple[StreamState, tuple[Any, ...], list[str]]:
    """(what sglang's own layer leaves, what the kernel left beside its stream, the cells of the layer's
    line). The kernel is run first, on the caches as the layer finds them, and what it wrote is put back
    before sglang's layer runs.
    """
    if kernel is None:
        return sglang_layer(), (), ["no kernel"]
    given = _add_mlp_out_copy(StreamState(*(call[name] for name in StreamState._fields)), layer).float()
    written = _written_entries(call)
    kept = [held[at].clone() for _, held, at in written]
    out = kernel(**call)
    ours, rest = StreamState(*out[: len(StreamState._fields)]), out[len(StreamState._fields) :]
    entries = [held[at].clone() for _, held, at in written]
    for (_, held, at), copy in zip(written, kept, strict=True):
        held[at] = copy
    theirs = sglang_layer()
    mine, its = _add_mlp_out_copy(ours, layer), _add_mlp_out_copy(theirs, layer)
    kv, topk = [], "-"
    for (name, held, at), entry in zip(written, entries, strict=True):
        if name in ("window_cache", "kv_cache"):
            kv.append((entry == held[at]).flatten())
        elif name == "topk_slots":  # in any order
            topk = _format_alike(entry.sort(-1).values == held[at].sort(-1).values)
    cells = [
        _format_snr(mine, its),
        _format_snr(mine.float() - given, its.float() - given),
        f"{(ours.pre - theirs.pre).abs().max():.1e}",
        _format_alike(torch.cat(kv)),
        topk,
    ]
    return theirs, rest, cells


def _combined(stream: StreamState, layer: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """(the streams the last layer leaves as one, the streams side by side), by sglang's own code."""
    streams = _add_mlp_out_copy(stream, layer).flatten(1)
    return mhc_combine(streams, stream.pre, STREAMS, streams.dtype), streams


def _to_sglang_state(stream: StreamState) -> HcState:
    """A StreamState as sglang holds it between its layers."""
    mlp_out = get_tp_group().all_reduce(stream.mlp_out.clone())
    return HcState(HcPending(mlp_out, stream.residual, stream.post, stream.comb), stream.pre)


def _from_sglang_state(state: HcState, state_maker: StreamStateMaker) -> StreamState:
    """sglang's state between its layers as a StreamState: rank 0's part is the ranks' whole sum, the others'
    are zeros.
    """
    assert state.pre is not None
    if not isinstance(state.streams, HcPending):
        return state_maker.from_residual(state.residual, state.pre)
    owed = state.streams
    part = owed.rows if get_parallel().tp_rank == 0 else torch.zeros_like(owed.rows)
    return StreamState(part, owed.residual, owed.post.flatten(1), owed.comb, state.pre)


class _StepLog:
    """Which steps of a model are compared, and their lines, which rank 0 logs."""

    def __init__(self, what: str) -> None:
        self._what = what
        self._step_counts: dict[int, int] = {}  # the steps so far, by their rows
        self.lines: list[str] | None = None  # of the step being run, if it is compared
        graphs = get_exec().graph.cuda_graph_config
        self._eager = graphs is None or graphs.decode.backend == Backend.DISABLED
        told = f"compares the first {COMPARED_STEPS} steps of each number of rows. {LEGEND}"
        if not self._eager:
            told = (
                "compares nothing: the steps are captured into CUDA graphs. Add --disable-decode-cuda-graph"
            )
        logger.warning(
            "%s=1: %s's steps are computed by sglang's own code, and AKLR %s",
            CHECK_ENV,
            what,
            told,
            rank=0,
        )

    def run(self, rows: int, forward: Callable[[], Any]) -> Any:
        """A step's result, its lines logged if it is compared."""
        step = self._step_counts[rows] = self._step_counts.get(rows, 0) + 1
        self.lines = [_format_line("", "", list(COLUMNS))] if self._eager and step <= COMPARED_STEPS else None
        out = forward()
        if self.lines is not None:
            head = f"{CHECK_ENV}: {self._what}, step {step} of {rows} rows, AKLR's kernels against sglang's"
            logger.warning("%s", "\n".join([head, *self.lines]), rank=0)
        self.lines = None
        return out

    def compare(self, part: str, kernels: Any, call: dict[str, Any], theirs: torch.Tensor) -> None:
        """A line on a part whose kernel writes nothing but its outputs, the first of which is theirs."""
        if self.lines is None:
            return
        kernel = kernels(**call)
        cell = "no kernel"
        if kernel is not None:
            ours = kernel(**call)
            cell = _format_snr(ours if isinstance(ours, torch.Tensor) else ours[0], theirs)
        self.lines.append(_format_line("", part, [cell]))


class CheckedMonoRunner(MonoRunner):
    """MonoRunner, but a step's parts are sglang's own, each computed by AKLR's kernel too on the same inputs
    where there is one, for the first COMPARED_STEPS steps of each number of rows.
    """

    def __init__(self, model: Any, hf_config: Any, widths: tuple[int, ...]) -> None:
        super().__init__(model, hf_config, widths)
        self._log = _StepLog("the model")

    def forward(self, plan: Any, input_ids: torch.Tensor, *rest: Any, **named: Any) -> Any:
        return self._log.run(
            input_ids.shape[0],
            lambda: super(CheckedMonoRunner, self).forward(plan, input_ids, *rest, **named),
        )

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        theirs = hc_broadcast(self._backbone.embed_tokens(input_ids), STREAMS)
        call = {"input_ids": input_ids, "embed_weight": self._embed_weight}
        self._log.compare("embed", self._embed_kernels, call, theirs)
        return theirs

    def _run_engram(
        self,
        index: int,
        stream: StreamState,
        hash_ids: torch.Tensor,
        input_ids: torch.Tensor,
        forward_batch: Any,
    ) -> torch.Tensor:
        layer = self._backbone.layers[index]
        ids, streams = hash_ids[:, layer.engram.layer_hash_index], _add_mlp_out_copy(stream, layer)
        theirs = layer.engram(streams, ids, forward_batch, input_ids=input_ids)
        call = self._engram_call(index, stream, hash_ids, input_ids)
        self._log.compare("engram", self._engram_kernels, call, theirs)
        return theirs

    def _final(self, stream: StreamState) -> tuple[torch.Tensor, torch.Tensor]:
        combined, streams = _combined(stream, self._backbone.layers[-1])
        theirs = self._backbone.norm(combined)
        call = stream._asdict() | {"norm_weight": self._norm_weight}
        self._log.compare("final", self._final_kernels, call, theirs)
        return theirs, streams

    def _run_layer(
        self,
        index: int,
        stream: StreamState,
        positions: torch.Tensor,
        forward_batch: Any,
        step_state: dict[str, Any],
    ) -> StreamState:
        kind, backbone = self._kinds[index], self._backbone
        layer, captured = backbone.layers[index], step_state["captured"]

        def sglang_layer() -> StreamState:
            held = _to_sglang_state(stream)
            if len(captured):  # sglang reads them between the layers
                held = HcState(held.materialized(layer.hc_cfg).residual, held.pre)
                mhc_stream_mean(held.residual, out=captured)
            left = forward_layer_fused_boundary(
                backbone,
                index,
                held,
                positions=positions,
                input_ids=forward_batch.input_ids,
                forward_batch=forward_batch,
                input_ids_global=forward_batch.input_ids,
                capture_dspark=backbone.dspark_layers_to_capture is not None,
            )
            return _from_sglang_state(left, self._state_maker)

        if self._log.lines is None:
            return sglang_layer()
        if "candidate_blocks" not in step_state:  # no kernel ran for the candidate source
            rows = stream.pre.shape[0]
            step_state["candidate_blocks"] = torch.zeros(
                rows, CANDIDATE_BLOCKS, dtype=torch.int32, device=stream.pre.device
            )
        call = self._layer_call(index, stream, positions, forward_batch, step_state)
        theirs, rest, cells = _compare_layer(self._kernels[kind](**call), call, layer, sglang_layer)
        if rest:
            (step_state["candidate_blocks"],) = rest
        self._log.lines.append(_format_line(index, kind, cells))
        return theirs


class CheckedDraftMonoRunner(DraftMonoRunner):
    """DraftMonoRunner, but its parts are sglang's own, compared as CheckedMonoRunner's."""

    def __init__(self, model: Any, hf_config: Any, widths: tuple[int, ...]) -> None:
        super().__init__(model, hf_config, widths)
        self._log = _StepLog("the draft model")

    def forward(self, plan: Any, input_ids: torch.Tensor, *rest: Any, **named: Any) -> Any:
        return self._log.run(
            input_ids.shape[0],
            lambda: super(CheckedDraftMonoRunner, self).forward(plan, input_ids, *rest, **named),
        )

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        theirs = self._model.forward_embed(input_ids)
        self._log.compare("embed", self._embed_kernels, self._embed_call(input_ids), theirs)
        return theirs

    def _final(self, stream: StreamState) -> torch.Tensor:
        theirs, _ = _combined(stream, self._layers[-1])
        self._log.compare("final", self._final_kernels, stream._asdict() | {"norm_weight": None}, theirs)
        return theirs

    def _run_layer(
        self, index: int, stream: StreamState, positions: torch.Tensor, forward_batch: Any
    ) -> StreamState:
        layer = self._layers[index]

        def sglang_layer() -> StreamState:
            # the first layer is given no pre: it takes stream 0, as this one's weights do
            residual, pre = layer(positions, _add_mlp_out_copy(stream, layer), forward_batch, stream.pre)
            return self._state_maker.from_residual(residual, pre)

        if self._log.lines is None:
            return sglang_layer()
        call = self._layer_call(index, stream, positions, forward_batch)
        theirs, _, cells = _compare_layer(self._kernels(**call), call, layer, sglang_layer)
        self._log.lines.append(_format_line(index, LAYER_KIND, cells))
        return theirs
