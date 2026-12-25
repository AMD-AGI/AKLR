# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The check switch (AKLR_PLUGIN_SGLANG_MONO_CHECK=1) for Qwen3.8-Flash-Next: a step sglang hands over is
computed by sglang's own layers, whose results are the step's, and each layer AKLR has a kernel for is
computed by the kernel too, on the inputs sglang's layer is given, and the log tells how the two compare. The
draft model's steps alike (CheckedDraftMonoRunner).

It judges nothing: whether a kernel is right is told by its evaluation against the Reference.

A step captured into a CUDA graph is run by Python once, so nothing of it can be compared: start the server
with --disable-decode-cuda-graph.
"""

from collections.abc import Callable, Sequence
from typing import Any

import torch
from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
from sglang.kernels.plugin_kernels.amd.spec import Plan
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import get_exec

from aklr.core.logger import logger
from aklr.plugins.sglang.monokernels.choose import CHECK_ENV
from aklr.plugins.sglang.monokernels.qwen38_flash_next.draft import DraftMonoRunner
from aklr.plugins.sglang.monokernels.qwen38_flash_next.spec import MonoRunner

COMPARED_STEPS = 10  # the steps compared of each number of rows: a step logs a line a layer
# the inputs a layer's call writes, and the input that picks the entries it writes of each
WRITTEN = {
    "conv_state": "cache_indices",
    "conv_window": "window_indices",
    "ssm_window": "window_indices",
    "key_cache": "out_cache_loc",
    "value_cache": "out_cache_loc",
    "index_ring": "index_ring_slots",
    "index_ring_positions": "index_ring_slots",
    "index_keys": "index_write_slots",
}
COLUMNS = ("out dB (worst)", "added dB (worst)", "written dB (least)")
LEGEND = (
    "A step's lines tell how AKLR's kernel of a layer compares with sglang's own layer on the same inputs, by"
    " the SNR in dB, of all rows and of the worst one: out is the streams the layer leaves, added what it"
    " added to the streams it was given; written, the least of what it wrote of sglang's caches, with the"
    " input's name. no kernel: none was picked for a call like it when the server started."
)


# ---- Comparing a kernel's result with sglang's own ----


def format_line(index: Any, part: str, cells: Sequence[str]) -> str:
    return (f"{index:>4} {part:<17}" + "".join(f"{cell:<20}" for cell in cells)).rstrip()


def snr(ours: torch.Tensor, theirs: torch.Tensor) -> torch.Tensor:
    """The SNR in dB of ours against theirs, of each row."""
    ours, theirs = ours.float().flatten(1), theirs.float().flatten(1)
    return 10 * torch.log10(theirs.square().sum(-1) / (ours - theirs).square().sum(-1))


def format_snr(ours: torch.Tensor, theirs: torch.Tensor) -> str:
    """The SNR in dB of ours against theirs, and of the worst row of it."""
    if torch.equal(ours, theirs):
        return "same"
    return f"{snr(ours.flatten()[None], theirs.flatten()[None]).item():.1f} ({snr(ours, theirs).min():.1f})"


def entries(call: dict[str, Any], name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(an input a call writes, an entry a row; the entries it writes of it)."""
    held = call[name]
    # the index is held by pages, and its entries told by their number in all of them
    return held.flatten(0, 1) if name == "index_keys" else held, call[WRITTEN[name]].long()


def written(call: dict[str, Any]) -> dict[str, torch.Tensor]:
    """A copy of what a call may write of sglang's caches, by the input's name."""
    copies = {}
    for name in WRITTEN.keys() & call.keys():
        held, at = entries(call, name)
        copies[name] = held.index_select(0, at)
    return copies


def put_back(call: dict[str, Any], kept: dict[str, torch.Tensor]) -> None:
    for name, copy in kept.items():
        held, at = entries(call, name)
        held.index_copy_(0, at, copy)


def format_written(call: dict[str, Any], ours: dict[str, Any], theirs: dict[str, Any]) -> str:
    """The least SNR in dB of what a kernel wrote of sglang's caches against what sglang's layer did, with
    the input's name.
    """
    least: tuple[float, str] | None = None
    for name in sorted(ours):
        if name == "conv_state":  # sglang's layer leaves there what its commit writes anew, a kernel need not
            continue
        mine, its = ours[name], theirs[name]
        if name == "index_keys":
            # block 0 is nobody's: what a row that completes none writes there is not read
            whole = call["index_write_slots"] != 0
            mine, its = mine[whole], its[whole]
        if not torch.equal(mine, its):
            value = snr(mine.flatten()[None], its.flatten()[None]).item()
            if least is None or not value >= least[0]:  # a nan is told
                least = (value, name)
    return "same" if least is None else f"{least[0]:.1f} {least[1]}"


def compare_layer(
    kernel: Callable[..., Any] | None, call: dict[str, Any], sglang_layer: Callable[[], torch.Tensor]
) -> tuple[torch.Tensor, list[str]]:
    """(the streams sglang's own layer leaves, the cells of the layer's line). The kernel is run first, on
    the caches as the layer finds them, and what it wrote is put back before sglang's layer runs.
    """
    if kernel is None:
        return sglang_layer(), ["no kernel"]
    kept = written(call)
    try:
        out = kernel(**call)
        ours = written(call)
    finally:
        put_back(call, kept)
    theirs = sglang_layer()
    mine, given = out[0] if isinstance(out, tuple) else out, call["hidden_states"].float()
    added = format_snr(mine.float() - given, theirs.float() - given)
    return theirs, [format_snr(mine, theirs), added, format_written(call, ours, written(call))]


def run_sglang_layer(
    layer: Any, streams: torch.Tensor, attend: Callable[[torch.Tensor], Any], forward_batch: Any
) -> torch.Tensor:
    """sglang's own layer on one GPU, as Qwen4ExpLinearDecoderLayer.forward and
    Qwen4ExpAttentionDecoderLayer.forward run it, but for the PLE, which the streams have already; attend is
    its attention.
    """
    mixed, residuals = layer.attn_hyper_connection.mix(streams)
    streams = layer.attn_hyper_connection.combine(attend(mixed), residuals)
    mixed, residuals = layer.mlp_hyper_connection.mix(streams)
    return layer.mlp_hyper_connection.combine(layer.mlp(mixed, forward_batch), residuals)


# ---- The target model's steps ----


class CheckedMonoRunner(MonoRunner):
    """MonoRunner, but a step's layers are sglang's own, each computed by AKLR's kernel too on the same inputs
    where there is one, for the first COMPARED_STEPS steps of each number of rows; rank 0 logs a step's
    comparisons.
    """

    def __init__(self, model: Any, hf_config: Any, widths: tuple[int, ...]) -> None:
        super().__init__(model, hf_config, widths)
        self._step_counts: dict[int, int] = {}  # the steps so far, by their rows
        self._lines: list[str] | None = None  # of the step being run, if it is compared
        graphs = get_exec().graph.cuda_graph_config
        self._eager = graphs is None or graphs.decode.backend == Backend.DISABLED
        told = f"compares the first {COMPARED_STEPS} steps of each number of rows. {LEGEND}"
        if not self._eager:
            told = (
                "compares nothing: the steps are captured into CUDA graphs. Add --disable-decode-cuda-graph"
            )
        logger.warning(
            "%s=1: the steps are computed by sglang's own layers, and AKLR %s", CHECK_ENV, told, rank=0
        )

    def forward(self, plan: Plan, input_ids: torch.Tensor, *rest: Any, **named: Any) -> Any:
        rows = input_ids.shape[0]
        step = self._step_counts[rows] = self._step_counts.get(rows, 0) + 1
        self._lines = [format_line("", "", COLUMNS)] if self._eager and step <= COMPARED_STEPS else None
        out = super().forward(plan, input_ids, *rest, **named)
        if self._lines is not None:
            head = (
                f"{CHECK_ENV}: step {step} of {rows} rows, AKLR's kernels against sglang's own on the same"
                " inputs"
            )
            logger.warning("%s", "\n".join([head, *self._lines]), rank=0)
        self._lines = None
        return out

    def _run_layer(
        self, index: int, positions: torch.Tensor, streams: torch.Tensor, forward_batch: Any, step: Any
    ) -> torch.Tensor:
        layer, kind = self._backbone.layers[index], self._kinds[index]

        def attend(mixed: torch.Tensor) -> Any:
            if kind == "gdn_layer":
                return layer.linear_attn(mixed, forward_batch)
            return layer.self_attention(positions, mixed, forward_batch)

        def sglang_layer() -> torch.Tensor:
            return run_sglang_layer(layer, streams, attend, forward_batch)

        if self._lines is None:
            return sglang_layer()
        call = self._layer_call(index, positions, streams, forward_batch, step)
        streams_out, cells = compare_layer(self._kernels[kind](**call), call, sglang_layer)
        self._lines.append(format_line(index, kind, cells))
        return streams_out


# ---- The draft model's steps ----


class CheckedDraftMonoRunner(DraftMonoRunner):
    """DraftMonoRunner, but the layer is sglang's own, computed by AKLR's kernel too on the same inputs where
    there is one, for the first COMPARED_STEPS steps of each mode and number of rows; rank 0 logs a step's
    comparison. In a draft decode step sglang's attention is given the tokens the kernel is.
    """

    def __init__(self, model: Any, hf_config: Any, widths: tuple[int, ...]) -> None:
        super().__init__(model, hf_config, widths)
        self._step_counts: dict[tuple[str, int], int] = {}  # the steps so far, by their mode and rows
        logger.warning(
            "%s=1: the draft model's steps are computed by sglang's own layer, and AKLR compares the first %d"
            " steps of each mode and number of rows that are not captured into a CUDA graph, as the target's",
            CHECK_ENV,
            COMPARED_STEPS,
            rank=0,
        )

    def _run_layer(self, positions: torch.Tensor, streams: torch.Tensor, forward_batch: Any) -> torch.Tensor:
        layer = self._layer
        kind, call, _ = self._layer_call(positions, streams, forward_batch)

        def attend(mixed: torch.Tensor) -> Any:
            if kind == "qsa_index_layer":
                return layer.self_attention(positions, mixed, forward_batch)
            # self_attention, which looks its tokens up itself, on the call's
            query, key, value, gate = layer._prepare_qkv_gate(positions, mixed, forward_batch)
            attended = layer.attn(query, key, value, forward_batch, topk_indices=call["token_indices"])
            return layer.o_proj(fused_sigmoid_mul(attended, gate, inplace=True))[0]

        def sglang_layer() -> torch.Tensor:
            return run_sglang_layer(layer, streams, attend, forward_batch)

        of = (forward_batch.forward_mode.name, len(streams))
        step = self._step_counts[of] = self._step_counts.get(of, 0) + 1
        if step > COMPARED_STEPS or torch.cuda.is_current_stream_capturing():
            return sglang_layer()
        streams_out, cells = compare_layer(self._kernels[kind](**call), call, sglang_layer)
        head = (
            f"{CHECK_ENV}: draft model, {of[0]} step {step} of {of[1]} rows, AKLR's kernel against sglang's"
            " own layer on the same inputs"
        )
        logger.warning("%s\n%s\n%s", head, format_line("", "", COLUMNS), format_line("", kind, cells), rank=0)
        return streams_out
