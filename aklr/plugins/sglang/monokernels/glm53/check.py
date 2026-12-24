# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The check switch (AKLR_PLUGIN_SGLANG_MONO_CHECK=1) for GLM-5.3: a step sglang hands over is computed by
sglang's own embedding, layers and output layer, whose results are the step's, and each part AKLR has a
kernel for is computed by the kernel too, on the inputs sglang's part was given, and the log tells how the
two compare. A part without a kernel is left out, so one kind of layer can be checked in a server before
the others have kernels. The draft model's steps alike (CheckedDraftMonoRunner).

It judges nothing: sglang's own MoE layers do not give a step the same twice, and whether a kernel is right
is told by its evaluation against the Reference.

A step captured into a CUDA graph is run by Python once, so nothing of it can be compared: start the server
with --disable-decode-cuda-graph.
"""

from collections.abc import Sequence
from typing import Any

import torch
from sglang.kernels.plugin_kernels.amd.spec import Plan
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import BumpAllocator

from aklr.core.logger import logger
from aklr.plugins.sglang.monokernels.glm53.choose import CHECK_ENV
from aklr.plugins.sglang.monokernels.glm53.draft import DraftMonoRunner
from aklr.plugins.sglang.monokernels.glm53.layers.reference import INDEX_PAGE, cached_keys
from aklr.plugins.sglang.monokernels.glm53.spec import MonoRunner

COMPARED_STEPS = 10  # the steps compared of each number of rows: a step logs a line a layer
COLUMNS = ("out dB (worst)", "KV dB (worst)", "index dB (worst)", "top-k same")
LEGEND = (
    "A step's lines tell how AKLR's kernel of the embedding, of each layer and of the output layer (head)"
    " compares with sglang's own on the same inputs: the SNR in dB, of all rows and of the worst one, of"
    " the layer's output, of the KV cache rows it wrote and of the index keys it wrote, and the share of"
    " the top-k slots sglang picked that the kernel picked too; of the head's logits, the SNR."
)


# ---- Comparing a kernel's result with sglang's own ----


def format_line(index: Any, part: str, cells: Sequence[str]) -> str:
    return (f"{index:>4} {part:<19}" + "".join(f"{cell:<18}" for cell in cells)).rstrip()


def format_snr(ours: torch.Tensor, theirs: torch.Tensor) -> str:
    """The SNR in dB of ours against theirs, and of the worst row of it."""
    ours, theirs = ours.float().flatten(1), theirs.float().flatten(1)
    if torch.equal(ours, theirs):
        return "same"
    noise, signal = (ours - theirs).square().sum(-1), theirs.square().sum(-1)
    of_rows = 10 * torch.log10(signal / noise)
    return f"{10 * torch.log10(signal.sum() / noise.sum()):.1f} ({of_rows.min():.1f})"


def read_index_keys(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """The index keys the cache holds at the KV slots, in fp32."""
    values, scales = cached_keys(cache, slots)
    return values * scales[:, None]


def compare_layer(
    kernel: Any, call: dict[str, Any], theirs: torch.Tensor, topk: torch.Tensor | None
) -> list[str]:
    """A layer's kernel on the call, against the stream sglang's layer left, the top-k it handed on (None
    where it selected none of its own) and what it wrote into its caches at the step's slots. What the
    kernel wrote into the caches is put back as sglang's layer left it.
    """
    if kernel is None:
        return ["no kernel"]
    slots, kv, index_cache = call["out_cache_loc"], call["kv_cache"], call.get("index_k_cache")
    kv_rows = kv[slots].clone()
    if index_cache is not None:
        pages, index_keys = index_cache[slots // INDEX_PAGE].clone(), read_index_keys(index_cache, slots)
    out = kernel(**call)
    ours, our_topk = out if isinstance(out, tuple) else (out, None)
    told = [format_snr(ours, theirs), format_snr(kv[slots], kv_rows), "-", "-"]
    kv[slots] = kv_rows
    if index_cache is not None:
        told[2] = format_snr(read_index_keys(index_cache, slots), index_keys)
        index_cache[slots // INDEX_PAGE] = pages
    if topk is not None and our_topk is not None:
        picked = topk >= 0
        both = (topk[:, :, None] == our_topk[:, None, :]).any(-1) & picked
        told[3] = f"{both.sum() / picked.sum():.1%}"
    return told


# ---- The target model's steps ----


class CheckedMonoRunner(MonoRunner):
    """MonoRunner, but a step's embedding and layers are sglang's own, each followed by AKLR's kernel of it on
    the same inputs where there is one, for the first COMPARED_STEPS steps of each number of rows; rank 0 logs
    a
    step's comparisons. What a kernel wrote into sglang's caches is put back as sglang's layer left it.
    """

    def __init__(self, model: Any, widths: tuple[int, ...]) -> None:
        super().__init__(model, widths)
        self._step_counts: dict[int, int] = {}  # the steps so far, by their rows
        self._lines: list[str] | None = None  # of the step being run, if it is compared
        self._normed: Any = None  # the final norm's rows of the step being run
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

    def _embed(self, input_ids: torch.Tensor) -> Any:
        theirs = self._model.model.embed_tokens(input_ids)
        if self._lines is not None:
            call = self._embed_call(input_ids)
            kernel, told = self._embed_kernel(**call), "no kernel"
            if kernel is not None:
                apart = (kernel(**call).float() - theirs.float()).abs().max()
                told = "same" if apart == 0 else f"{apart:.3g} apart at the most"
            self._lines.append(format_line("", "embed", [told]))
        return theirs

    def _processor_output(self, input_ids: torch.Tensor, hidden_states: Any, forward_batch: Any) -> Any:
        """The logits processor's output, its logits sglang's own (_get_logits)."""
        self._normed = hidden_states
        try:
            return self._model.logits_processor(
                input_ids, hidden_states, self._model.lm_head, forward_batch, None
            )
        finally:
            self._normed = None

    def _get_logits(
        self, hidden_states: Any, lm_head: Any, logits_metadata: Any, *rest: Any, **named: Any
    ) -> Any:
        """In place of the logits processor's _get_logits: sglang's own logits, and of a step compared,
        how the kernel's logits of the final norm's rows compare with them.
        """
        theirs = self._sglang_get_logits(hidden_states, lm_head, logits_metadata, *rest, **named)
        if self._lines is not None and hidden_states is self._normed:
            call = self._head_call(hidden_states)
            kernel = self._head_kernel(**call)
            self._lines.append(
                format_line(
                    "", "head", ["no kernel" if kernel is None else format_snr(kernel(**call), theirs)]
                )
            )
        return theirs

    def _run_layers(self, positions: torch.Tensor, hidden_states: Any, forward_batch: Any) -> Any:
        """sglang's own layers in turn, as DeepseekV2Model.forward runs them. A layer is given the two
        things the layer before gave: its output, a tensor or sglang's handle of one whose sum over the
        ranks is still owed (the residual it is to be added to is in forward_batch.residual_stream), and
        the top-k it attended if this layer shares it, else None.
        """
        backbone, lines = self._model.model, self._lines
        calls = self._layer_calls(positions, forward_batch) if lines is not None else []
        residual_batch.start(forward_batch)
        zero_allocator = BumpAllocator(
            buffer_size=2 * len(self._layer_kinds), dtype=torch.float32, device=positions.device
        )
        topk_indices = None
        for index, layer in enumerate(backbone.layers):
            if lines is not None:  # the whole stream the layer is given, as a kernel takes it
                call = calls[index] | {"hidden_states": residual_batch.snapshot(hidden_states, forward_batch)}
                if self._layer_kinds[index] == "moe_layer":
                    call["topk_indices"] = topk_indices
            hidden_states, topk_indices = layer(
                positions,
                hidden_states,
                forward_batch,
                zero_allocator,
                None,  # gemm_output_zero_allocator
                None,  # llama_4_scaling
                prev_topk_indices=topk_indices,
                captured_last_layer_outputs=None,
                next_full_attention_layer_id=backbone.next_full_attention_layer_id.get(index),
            )
            if lines is not None:
                out = residual_batch.snapshot(hidden_states, forward_batch)
                lines.append(
                    format_line(
                        index, self._layer_kinds[index], self._compare_layer(index, call, out, topk_indices)
                    )
                )
        return residual_batch.complete_output(hidden_states, forward_batch)

    def _compare_layer(
        self, index: int, call: dict[str, Any], theirs: torch.Tensor, topk: torch.Tensor | None
    ) -> list[str]:
        return compare_layer(self._layer_kernels[self._layer_kinds[index]](**call), call, theirs, topk)


# ---- The draft model's steps ----


class CheckedDraftMonoRunner(DraftMonoRunner):
    """DraftMonoRunner, but the input of a step's layer, the layer and the logits are sglang's own, each
    followed by AKLR's kernel of it on the same inputs where there is one, for the first COMPARED_STEPS steps
    of each mode and number of rows; rank 0 logs a step's comparisons. The layer's line is named by the kind
    of layer it is in the step. What a kernel wrote into sglang's caches is put back as sglang's layer left
    it.
    """

    def __init__(self, model: Any, rows: tuple[int, ...]) -> None:
        super().__init__(model, rows)
        self._step_counts: dict[tuple[str, int], int] = {}  # the steps so far, by their mode and rows
        self._lines: list[str] | None = None  # of the step being run, if it is compared
        logger.warning(
            "%s=1: the draft model's steps are computed by sglang's own code, and AKLR compares the first %d"
            " steps of each mode and number of rows that are not captured into a CUDA graph: the input of its"
            " layer (nextn_entry), its layer and its logits (head), as the target's are",
            CHECK_ENV,
            COMPARED_STEPS,
            rank=0,
        )

    def _run_step(self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch: Any) -> Any:
        of = (forward_batch.forward_mode.name, input_ids.shape[0])
        step = self._step_counts[of] = self._step_counts.get(of, 0) + 1
        logged = step <= COMPARED_STEPS and not torch.cuda.is_current_stream_capturing()
        self._lines = [format_line("", "", COLUMNS)] if logged else None
        out = super()._run_step(input_ids, positions, forward_batch)
        if self._lines is not None:
            head = (
                f"{CHECK_ENV}: draft model, {of[0]} step {step} of {of[1]} rows, AKLR's kernels against"
                " sglang's"
                " own on the same inputs"
            )
            logger.warning("%s", "\n".join([head, *self._lines]), rank=0)
        self._lines = None
        return out

    def _layer_input(self, input_ids: torch.Tensor, previous: torch.Tensor) -> Any:
        """As DeepseekModelNextN.forward computes it where no fused kernel of sglang's does."""
        nextn = self._model.model
        normed = (nextn.enorm(nextn.embed_tokens(input_ids)), nextn.hnorm(previous))
        theirs = nextn.eh_proj(torch.cat(normed, dim=-1))
        if self._lines is not None:
            call = self._entry_call(input_ids, previous)
            kernel = self._entry_kernel(**call)
            self._lines.append(
                format_line(
                    "", "nextn_entry", ["no kernel" if kernel is None else format_snr(kernel(**call), theirs)]
                )
            )
        return theirs

    def _run_layer(
        self, positions: torch.Tensor, hidden_states: Any, forward_batch: Any, topk_indices: Any
    ) -> tuple[Any, Any]:
        """sglang's own layer, as DeepseekModelNextN.forward runs it."""
        of = "moe_index_layer" if topk_indices is None else "moe_layer"
        residual_batch.start(forward_batch)
        zero_allocator = BumpAllocator(buffer_size=2, dtype=torch.float32, device=positions.device)
        if self._lines is not None:  # the whole stream the layer is given, as a kernel takes it
            given = residual_batch.snapshot(hidden_states, forward_batch)
            call = self._layer_call(of, positions, given, forward_batch)
            if of == "moe_layer":
                call["topk_indices"] = topk_indices
        with get_global_expert_distribution_recorder().disable_this_region():
            hidden_states, selected = self._model.model.decoder(
                positions, hidden_states, forward_batch, zero_allocator, prev_topk_indices=topk_indices
            )
        if self._lines is not None:
            out = residual_batch.snapshot(hidden_states, forward_batch)
            own = selected if of == "moe_index_layer" else None
            self._lines.append(
                format_line("", of, compare_layer(self._layer_kernels[of](**call), call, out, own))
            )
        return residual_batch.complete_output(hidden_states, forward_batch), selected

    def _get_logits(
        self, hidden_states: Any, lm_head: Any, logits_metadata: Any, *rest: Any, **named: Any
    ) -> Any:
        """In place of the logits processor's _get_logits: sglang's own logits, and of a step compared,
        how the kernel's logits of the same rows compare with them.
        """
        theirs = self._sglang_get_logits(hidden_states, lm_head, logits_metadata, *rest, **named)
        if self._in_step and self._lines is not None and not (rest or named):
            call = self._head_call(hidden_states)
            kernel = self._head_kernel(**call)
            self._lines.append(
                format_line(
                    "", "head", ["no kernel" if kernel is None else format_snr(kernel(**call), theirs)]
                )
            )
        return theirs
