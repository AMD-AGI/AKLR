# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The check switch (AKLR_PLUGIN_SGLANG_MONO_CHECK=1) for Kimi-K3: a step sglang hands over is computed by
sglang's own layers, whose results are the step's, and each block AKLR has a kernel for is computed by the
kernel too, on the inputs sglang's part was given, and the log tells how the two compare. What a kernel
writes of sglang's state is put back as sglang's own code left it. A block without a kernel is left out:
its line tells that.

It judges nothing: whether a kernel is right is told by its evaluation against the Reference.

A step captured into a CUDA graph is run by Python once, so nothing of it can be compared: start the server
with --disable-decode-cuda-graph.
"""

import traceback
from collections.abc import Callable, Sequence
from typing import Any

import torch
from sglang.kernels.plugin_kernels.amd.spec import Plan
from sglang.srt.layers.layer_boundary import AttentionInputs, get_attn_tp_context
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import get_exec

from aklr.core.logger import logger
from aklr.core.operator import DistOperator, Operator
from aklr.plugins.sglang.monokernels.choose import CHECK_ENV
from aklr.plugins.sglang.monokernels.kimi_k3.kda.operator import KimiK3Kda
from aklr.plugins.sglang.monokernels.kimi_k3.mla.operator import KimiK3Mla
from aklr.plugins.sglang.monokernels.kimi_k3.mla.reference import FP8, PADDING_ENTRY
from aklr.plugins.sglang.monokernels.kimi_k3.moe.operator import KimiK3Moe
from aklr.plugins.sglang.monokernels.kimi_k3.spec import (
    ATTENTION_OPERATORS,
    VERIFY_TOKENS,
    MonoRunner,
    attention_kind,
    attention_kind_name,
    moe_kind_name,
)

COMPARED_STEPS = 10  # the steps compared of each number of rows: a step logs a line a block of a layer
# what a block's line tells, after the layer's number and the block
COLUMNS = {
    "kda": ("core dB (worst)", "written dB (least)"),
    "mla": ("core dB (worst)", "written dB"),
    "moe": ("out dB (worst)", "added dB (worst)"),
}
# the inputs a call of kda may write, and the input that picks the entries it writes of each: the requests'
# lines of the windows, their slots of the rings
KDA_WRITTEN = {
    "conv_window": "window_indices",
    "ring_k": "cache_indices",
    "ring_v": "cache_indices",
    "ring_g": "cache_indices",
    "ring_beta": "cache_indices",
}
LEGEND = (
    "A step's lines tell how AKLR's kernel of a block of a layer compares with sglang's own code on the same"
    " inputs, by the SNR in dB; (worst) is the worst row's. kda and mla, the layer's attention up to the"
    " input of o_proj: core is that input; written, what the kernel wrote of sglang's state, which is then"
    " put back: kda's the least, with the input's name, of the request's line of the windows and its slot's"
    " rings, mla's the step's tokens' KV entries. moe, the layer from the input of o_proj on, named with the"
    " layer's attention: out is the stream the layer leaves, added what the layer added to the stream it"
    " was given (a block's first layer was given none). no kernel: the kind of layer has none. unlike the"
    " stand-in call: the inputs by which the call is unlike the one a kernel was picked for; no kernel is"
    " run for it. failed: the kernel's error; the step goes on, as it is sglang's."
)


# ---- Comparing a kernel's result with sglang's own ----


def format_line(index: Any, part: str, cells: Sequence[str]) -> str:
    return (f"{index:>4} {part:<19}" + "  ".join(f"{cell:<18}" for cell in cells)).rstrip()


def snr(ours: torch.Tensor, theirs: torch.Tensor) -> torch.Tensor:
    """The SNR in dB of ours against theirs, of each row."""
    ours, theirs = ours.float().flatten(1), theirs.float().flatten(1)
    return 10 * torch.log10(theirs.square().sum(-1) / (ours - theirs).square().sum(-1))


def format_snr(ours: torch.Tensor, theirs: torch.Tensor) -> str:
    """The SNR in dB of ours against theirs, and of the worst row of it."""
    if torch.equal(ours, theirs):
        return "same"
    return f"{snr(ours.flatten()[None], theirs.flatten()[None]).item():.1f} ({snr(ours, theirs).min():.1f})"


def call_key(operator: type[Operator], call: dict[str, Any]) -> tuple[Any, ...]:
    """What a call of the operator is told from another by, as choose_kernels tells a step's call from the
    calls it picked kernels for.
    """
    return operator.fingerprint(operator.definition.bind((), call))


def stand_in_keys(
    operator: type[Operator], kernel_of: Callable[..., Any], calls: dict[str, dict[str, Any]]
) -> dict[str, tuple[Any, ...] | None]:
    """What each stand-in call of a block is told by (call_key), under the name of its kind: None for a
    kind no kernel was picked for (kernel_of is what choose_kernels gave for calls).
    """
    return {
        name: call_key(operator, call) if kernel_of(**call) is not None else None
        for name, call in calls.items()
    }


def unlike_stand_in(operator: type[Operator], call: dict[str, Any], stand_in: tuple[Any, ...] | None) -> str:
    """What the line of a call without a kernel tells: that its kind has none (stand_in is None), or the
    inputs by which the call is unlike its kind's stand-in call, told by stand_in.
    """
    if stand_in is None:
        return "no kernel"
    # as the fingerprint has them: a DistOperator's tells the ranks first
    names = (*(("ranks",) if issubclass(operator, DistOperator) else ()), *operator.definition.inputs)
    unlike = [
        f"{name} is {now}, was {then}"
        for name, now, then in zip(names, call_key(operator, call), stand_in, strict=True)
        if now != then
    ]
    return "unlike the stand-in call: " + "; ".join(unlike)


def compare_moe(ours: torch.Tensor, prefix: torch.Tensor | None, theirs: torch.Tensor) -> list[str]:
    """What moe's kernel gave against the stream sglang's layer left, as the line's cells: of the stream,
    and of what the layer added to prefix, the stream both were given; none in a block's first layer.
    """
    if prefix is None:
        return [format_snr(ours, theirs), "-"]
    added = format_snr(ours.float() - prefix.float(), theirs.float() - prefix.float())
    return [format_snr(ours, theirs), added]


def kv_written(call: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """(the entries of a layer's KV cache a call of mla may write: the step's tokens', and sglang's
    padding entry; a copy of them as they are).
    """
    padding = call["out_cache_loc"].new_full((1,), PADDING_ENTRY)
    entries = torch.cat([call["out_cache_loc"], padding]).long()
    return entries, call["kv_cache"].index_select(0, entries)


def format_kv(ours: torch.Tensor, theirs: torch.Tensor) -> str:
    """The SNR in dB of the step's tokens' KV entries mla's kernel wrote against those sglang's attention
    left, as the fp8 values their bytes are; the padding entry, the last of each, is left out.
    """
    mine, its = (entries[:-1].contiguous().view(FP8).float() for entries in (ours, theirs))
    return (
        "same" if torch.equal(mine, its) else f"{snr(mine.flatten()[None], its.flatten()[None]).item():.1f}"
    )


def kda_written(call: dict[str, Any]) -> dict[str, torch.Tensor]:
    """A copy of what a call of kda may write of sglang's state, by the input's name (KDA_WRITTEN)."""
    return {name: call[name].index_select(0, call[by].long()) for name, by in KDA_WRITTEN.items()}


def put_back(call: dict[str, Any], kept: dict[str, torch.Tensor]) -> None:
    """What a call of kda may write of sglang's state, set to the copies kept of it (kda_written)."""
    for name, by in KDA_WRITTEN.items():
        call[name].index_copy_(0, call[by].long(), kept[name])


def format_written(ours: dict[str, torch.Tensor], theirs: dict[str, torch.Tensor]) -> str:
    """The least SNR in dB of what kda's kernel wrote of sglang's state against what sglang's attention
    left there, with the name of the input it is of: of a ring, the rows of the step's tokens.
    """
    least: tuple[float, str] | None = None
    for name in KDA_WRITTEN:
        # a ring's rows are [slot, head, row, ...]: the step writes the first VERIFY_TOKENS
        mine, its = (
            of[name][:, :, :VERIFY_TOKENS] if name.startswith("ring_") else of[name] for of in (ours, theirs)
        )
        if not torch.equal(mine, its):
            value = snr(mine.flatten()[None], its.flatten()[None]).item()
            if least is None or not value >= least[0]:  # a nan is told
                least = (value, name)
    return "same" if least is None else f"{least[0]:.1f} {least[1]}"


# ---- The model's steps ----


class CheckedMonoRunner(MonoRunner):
    """MonoRunner, but a step's layers are sglang's own, and each block of a MoE layer is computed by AKLR's
    kernel too on the same inputs where there is one, for the first COMPARED_STEPS steps of each number of
    rows; rank 0 logs a step's comparisons. A kernel's result is compared and dropped, and what it wrote of
    sglang's state (kda the KDA state of the step, mla the step's tokens' KV entries) is put back as
    sglang's attention left it.
    """

    def __init__(self, model: Any, widths: tuple[int, ...]) -> None:
        super().__init__(model, widths)
        inputs = KimiK3Kda.definition.inputs
        assert set(KDA_WRITTEN) == {name for name in inputs if getattr(inputs[name], "mutable", False)}
        self._moe_keys = stand_in_keys(KimiK3Moe, self._moe_kernels, self._moe_stand_ins(widths))
        self._attention_keys = {
            attention: stand_in_keys(
                operator, self._attention_kernels[attention], self._attention_stand_ins(attention, widths)
            )
            for attention, operator in ATTENTION_OPERATORS.items()
        }
        self._step_counts: dict[int, int] = {}  # the steps so far, by their rows
        self._failed: set[str] = set()  # the blocks with a kernel that failed: the first time is logged whole
        self._lines: list[str] | None = None  # of the step being run, if it is compared
        graphs = get_exec().graph.cuda_graph_config
        self._eager = graphs is None or graphs.decode.backend == Backend.DISABLED
        kinds = [attention_kind(self._backbone.layers[index]) for index in self._moe_weights]
        first = [index for index in self._moe_weights if self._backbone.layers[index].is_block_write_layer]
        told = (
            f"compares the first {COMPARED_STEPS} steps of each number of rows. The model's layers with a"
            f" MoE: {kinds.count('kda')} of KDA, {kinds.count('mla')} of MLA; a block of the bank's starts"
            f" at layers {first}. {LEGEND}"
        )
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
        compared = self._eager and step <= COMPARED_STEPS and not torch.cuda.is_current_stream_capturing()
        heads = [format_line("", block, columns) for block, columns in COLUMNS.items()]
        self._lines = heads if compared else None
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
        self,
        index: int,
        positions: torch.Tensor,
        hidden_states: Any,
        forward_batch: Any,
        zero_allocator: Any,
    ) -> Any:
        """sglang's own layer, as KimiK3DecoderLayer.forward runs it, but its attention in two calls: up to
        the input of o_proj (core), then o_proj. In a compared step the attention's kernel is run once
        sglang's attention has given core, and moe's on core and on sglang's stream and bank as they are
        there, before sglang's own MoE, which may write the bank's next row.
        """
        layer, lines = self._backbone.layers[index], self._lines
        if index not in self._moe_weights:
            return layer(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                capture_gathered=None,
            )
        hidden_states = layer.attn_boundary.prepare(hidden_states, forward_batch, capture_gathered=None)
        core = self._run_self_attn(layer, hidden_states, positions, forward_batch, zero_allocator)
        if lines is not None:
            block, compare = ("mla", self._compare_mla)
            if attention_kind(layer) == "kda":
                block, compare = ("kda", self._compare_kda)
            lines.append(format_line(index, block, compare(index, core, forward_batch)))
            seen = self._run_moe(index, core, forward_batch)
        hidden_states = layer.self_attn.o_proj(core)[0]
        hidden_states = layer.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = layer.ffn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = layer.mlp(hidden_states, prefix_sum=residual_batch.written_residual(forward_batch))
        hidden_states = layer.ffn_boundary.finish(hidden_states, forward_batch)
        if lines is not None:
            theirs = residual_batch.snapshot(hidden_states, forward_batch)
            cells = [seen] if isinstance(seen, str) else compare_moe(*seen, theirs)
            lines.append(format_line(index, f"{block}, moe", cells))
        return hidden_states

    def _run_self_attn(
        self,
        layer: Any,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        zero_allocator: Any,
    ) -> Any:
        """As KimiK3DecoderLayer._run_self_attn, but the attention stops at the input of its o_proj
        (forward_pre_o_proj), which is core: sglang's own attention of a layer.
        """
        attn = layer.self_attn
        qkv_latent_func = getattr(attn, "prepare_qkv_latent", None)
        if qkv_latent_func is not None:
            attn_inputs = AttentionInputs(hidden_states, forward_batch, qkv_latent_func)
            get_attn_tp_context().set_attn_inputs(attn_inputs)
        core = attn.forward_pre_o_proj(
            hidden_states=hidden_states,
            positions=positions,
            forward_batch=forward_batch,
            zero_allocator=zero_allocator,
        )
        if qkv_latent_func is not None:
            get_attn_tp_context().clear_attn_inputs()
        return core

    def _tell_failure(self, block: str, index: int, error: Exception) -> str:
        """What the line of a block tells whose call could not be made (an assert of the runner's) or
        whose kernel failed; a block's first failure is logged whole, on the rank it is on.
        """
        if block not in self._failed:
            self._failed.add(block)
            logger.warning("%s: layer %s, %s failed\n%s", CHECK_ENV, index, block, traceback.format_exc())
        return f"failed: {type(error).__name__}: {error}".split("\n")[0][:300]

    def _compare_kda(self, index: int, theirs: torch.Tensor, forward_batch: Any) -> list[str]:
        """The cells of a KDA layer's line of the step: kda's kernel against sglang's attention, which gave
        theirs and has written the KDA state of the step. The kernel is given what sglang's attention side
        was: the stream that entered the layer, which sglang's read left written or, in a block's first
        layer, banked as the bank's last row; the bank's rows set before the layer; and the KDA state, of
        which what a call may write is kept, compared with what the kernel leaves there, and put back.
        """
        layer = self._backbone.layers[index]
        try:
            if layer.is_block_write_layer:
                bank = self._backbone.attn_bank.require()
                prefix = bank.block_residual[:, layer.prev_valid_blocks].contiguous()
            else:
                prefix = residual_batch.written_residual(forward_batch)
            call = self._attention_call(index, prefix, forward_batch)
            kernel = self._attention_kernels["kda"](**call)
            if kernel is None:
                kind = attention_kind_name(prefix.shape[0], layer.prev_valid_blocks)
                return [unlike_stand_in(KimiK3Kda, call, self._attention_keys["kda"][kind])]
            kept = kda_written(call)
            try:
                return [format_snr(kernel(**call), theirs), format_written(kda_written(call), kept)]
            finally:
                put_back(call, kept)
        except Exception as error:  # noqa: BLE001 - the step is sglang's own, and goes on
            return [self._tell_failure("kda", index, error)]

    def _compare_mla(self, index: int, theirs: torch.Tensor, forward_batch: Any) -> list[str]:
        """The cells of an MLA layer's line of the step, as _compare_kda's: mla's kernel against sglang's
        attention, which gave theirs and has written the step's tokens' entries of the layer's KV cache.
        The kernel is given the stream sglang's read left written, the bank's rows set before the layer,
        and the KV state, of which the entries it may write are kept, compared and put back.
        """
        layer = self._backbone.layers[index]
        try:
            prefix = residual_batch.written_residual(forward_batch)
            call = self._attention_call(index, prefix, forward_batch)
            kernel = self._attention_kernels["mla"](**call)
            if kernel is None:
                kind = attention_kind_name(prefix.shape[0], layer.prev_valid_blocks)
                return [unlike_stand_in(KimiK3Mla, call, self._attention_keys["mla"][kind])]
            entries, kept = kv_written(call)
            try:
                return [format_snr(kernel(**call), theirs), format_kv(kv_written(call)[1], kept)]
            finally:
                call["kv_cache"].index_copy_(0, entries, kept)
        except Exception as error:  # noqa: BLE001 - the step is sglang's own, and goes on
            return [self._tell_failure("mla", index, error)]

    def _run_moe(self, index: int, core: Any, forward_batch: Any) -> tuple[Any, torch.Tensor | None] | str:
        """(what moe's kernel gives for a layer's call in the step; the stream the call was given, a copy
        of it: sglang's own part may go on writing the tensor). Without a kernel for the call, or with one
        that fails, what its line tells instead (unlike_stand_in, _tell_failure).
        """
        try:
            call = self._moe_call(index, core, forward_batch)
            kernel, prefix = self._moe_kernels(**call), call["prefix"]
            if kernel is not None:
                return kernel(**call), None if prefix is None else prefix.clone()
        except Exception as error:  # noqa: BLE001 - the step is sglang's own, and goes on
            return self._tell_failure("moe", index, error)
        stand_in = self._moe_keys[moe_kind_name(core.shape[0], *self._moe_kinds[index])]
        return unlike_stand_in(KimiK3Moe, call, stand_in)
