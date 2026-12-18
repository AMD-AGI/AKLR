# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The check switch (AKLR_PLUGIN_VLLM_MONO_CHECK=1) for GLM-5.3: vLLM's own code computes each step handed
over, and AKLR's kernels are run on the same inputs and compared with it in the log. What is compared and
how to read the log: README.md.

A layer's kernel writes the layer's caches, as vLLM's own layer does. So the kernels run first and vLLM's
own code last: the caches are left as vLLM writes them.

Start the server with --enforce-eager: a step captured into a CUDA graph is run by Python only once, so
nothing of it can be compared.
"""

from collections.abc import Sequence
from typing import Any

import torch
from vllm.config import CUDAGraphMode
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm

from aklr.core.logger import logger
from aklr.plugins.vllm.models.glm53.mono.choose import CHECK_ENV
from aklr.plugins.vllm.models.glm53.mono.spec import MonoRunner

COMPARED_STEPS = 10  # of each number of rows, the first steps are all compared
COMPARED_EVERY = 100  # then one step in so many, so that longer contexts are met
COMPARED_MOST = 40  # of each number of rows, the most steps compared
WORST_LAYERS = 8  # the layers a step's lines name: those farthest from vLLM's own
LEGEND = (
    "A step's lines tell how AKLR's kernels compare with vLLM's own code on the same inputs. The embedding:"
    " same, or the most two values are apart. A layer: the dB of what vLLM's layer adds to the stream over"
    " how far the kernel's is from it (the higher the nearer; 20 dB is a tenth), then over how far vLLM's"
    " own is from it when computed again. The step: the dB of vLLM's final norm's output over how far the"
    " kernels' is from it, and over how far vLLM's own is from it when computed again."
)


def decibels(expected: torch.Tensor, got: torch.Tensor) -> float:
    """The dB of expected over how far got is from it; inf where the two are the same."""
    expected, got = expected.float(), got.float()
    noise = (got - expected).square().sum()
    return float(10 * torch.log10(expected.square().sum() / noise)) if noise > 0 else float("inf")


def format_line(index: Any, module: str, cells: Sequence[str]) -> str:
    return (f"{index:>4} {module:<20}" + "".join(f"{cell:<27} " for cell in cells)).rstrip()


class CheckedMonoRunner(MonoRunner):
    """MonoRunner, but a step's embedding and layers are computed by vLLM's own code.

    On the steps compared (COMPARED_STEPS, COMPARED_EVERY, COMPARED_MOST), AKLR's kernels are run too, on
    the inputs vLLM's own are given, and rank 0 logs the comparison. A step captured into a CUDA graph is
    not compared.
    """

    def __init__(self, model: Any, served_rows: tuple[int, ...]) -> None:
        super().__init__(model, served_rows)
        self._step_counts: dict[int, int] = {}  # the steps run so far without a CUDA graph, by their rows
        self._compared: dict[int, int] = {}  # those of them compared
        self._lines: list[str] | None = None  # of the step being run, if it is compared
        logger.warning(
            "%s=1: the steps are computed by vLLM's own code, and AKLR compares the first %d steps of each"
            " number of rows, then one in %d, %d at the most. A step captured into a CUDA graph is not"
            " compared: start the server with --enforce-eager. %s",
            CHECK_ENV,
            COMPARED_STEPS,
            COMPARED_EVERY,
            COMPARED_MOST,
            LEGEND,
            rank=0,
        )

    def forward(
        self, input_ids: torch.Tensor | None, positions: torch.Tensor, *rest: Any, **named: Any
    ) -> Any:
        rows, step = positions.shape[0], 0
        if get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE:
            step = self._step_counts[rows] = self._step_counts.get(rows, 0) + 1
        due = 1 <= step <= COMPARED_STEPS or (step > 0 and step % COMPARED_EVERY == 0)
        self._lines = [] if due and self._compared.get(rows, 0) < COMPARED_MOST else None
        if self._lines is not None:
            self._compared[rows] = self._compared.get(rows, 0) + 1
        out = super().forward(input_ids, positions, *rest, **named)
        if self._lines is not None:
            head = (
                f"{CHECK_ENV}: step {step} of {rows} rows, AKLR's kernels against vLLM's own on the same"
                " inputs"
            )
            logger.warning("%s", "\n".join([head, *self._lines]), rank=0)
        self._lines = None
        return out

    def _run_layers(self, positions: torch.Tensor, hidden_states: Any) -> Any:
        """vLLM's own layers and final norm, as DeepseekV32Model.forward runs them.

        In a step that is compared, three passes: the step by the kernels alone, the step by vLLM's own
        code, then vLLM's own code again with each layer's kernel run beside it. The last pass gives the
        step's result.
        """
        if self._lines is None:
            return self._own_layers(positions, hidden_states, None)
        embedded = hidden_states.clone()
        kernels = self._kernels_alone(positions, embedded.clone())
        first = self._own_layers(positions, embedded.clone(), None).clone()
        layers: list[tuple[int, str, float, float]] = []
        out = self._own_layers(positions, embedded, layers)
        cells = [f"{decibels(out, first):.1f} dB vLLM's own again"]
        if kernels is not None:
            cells.insert(0, f"{decibels(out, kernels):.1f} dB the kernels")
        self._lines.append(format_line("", "the step", cells))
        for kind in dict.fromkeys(kind for _, kind, _, _ in layers):
            for label, column in (("the kernel", 2), ("vLLM's own again", 3)):
                dbs = sorted(layer[column] for layer in layers if layer[1] == kind)
                line_cells = [
                    f"{len(dbs)} layers",
                    label,
                    f"least {dbs[0]:.1f} dB",
                    f"median {dbs[len(dbs) // 2]:.1f} dB",
                ]
                self._lines.append(format_line("", kind.removeprefix("vllm.glm53_"), line_cells))
        for index, kind, db, again in sorted(layers, key=lambda layer: layer[2])[:WORST_LAYERS]:
            line_cells = [f"{db:.1f} dB the kernel", f"{again:.1f} dB vLLM's own again"]
            self._lines.append(format_line(index, kind.removeprefix("vllm.glm53_"), line_cells))
        return out

    def _kernels_alone(self, positions: torch.Tensor, hidden_states: Any) -> Any:
        """The step's layers and final norm by the kernels, as MonoRunner runs them. None where a layer has
        no kernel.
        """
        topk_indices = None
        for operator, call in self._layer_calls():
            call |= {"hidden_states": hidden_states, "positions": positions}
            handed = "topk_indices" in operator.definition.inputs
            if handed:
                call["topk_indices"] = topk_indices
            kernel = self._layer_kernels[operator](**call)
            if kernel is None:
                return None
            if handed:
                hidden_states = kernel(**call)
            else:
                hidden_states, topk_indices = kernel(**call)
        return self._model.norm(hidden_states)

    def _own_layers(
        self,
        positions: torch.Tensor,
        hidden_states: Any,
        compared: list[tuple[int, str, float, float]] | None,
    ) -> Any:
        """vLLM's own layers and final norm.

        With compared, each layer's kernel is run first, on the whole stream entering the layer, and vLLM's
        layer is run twice. compared gets, for each layer: its index, its kind, the dB of the kernel and
        the dB of vLLM's second run. Both dB are of what the layer adds to the stream.
        """
        residual = None
        calls = self._layer_calls() if compared is not None else None
        entering = hidden_states
        for index, layer in enumerate(self._model.layers):
            got = None
            if calls is not None:
                operator, call = calls[index]
                call |= {"hidden_states": entering.clone(), "positions": positions}
                if "topk_indices" in operator.definition.inputs:  # what vLLM's last selecting layer left
                    call["topk_indices"] = layer.self_attn.topk_indices_buffer[: positions.shape[0]].clone()
                kernel = self._layer_kernels[operator](**call)
                if kernel is not None:
                    got = kernel(**call)
                    got = got if "topk_indices" in operator.definition.inputs else got[0]
            again = None
            if got is not None:  # on copies: vLLM's layer writes what it is given
                own, stream = layer(
                    positions, hidden_states.clone(), None if residual is None else residual.clone()
                )
                again = stream + tensor_model_parallel_all_reduce(own.clone())
            hidden_states, residual = layer(positions, hidden_states, residual)
            if calls is not None:
                # the whole stream the layer leaves: vLLM itself sums it in the layer after
                leaving = residual + tensor_model_parallel_all_reduce(hidden_states.clone())
                if got is not None and again is not None and compared is not None:
                    added = leaving.float() - entering.float()
                    compared.append(
                        (
                            index,
                            calls[index][0].name,
                            decibels(added, got.float() - entering.float()),
                            decibels(added, again.float() - entering.float()),
                        )
                    )
                entering = leaving
        hidden_states, _ = fused_allreduce_rms_norm(hidden_states, residual, self._model.norm)
        return hidden_states

    def _embed(self, input_ids: torch.Tensor) -> Any:
        theirs = self._model.embed_input_ids(input_ids)
        if self._lines is not None:
            call = self._embed_call(input_ids)
            kernel, cell = self._embed_kernel(**call), "no kernel"
            if kernel is not None:
                apart = (kernel(**call).float() - theirs.float()).abs().max()
                cell = "same" if apart == 0 else f"{apart:.3g} apart at the most"
            self._lines.append(format_line("", "embed", [cell]))
        return theirs
