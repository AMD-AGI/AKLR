# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3's mono kernel for vLLM: AKLR's kernels run a whole decode step.

In a server started with --monokernel, AklrGlm53Model (model.py) hands over its decode steps of up to 16
rows (SERVED_ROWS). MonoRunner runs such a step module by module: the embedding and each layer by an AKLR
kernel, then vLLM's own final norm. A step handed over never falls back to vLLM's own code: a missing
kernel stops the server with an error. With the check switch on, check.py's CheckedMonoRunner runs the
steps instead.

How this is wired into vLLM: README.md.
"""

from collections.abc import Callable
from operator import attrgetter
from typing import Any, cast

import torch
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.platforms.rocm import on_gfx950

from aklr.core.logger import logger
from aklr.core.operator import DistOperator, Tensor
from aklr.plugins.vllm.models.glm53.mono.choose import choose_kernels, evaluated_sizes, is_checking
from aklr.plugins.vllm.models.glm53.mono.embed.operator import Glm53Embed
from aklr.plugins.vllm.models.glm53.mono.layers.operator import (
    SIZED_BY_SERVER,
    Glm53DenseIndexLayer,
    Glm53MoeIndexLayer,
    Glm53MoeLayer,
)
from aklr.plugins.vllm.models.glm53.mono.layers.reference import HELD, INDEX_TOPK, KV_CACHE_DTYPE
from aklr.plugins.vllm.models.glm53.server_config import (
    expert_parallel_disable_reasons,
    fp8_weights_disable_reasons,
    routed_experts_disable_reasons,
    tensor_parallel_disable_reasons,
)

# ---- Constants ----

# The row counts of the steps handed over. A row is a token: with MTP a request has several rows.
SERVED_ROWS = tuple(range(1, 17))
TP_SIZES = (8,)


# ---- The inputs of a layer's kernel ----


def layer_operator(layer: Any) -> type[DistOperator]:
    """The operator for one of vLLM's layers, by its kind."""
    assert not layer.zero_mlp_output  # each rank computes its shard of the MLP, and the ranks are summed
    selects = layer.self_attn.indexer is not None  # without an indexer it attends an earlier layer's top-k
    if hasattr(layer.mlp, "gate_up_proj"):  # the dense MLP
        assert selects, "a dense layer that shares the top-k has no kind here"
        return Glm53DenseIndexLayer
    return Glm53MoeIndexLayer if selects else Glm53MoeLayer


def layer_weights(layer: Any, operator: type[DistOperator]) -> dict[str, Any]:
    """The operator's inputs that the layer holds: vLLM's own tensors, not copies."""
    return {name: attrgetter(HELD[name])(layer) for name in operator.definition.inputs if name in HELD}


def step_rows(layer: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """(block_table, seq_lens) of the current step, one row per token.

    Read from the metadata vLLM builds for the indexer of layer, which must have one. vLLM's attention
    metadata is per request. The indexer's is already spread over the rows of a verify step. Both are views
    of buffers vLLM refills before each step, so a CUDA graph reads the current step's values.
    """
    context = get_forward_context()
    rows = context.slot_mapping[layer.self_attn.layer_name].shape[0]
    decode = context.attn_metadata[layer.self_attn.indexer.k_cache.prefix].decode
    block_table, seq_lens = decode.block_table, decode.seq_lens
    if block_table.shape[0] != rows or seq_lens.shape != (rows, 1) or decode.requires_padding:
        raise RuntimeError(
            f"--monokernel: a step of {rows} rows whose indexer is given a block table of"
            f" {tuple(block_table.shape)} and lengths of {tuple(seq_lens.shape)}, not a row a token: AKLR's"
            " kernels read vLLM's tensors as vLLM 0.35.0 lays them out on gfx950"
        )
    return block_table, seq_lens[:, 0]


def step_inputs(
    layer: Any, operator: type[DistOperator], block_table: torch.Tensor, seq_lens: torch.Tensor
) -> dict[str, Any]:
    """The operator's inputs that belong to the current step, besides the stream, the positions and the
    top-k: the slots, the rows' block table and lengths (step_rows), and the layer's caches.
    """
    attention, context = layer.self_attn, get_forward_context()
    inputs = {
        "slot_mapping": context.slot_mapping[attention.layer_name],
        "block_table": block_table,
        "kv_cache": attention.kv_cache,
    }
    if "index_k_cache" in operator.definition.inputs:
        inputs |= {"seq_lens": seq_lens, "index_k_cache": attention.indexer.k_cache.kv_cache}
    return inputs


def stand_ins(operator: type[DistOperator], device: torch.device) -> dict[str, Any]:
    """Zero tensors in place of the inputs vLLM sizes by its server (SIZED_BY_SERVER), for picking a kernel.

    The runtime picks a kernel by its inputs' sizes. A server's KV cache is as large as its memory allows,
    so the pick uses the sizes the kernels were evaluated at (evaluated_sizes).
    """
    inputs = cast(dict[str, Tensor], operator.definition.inputs)  # none of a layer's is a scalar
    sizes = evaluated_sizes(operator, device)
    return {
        name: torch.zeros(
            [sizes.get(axis.name, 1) for axis in inputs[name].shape],
            dtype=inputs[name].dtypes[0],
            device=device,
        )
        for name in SIZED_BY_SERVER
        if name in inputs
    }


def padding_call(operator: type[DistOperator], rows: int, tensors: dict[str, Any]) -> dict[str, Any]:
    """A call of the operator on padding rows alone: a kernel reads no key for them and writes nothing.

    tensors are a layer's weights, caches and rotary table, and a block table, of which only the width is
    read.
    """
    inputs = cast(dict[str, Tensor], operator.definition.inputs)
    device = tensors["input_norm_weight"].device

    def filled(name: str, value: int, *shape: int) -> torch.Tensor:
        return torch.full(shape, value, dtype=inputs[name].dtypes[0], device=device)

    call = {
        "hidden_states": filled("hidden_states", 0, rows, tensors["input_norm_weight"].shape[0]),
        "positions": filled("positions", 0, rows),
        "slot_mapping": filled("slot_mapping", -1, rows),
        "block_table": filled("block_table", 0, rows, tensors["block_table"].shape[1]),
        "seq_lens": torch.zeros(rows, dtype=torch.int32, device=device),
        "topk_indices": torch.full((rows, INDEX_TOPK), -1, dtype=torch.int32, device=device),
    }
    call = tensors | call
    return {name: call[name] for name in inputs}


# ---- A step ----


class MonoRunner:
    """Runs a step that AklrGlm53Model hands over.

    It follows DeepseekV32Model.forward of vLLM 0.35.0, without the branches such a step never takes:
    - pipeline parallelism: config_disable_reasons refuses it;
    - hidden states for a draft model: MTP asks for none, and config_disable_reasons refuses other methods;
    - a step given as embeddings: supports_step does not take it.

    With MTP, vLLM counts a verify step as a decode step, so it is handed over too, one row per token.
    The draft model is another model, and runs vLLM's own code.
    """

    def __init__(self, model: Any, served_rows: tuple[int, ...]) -> None:
        self._model = model
        assert (model.start_layer, model.end_layer) == (0, len(model.layers))
        assert not model.aux_hidden_state_layers
        self._served_rows = served_rows
        self._attention = model.layers[0].self_attn.layer_name  # supports_step reads this layer's metadata
        self._embed_weight = model.embed_tokens.weight  # this rank's shard
        ids = {
            f"{rows} rows": torch.zeros(rows, dtype=torch.int32, device=self._embed_weight.device)
            for rows in served_rows
        }
        self._embed_kernel = choose_kernels(
            Glm53Embed, {name: self._embed_call(input_ids) for name, input_ids in ids.items()}
        )
        # Set at the first step (_pick_layer_kernels): vLLM makes the layers' caches after the model.
        self._layers: list[tuple[type[DistOperator], dict[str, Any]]] | None = None  # (operator, weights)
        self._layer_kernels: dict[type[DistOperator], Callable[..., Any]] = {}

    def supports_step(self, positions: torch.Tensor, inputs_embeds: torch.Tensor | None) -> bool:
        """Whether to take this step: a decode or verify step of a served row count, given as token ids.

        It reads only what is the same on every rank, so the ranks agree.
        """
        if inputs_embeds is not None or positions.shape[0] not in self._served_rows:
            return False
        if not is_forward_context_available():
            return False
        context = get_forward_context()
        # a piecewise capture is replayed for steps with prefills too
        if context.cudagraph_runtime_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
            return False
        metadata = context.attn_metadata
        if not isinstance(metadata, dict):  # a profiling run has none
            return False
        step = metadata[self._attention]
        return bool(step.num_prefills == 0 and step.num_decodes > 0)

    def _embed_call(self, input_ids: torch.Tensor) -> dict[str, Any]:
        return {"input_ids": input_ids, "embed_weight": self._embed_weight}

    def _embed(self, input_ids: torch.Tensor) -> Any:
        call = self._embed_call(input_ids)
        return self._embed_kernel(**call)(**call)

    def _layer_calls(self) -> list[tuple[type[DistOperator], dict[str, Any]]]:
        """Each layer's operator and its kernel's inputs in the current step, without the stream, the
        positions and the top-k.
        """
        layers = self._model.layers
        block_table, seq_lens = step_rows(layers[0])
        if self._layers is None:
            self._layers = self._pick_layer_kernels(block_table, seq_lens)
        return [
            (operator, weights | step_inputs(layer, operator, block_table, seq_lens))
            for layer, (operator, weights) in zip(layers, self._layers, strict=True)
        ]

    def _pick_layer_kernels(
        self, block_table: torch.Tensor, seq_lens: torch.Tensor
    ) -> list[tuple[type[DistOperator], dict[str, Any]]]:
        """Picks the kernels of each kind of layer. Returns each layer's operator and weights.

        Called at the first step, on every rank at once. For each kind, the kernels are picked on stand-in
        sizes (stand_ins), then run once on padding rows with the caches of the first layer of the kind. A
        kernel is compiled at its first call, which has to come before vLLM captures its CUDA graphs. vLLM
        warms a step up before it captures it, so the first step is not a capture.
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "--monokernel: the first decode step AKLR's kernels are handed is one vLLM captures"
                " into a CUDA graph, and the layers' kernels are picked and set up at their first step:"
                " leave vLLM its warm-up before a capture (cudagraph_num_of_warmups)"
            )
        self._check_one_block_table()
        layers = self._model.layers
        operators = [layer_operator(layer) for layer in layers]
        weights = [layer_weights(layer, operator) for layer, operator in zip(layers, operators, strict=True)]
        kinds = list(dict.fromkeys(operators))  # in order of first use: the same on every rank
        for operator in kinds:
            first = operators.index(operator)
            stand_in = weights[first] | stand_ins(operator, self._embed_weight.device)
            kernel_of = choose_kernels(
                operator,
                {f"{rows} rows": padding_call(operator, rows, stand_in) for rows in self._served_rows},
            )
            del stand_in
            on_its_caches = weights[first] | step_inputs(layers[first], operator, block_table, seq_lens)
            for rows in self._served_rows:
                call = padding_call(operator, rows, on_its_caches)
                kernel_of(**call)(**call)
            self._layer_kernels[operator] = kernel_of
        logger.info(
            "monokernel aklr_glm53: AKLR's kernels of the %d layers are picked: %s",
            len(layers),
            ", ".join(f"{operators.count(operator)} of {operator.name}" for operator in kinds),
            rank=0,
        )
        return list(zip(operators, weights, strict=True))

    def _check_one_block_table(self) -> None:
        """Raises unless vLLM gives every layer's attention and indexer the same block table.

        Every layer's kernel is given the block table of the first layer's indexer (step_rows).
        """
        context = get_forward_context()
        layers = self._model.layers
        table = context.attn_metadata[layers[0].self_attn.layer_name].block_table
        names = [layer.self_attn.layer_name for layer in layers] + [
            layer.self_attn.indexer.k_cache.prefix for layer in layers if layer.self_attn.indexer is not None
        ]
        unlike = [name for name in names if context.attn_metadata[name].block_table is not table]
        if unlike:
            raise RuntimeError(
                f"--monokernel: vLLM gives {len(unlike)} of the layers' caches ({unlike[0]}, ...) another"
                " block table than the first layer's: AKLR's kernels read one for a step"
            )

    def _run_layers(self, positions: torch.Tensor, hidden_states: Any) -> Any:
        """Runs the layers' kernels in turn, then vLLM's final norm.

        A layer without an indexer attends the top-k of the last layer that has one. A kernel returns the
        whole stream, already summed over the ranks, so the final norm is the plain one.
        """
        topk_indices = None
        for operator, call in self._layer_calls():
            call |= {"hidden_states": hidden_states, "positions": positions}
            if "topk_indices" in operator.definition.inputs:
                call["topk_indices"] = topk_indices
                hidden_states = self._layer_kernels[operator](**call)(**call)
            else:
                hidden_states, topk_indices = self._layer_kernels[operator](**call)(**call)
        return self._model.norm(hidden_states)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> Any:
        """Takes the parameters of the model's forward."""
        assert input_ids is not None and intermediate_tensors is None and inputs_embeds is None
        return self._run_layers(positions, self._embed(input_ids))


# ---- What AklrGlm53Model reads when a server starts ----


def build(model: Any) -> MonoRunner:
    """Makes what runs the steps of a model whose weights are loaded. Every rank calls this at once."""
    if is_checking():
        from aklr.plugins.vllm.models.glm53.mono.check import CheckedMonoRunner  # it imports this module

        return CheckedMonoRunner(model, SERVED_ROWS)
    built = MonoRunner(model, SERVED_ROWS)
    logger.info(
        "monokernel aklr_glm53 runs decode steps of up to %d rows, those that verify draft tokens among"
        " them: AKLR's kernels of the embedding and of the layers, then vLLM's own final norm; every other"
        " step, and a draft model, runs vLLM's own forward",
        SERVED_ROWS[-1],
        rank=0,
    )
    return built


def config_disable_reasons(vllm_config: Any) -> list[str]:
    """Reasons why AKLR's kernels cannot run a server of this config. With any, the server does not start."""
    parallel = vllm_config.parallel_config
    reasons = [] if on_gfx950() else ["the GPU is not gfx950"]
    reasons += tensor_parallel_disable_reasons(vllm_config, TP_SIZES)
    if parallel.pipeline_parallel_size != 1:
        reasons.append("pipeline parallel is on")
    if parallel.data_parallel_size != 1:
        reasons.append("data parallel is on")
    reasons += expert_parallel_disable_reasons(vllm_config) + fp8_weights_disable_reasons(vllm_config)
    reasons += routed_experts_disable_reasons(vllm_config)
    if vllm_config.cache_config.cache_dtype != KV_CACHE_DTYPE:
        reasons.append(
            f"the KV cache is {vllm_config.cache_config.cache_dtype}, not {KV_CACHE_DTYPE}"
            f" (--kv-cache-dtype {KV_CACHE_DTYPE})"
        )
    speculative = vllm_config.speculative_config
    if speculative is not None and speculative.method != "mtp":
        reasons.append(
            f"speculative decoding is {speculative.method}, not mtp: AKLR's kernels run the steps that"
            " verify the tokens of GLM-5.3's own draft model alone, which asks no layer's hidden states"
        )
    return reasons + _forward_disable_reasons(vllm_config) + _weights_disable_reasons(vllm_config)


def _forward_disable_reasons(vllm_config: Any) -> list[str]:
    """Reasons from how the server runs the model's forward. MonoRunner is called inside it, and
    supports_step needs the attention metadata of one whole decode step.
    """
    compilation = vllm_config.compilation_config
    reasons = []
    if compilation.mode == CompilationMode.STOCK_TORCH_COMPILE:
        reasons.append(
            "the model's forward is compiled by torch.compile (compilation mode STOCK_TORCH_COMPILE)"
        )
    graphs = compilation.cudagraph_mode
    if graphs not in (None, CUDAGraphMode.NONE) and graphs.decode_mode() != CUDAGraphMode.FULL:
        reasons.append(
            f"the CUDA graphs of decode steps are {graphs.decode_mode().name}, not FULL: no step of them"
            " would be handed over"
        )
    if vllm_config.parallel_config.use_ubatching:
        reasons.append("dual-batch overlap is on")
    return reasons


def _weights_disable_reasons(vllm_config: Any) -> list[str]:
    """Reasons from what moves or changes the loaded weights: the kernels read them in place."""
    offload = vllm_config.offload_config
    reasons = []
    if vllm_config.model_config.enable_sleep_mode:
        reasons.append("sleep mode is on")
    if offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0:
        reasons.append("weights are offloaded to the CPU")
    if vllm_config.weight_transfer_config is not None:
        reasons.append("weight updates are on")
    return reasons
