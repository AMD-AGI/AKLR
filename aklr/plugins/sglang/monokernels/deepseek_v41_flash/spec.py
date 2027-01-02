# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's mono kernel: sglang hands it the model's decode steps, or with DSpark its verify
steps, of SERVED_ROWS rows, and it runs each as sglang's own forward does. Each of the 40 layers is computed
by one launch of AKLR's kernel of its kind, and so are the token embedding, each Engram and what follows the
last layer. The hashing for Engram and the logits processor are sglang's own. A step it took is never left to
sglang's own layers: where a kernel is missing or cannot run, the server stops with an error that tells why,
most when it starts.
With the check switch on (AKLR_PLUGIN_SGLANG_MONO_CHECK=1) the steps are run by check.py's CheckedMonoRunner
instead.
"""

from itertools import product
from typing import Any, NamedTuple, cast

import torch
from sglang.kernels.plugin_kernels.amd.spec import (
    BuildContext,
    DeviceLimits,
    Feature,
    MonoSpec,
    Numerics,
    NumericsKind,
    Plan,
    Requirements,
    StepMetadata,
)
from sglang.srt.distributed import get_tp_group
from sglang.srt.layers.attention.dsv4.dsv41_sparse import token_req_indices
from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
from sglang.srt.mem_cache.deepseek_v4_memory_pool import resolve_compress_state_ring_size
from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool
from sglang.srt.runtime_context import get_spec

from aklr.core.operator import DistOperator, Tensor
from aklr.plugins.sglang.monokernels import conflict_reasons
from aklr.plugins.sglang.monokernels.choose import choose_kernels, evaluated_sizes, is_checking
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.embed.operator import DeepseekV41Embed
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.engram.operator import DeepseekV41Engram
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.final.operator import DeepseekV41Final
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.layers.operator import (
    DeepseekV41CandidateSourceLayer,
    DeepseekV41IndexLayer,
    DeepseekV41PairSourceLayer,
    DeepseekV41SparseLayer,
    DeepseekV41WindowLayer,
)
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.layers.reference import (
    BLOCK_POSITIONS,
    CANDIDATE_BLOCKS,
    INDEX_TOPK,
    MIX_EPS,
    RECORD_BYTES,
    ROUTED_SCALE,
    SINKHORN_ROUNDS,
    STREAMS,
    SWIGLU_LIMIT,
)

# ---- Constants ----

# the rows of a step sglang is told to hand over: with DSpark a request has 6 of them, without it 1
SERVED_ROWS = (1, 2, 4, 6, 8, 12, 16)
TP_SIZES = (4,)
# the workgroups of a layer's launch, one a compute unit of an MI355X: each waits for the others, so all
# must run at once
RESIDENT_BLOCKS = 256
LAYER_OPERATORS: dict[str, type[DistOperator]] = {
    "window_layer": DeepseekV41WindowLayer,
    "sparse_layer": DeepseekV41SparseLayer,
    "index_layer": DeepseekV41IndexLayer,
    "pair_source_layer": DeepseekV41PairSourceLayer,
    "candidate_source_layer": DeepseekV41CandidateSourceLayer,
}
STAND_IN_SIZE = 64  # of an axis sglang sizes by its server, in a stand-in call, where no kernel fixes one
STAND_IN_PAGE_BYTES = 256 * RECORD_BYTES  # of a KV page there: no less than an entry
# what the operators fix of the model that no tensor's shape tells, by its name in the config
MODEL_CONFIG = {
    "hidden_act": "silu",
    "swiglu_limit": SWIGLU_LIMIT,
    "scoring_func": "sqrtsoftplus",
    "topk_method": "noaux_tc",
    "norm_topk_prob": True,
    "routed_scaling_factor": ROUTED_SCALE,
    "rms_norm_eps": 1e-20,
    "hc_mult": STREAMS,
    "hc_sinkhorn_iters": SINKHORN_ROUNDS,
    "hc_eps": MIX_EPS,
    "hc_pre_from_prev_sublayer": True,
    "sliding_window": 128,
    "index_topk": INDEX_TOPK,
    "candidate_source_layer_id": 20,
    "candidate_topk_blocks": CANDIDATE_BLOCKS,
    "candidate_block_size": BLOCK_POSITIONS,
}


# ---- What a layer leaves the next: draft.py runs its layers with these too ----


class StreamState(NamedTuple):
    """The residual streams between two layers, the MoE's output of the first not added yet. The fields are
    inputs of the operators, which tell what each is.
    """

    mlp_out: torch.Tensor
    residual: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    pre: torch.Tensor


class StreamStateMaker:
    """Makes a StreamState of residual streams that lack nothing, as the first layer and a layer after Engram
    are given: its MoE output is zeros, so these layers take the kernel of the others.
    """

    def __init__(self, rows: int, hidden: int, device: torch.device) -> None:
        self.device, self._hidden = device, hidden
        self._mlp_out = torch.zeros(rows, hidden, dtype=torch.bfloat16, device=device)
        self._post = torch.zeros(rows, STREAMS, device=device)
        self._comb = torch.eye(STREAMS, device=device).repeat(rows, 1, 1)
        self._pre = torch.zeros(rows, STREAMS, device=device)
        self._pre[:, 0] = 1.0  # the first layer takes stream 0: the four are the embedding

    def from_residual(self, residual: torch.Tensor, pre: torch.Tensor | None = None) -> StreamState:
        rows = residual.shape[0]
        return StreamState(
            self._mlp_out[:rows],
            residual,
            self._post[:rows],
            self._comb[:rows],
            self._pre[:rows] if pre is None else pre,
        )

    def empty(self, rows: int) -> StreamState:
        """One of zeros."""
        shape = (rows, STREAMS, self._hidden)
        return self.from_residual(torch.zeros(shape, dtype=torch.bfloat16, device=self.device))


ENGRAM_STREAM = ("mlp_out", "residual", "post", "comb")  # what Engram takes of a StreamState


def add_mlp_out(stream: StreamState, layer: Any) -> torch.Tensor:
    """The residual streams with the MoE's output added, by sglang's own code: any layer's does."""
    mlp_out = get_tp_group().all_reduce(stream.mlp_out)
    return layer.hc_post(mlp_out, stream.residual, stream.post, stream.comb)


# ---- The inputs of a layer's kernel ----


def _layer_kind(layer: Any) -> str:
    """Which kind of layer one of sglang's is: a name of LAYER_OPERATORS."""
    attn = layer.self_attn
    if attn.compress_ratio == 0:
        return "window_layer"
    if attn.indexer is None:
        return "sparse_layer"
    if attn.compressor is None:
        return "index_layer"
    return "pair_source_layer" if attn.compress_ratio == 2 else "candidate_source_layer"


def layer_weights(layer: Any, kind: str, routed_per_row: int) -> dict[str, Any]:
    """The inputs of the kind's operator that are a layer's own: sglang's tensors, as it holds them. The
    complex ones are seen as real, and scales as their codes: torch.compile takes neither beside a tensor
    that is written.
    """
    attn, moe = layer.self_attn, layer.mlp

    def linear(name: str, module: Any) -> dict[str, Any]:
        return {f"{name}_weight": module.weight, f"{name}_codes": module.weight_scale_mx_e8m0}

    if attn.fuse_wqa_wkv:  # one weight, the query's rows first
        weight, codes, q_rows = attn.wqkv_a.weight, attn.wqkv_a.weight_scale_mx_e8m0, attn.q_lora_rank
        projections = {
            "q_a_weight": weight[:q_rows],
            "q_a_codes": codes[: q_rows // 32],
            "kv_weight": weight[q_rows:],
            "kv_codes": codes[q_rows // 32 :],
        }
    else:
        projections = linear("q_a", attn.wq_a) | linear("kv", attn.wkv)
    own = (
        projections
        | linear("q_b", attn.wq_b)
        | linear("o_b", attn.wo_b)
        | {
            "attn_mix_weight": layer.hc_attn_fn,
            "attn_mix_scale": layer.hc_attn_scale,
            "attn_mix_bias": layer.hc_attn_base,
            "input_norm_weight": layer.input_layernorm.weight,
            "freqs_cis": torch.view_as_real(attn.freqs_cis),
            "q_norm_weight": attn.q_norm.weight,
            "kv_norm_weight": attn.kv_norm.weight,
            "attn_sink": attn.attn_sink,
            "o_a_weight": attn.wo_a.weight,
            "mlp_mix_weight": layer.hc_ffn_fn,
            "mlp_mix_scale": layer.hc_ffn_scale,
            "mlp_mix_bias": layer.hc_ffn_base,
            "post_norm_weight": layer.post_attention_layernorm.weight,
            "router_weight": moe.gate.weight,
            "correction_bias": moe.gate.e_score_correction_bias,
            "w13_weight": moe.experts.w13_weight,
            "w13_codes": moe.experts.w13_weight_scale_inv.view(torch.uint8),
            "w2_weight": moe.experts.w2_weight,
            "w2_codes": moe.experts.w2_weight_scale_inv.view(torch.uint8),
            "routed_per_row": routed_per_row,
            "shuffled": _is_shuffled(attn.wq_b),
        }
    )
    if kind in ("index_layer", "pair_source_layer", "candidate_source_layer"):
        indexer = attn.indexer
        own |= linear("index_q", indexer.wq_b) | {
            "index_head_weight": indexer.weights_proj.weight,
            "index_head_scale": indexer.head_weight_scale,
        }
    if kind in ("pair_source_layer", "candidate_source_layer"):
        compressor = attn.compressor
        projection = compressor.wkv_gate if kind == "pair_source_layer" else compressor.wkv
        own |= {
            "compress_weight": projection.weight,
            "compress_norm_weight": compressor.norm.weight,
            "index_k_weight": attn.indexer.wk.weight,
            "index_k_norm_weight": attn.indexer.k_norm.weight,
        }
    return own


def _is_shuffled(linear: Any) -> bool:
    """Whether sglang keeps a linear's fp8 weight in aiter's tiles (SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE)."""
    return bool(getattr(linear, "mxfp8_aiter_preshuffled", False))


def window_inputs(layer_id: int, positions: torch.Tensor, forward_batch: Any) -> dict[str, Any]:
    """The inputs of every kind that are of a step: the rows' places in the layer's window."""
    backend, pool = get_attn_backend(), get_token_to_kv_pool()
    core = backend.forward_metadata.core_attn_metadata
    return {
        "positions": positions.long(),
        "window_out_slots": backend.get_swa_out_cache_loc(forward_batch),
        "window_cache": pool.get_swa_raw_buffer(layer_id),
        "window_slots": core.swa_page_indices,
        "window_lens": core.swa_topk_lengths,
    }


def _compressed_inputs(layer_id: int, kind: str, ratio: int, forward_batch: Any) -> dict[str, Any]:
    """The inputs of a kind with compressed KV that are of a step. A layer that selects writes its choice
    where sglang keeps it, one place for each ratio, and the layers after it read it there.
    """
    pool, metadata = get_token_to_kv_pool(), get_attn_backend().forward_metadata
    core = metadata.core_attn_metadata
    inputs = {
        "kv_cache": pool.get_extra_key_buffer(layer_id),
        "topk_slots": core.sparse_page_indices(ratio),
        "topk_lens": core.sparse_topk_lengths(ratio),
    }
    if kind == "sparse_layer":
        return inputs
    core.drop_folded_sparse_indices(ratio)
    index = metadata.low_ratio_indexer_metadata(ratio)
    inputs |= {
        "index_keys": pool.get_index_k_fp4_payload_buffer(layer_id),
        "index_key_codes": pool.get_index_k_fp4_scale_buffer(layer_id),
        "page_table": index.page_table,
        "compressed_lens": index.compressed_seq_lens,
    }
    if kind == "index_layer":
        return inputs
    inputs |= {
        "token_slots": core.raw_out_loc,
        "index_out_slots": core.c2_out_loc if ratio == 2 else core.c1_out_loc,
    }
    if kind == "candidate_source_layer":
        return inputs
    pairs, requests = pool.get_attention_compress_states(layer_id), metadata.low_ratio_req_indices
    return inputs | {
        "pending_pairs": pairs.kv_score_buffer.kv_score,
        "row_requests": token_req_indices(forward_batch) if requests is None else requests,
        "rows_per_request": forward_batch.input_ids.shape[0] // forward_batch.batch_size,
        "ring_size": pairs.ring_size,
    }


def _rows_per_request() -> int:
    """The rows a request has in a step: a verify step's with speculative decoding, else 1."""
    spec = get_spec()
    return int(spec.speculative_num_draft_tokens) if spec.speculative_algorithm else 1


def stand_in_calls(
    kind: str, own: dict[str, Any], widths: tuple[int, ...], window_width: int
) -> dict[str, dict[str, Any]]:
    """Calls of the kind's operator that stand for those of steps of the widths, on a layer's own inputs, as
    choose_kernels takes them. sglang's pools are not there yet when a spec is built, so the caches and tables
    here are zeros, never sglang's. The rows are those a graph is padded with, which write slot 0 alone.
    """
    operator = LAYER_OPERATORS[kind]
    inputs, device = operator.definition.inputs, own["input_norm_weight"].device
    sizes = evaluated_sizes(operator, device)
    for name, value in own.items():
        if isinstance(value, torch.Tensor):
            shape = cast(Tensor, inputs[name]).shape
            sizes |= {axis.name: size for axis, size in zip(shape, value.shape, strict=True)}
    sizes |= {
        "streams": STREAMS,
        "window_width": window_width,
        "window_page_bytes": STAND_IN_PAGE_BYTES,
        "kv_page_bytes": STAND_IN_PAGE_BYTES,
        "topk": INDEX_TOPK,
        "blocks": CANDIDATE_BLOCKS,
    }
    scalars = {"rows_per_request": _rows_per_request(), "ring_size": resolve_compress_state_ring_size(2)}

    def stand_in(name: str, sized: dict[str, int], dtypes: dict[str, torch.dtype]) -> Any:
        value = inputs[name]
        if not isinstance(value, Tensor):
            return scalars[name]
        shape = [(sizes | sized).get(axis.name, STAND_IN_SIZE) for axis in value.shape]
        tensor = torch.empty(shape, dtype=dtypes.get(name, value.dtypes[0]), device=device)
        tensor.view(torch.uint8).zero_()  # torch fills no fp4 tensor
        return tensor

    # sglang gives slots in int64 or int32, each its own, by whether it captures a graph
    slots = [name for name in ("token_slots", "index_out_slots") if name in inputs]
    calls = {}
    for rows in widths:
        for captured_rows in (0, rows) if "captured" in inputs else (0,):
            for dtypes in product((torch.int64, torch.int32), repeat=len(slots)):
                sized = {"rows": rows, "captured_rows": captured_rows}
                given = dict(zip(slots, dtypes, strict=True))
                calls[f"{rows} rows, {captured_rows} captured, slots {[*given.values()]}"] = {
                    name: own[name] if name in own else stand_in(name, sized, given) for name in inputs
                }
    return calls


def _engram_weights(engram: Any) -> dict[str, Any]:
    """The inputs of its operator that are an Engram's own."""
    table, wkv = engram.embed, engram.wkv
    return {
        "table_weight": table.weight,
        "table_codes": table.scale.view(torch.uint8),
        "row_start": table.row_start,
        "wkv_weight": wkv.weight,
        "wkv_codes": wkv.weight_scale_mx_e8m0,
        "q_weight": engram.q_weight,
        "k_weight": engram.k_weight,
        "shuffled": _is_shuffled(wkv),
        "image_token_id": engram.image_token_id,
    }


def _engram_calls(
    own: dict[str, Any], state_maker: StreamStateMaker, hash_shape: tuple[int, int], widths: tuple[int, ...]
) -> dict[str, dict[str, Any]]:
    """As stand_in_calls, of an Engram; hash_shape is that of the hashes sglang makes a row."""
    device, calls = state_maker.device, {}
    for rows in widths:
        stream = state_maker.empty(rows)
        calls[f"{rows} rows"] = own | {
            **{name: getattr(stream, name) for name in ENGRAM_STREAM},
            "hash_ids": torch.zeros(rows, *hash_shape, dtype=torch.int64, device=device)[:, 0],
            "input_ids": torch.zeros(rows, dtype=torch.int64, device=device),
        }
    return calls


def embed_calls(embed_weight: torch.Tensor, widths: tuple[int, ...]) -> dict[str, dict[str, Any]]:
    """As stand_in_calls, of the embedding."""
    device = embed_weight.device
    return {
        f"{rows} rows": {
            "input_ids": torch.zeros(rows, dtype=torch.int64, device=device),
            "embed_weight": embed_weight,
        }
        for rows in widths
    }


def final_calls(
    state_maker: StreamStateMaker, norm_weight: torch.Tensor | None, widths: tuple[int, ...]
) -> dict[str, dict[str, Any]]:
    """As stand_in_calls, of what follows the last layer."""
    return {
        f"{rows} rows": state_maker.empty(rows)._asdict() | {"norm_weight": norm_weight} for rows in widths
    }


# ---- A step ----


class MonoRunner:
    """What sglang runs a step it routes here with: the step of DeepseekV4ForCausalLM.forward and of what it
    calls in turn (DeepseekV4Model.forward and _forward_layers_hc_pre_from_prev), as sglang 1.0.0, the one
    version declared, has them, without the branches no server of this spec takes:
    - pipeline, context and expert parallelism, DP attention, two-batch overlap: not among SPEC.features, so
      sglang refuses to start with any;
    - an idle step, a prefill and what comes with it alone (the late layers' tail, images, embeddings in place
      of tokens): sglang routes decode and verify steps alone here;
    - a packed verify step, the recorder of the experts' distribution: SPEC.requires refuses them.
    The asserts are of these.

    A kind of layer's kernels are picked when this is built, on stand-in calls of its first layer, as its
    layers' calls are alike but for their weights.
    """

    def __init__(self, model: Any, hf_config: Any, widths: tuple[int, ...]) -> None:
        self._model = model
        self._backbone = backbone = model.model
        assert (backbone.start_layer, backbone.end_layer) == (0, len(backbone.layers))
        self._kinds = [_layer_kind(layer) for layer in backbone.layers]
        self._weights = [
            layer_weights(layer, kind, hf_config.num_experts_per_tok)
            for layer, kind in zip(backbone.layers, self._kinds, strict=True)
        ]
        norm = backbone.layers[0].input_layernorm.weight
        self._state_maker = StreamStateMaker(max(widths), len(norm), norm.device)
        self._kernels = {
            kind: choose_kernels(
                LAYER_OPERATORS[kind],
                stand_in_calls(
                    kind, self._weights[self._kinds.index(kind)], widths, hf_config.sliding_window
                ),
            )
            for kind in dict.fromkeys(self._kinds)
        }
        self._embed_weight, self._norm_weight = backbone.embed_tokens.weight, backbone.norm.weight
        self._embed_kernels = choose_kernels(DeepseekV41Embed, embed_calls(self._embed_weight, widths))
        self._final_kernels = choose_kernels(
            DeepseekV41Final, final_calls(self._state_maker, self._norm_weight, widths)
        )
        self._engram_weights = {
            index: _engram_weights(layer.engram)
            for index, layer in enumerate(backbone.layers)
            if layer.engram is not None
        }
        hasher = backbone.engram_hasher
        self._engram_kernels = choose_kernels(
            DeepseekV41Engram,
            _engram_calls(
                next(iter(self._engram_weights.values())), self._state_maker, hasher.offsets.shape, widths
            ),
        )

    @torch.no_grad()
    def forward(
        self,
        plan: Plan,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: Any = None,
    ) -> Any:
        """As the model's forward, whose parameters these are after plan."""
        assert input_embeds is None and pp_proxy_tensors is None
        assert forward_batch.ragged_verify_layout is None
        hidden_states = self._run_backbone(input_ids, positions, forward_batch)
        return self._model._postprocess_output(hidden_states, input_ids, forward_batch)

    def _run_backbone(self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch: Any) -> Any:
        """As DeepseekV4Model.forward: (what the logits processor takes, the streams before it), and with
        DSpark the streams' means it reads.
        """
        backbone = self._backbone
        hash_ids = backbone.engram_hasher(input_ids, forward_batch)
        captured_layers = backbone.dspark_layers_to_capture or ()
        captured = AuxHiddenStatePacker(len(captured_layers))
        step_state: dict[str, Any] = {}  # what a layer of the step leaves for others than the next
        stream = self._state_maker.from_residual(self._embed(input_ids))
        for index, layer in enumerate(backbone.layers):
            if layer.engram is not None:
                residual = self._run_engram(index, stream, hash_ids, input_ids, forward_batch)
                stream = self._state_maker.from_residual(residual, stream.pre)
            is_captured = index in captured_layers
            step_state["captured"] = captured.slot(stream.mlp_out) if is_captured else stream.mlp_out[:0]
            stream = self._run_layer(index, stream, positions, forward_batch, step_state)
        out = self._final(stream)
        return (out, captured.finalize()) if captured_layers else out

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """The residual streams the first layer is given."""
        call = {"input_ids": input_ids, "embed_weight": self._embed_weight}
        return self._embed_kernels(**call)(**call)

    def _engram_call(
        self, index: int, stream: StreamState, hash_ids: torch.Tensor, input_ids: torch.Tensor
    ) -> dict[str, Any]:
        """The call of the kernel of the Engram before a layer."""
        return self._engram_weights[index] | {
            **{name: getattr(stream, name) for name in ENGRAM_STREAM},
            "hash_ids": hash_ids[:, self._backbone.layers[index].engram.layer_hash_index],
            "input_ids": input_ids,
        }

    def _run_engram(
        self,
        index: int,
        stream: StreamState,
        hash_ids: torch.Tensor,
        input_ids: torch.Tensor,
        forward_batch: Any,
    ) -> torch.Tensor:
        """The residual streams with what the Engram before a layer adds to them."""
        call = self._engram_call(index, stream, hash_ids, input_ids)
        return self._engram_kernels(**call)(**call)

    def _final(self, stream: StreamState) -> tuple[torch.Tensor, torch.Tensor]:
        """(the last norm's output, the streams it is of, side by side)."""
        call = stream._asdict() | {"norm_weight": self._norm_weight}
        return self._final_kernels(**call)(**call)

    def _layer_call(
        self,
        index: int,
        stream: StreamState,
        positions: torch.Tensor,
        forward_batch: Any,
        step_state: dict[str, Any],
    ) -> dict[str, Any]:
        """A layer's call of its kernel in a step, on sglang's tensors of the step."""
        attn, kind = self._backbone.layers[index].self_attn, self._kinds[index]
        call = self._weights[index] | stream._asdict()
        call |= window_inputs(attn.layer_id, positions, forward_batch)
        if kind != "window_layer":
            call |= _compressed_inputs(attn.layer_id, kind, attn.compress_ratio, forward_batch)
        if kind == "sparse_layer":
            call["captured"] = step_state["captured"]
        if kind == "index_layer":
            call["candidate_blocks"] = step_state["candidate_blocks"]
        return call

    def _run_layer(
        self,
        index: int,
        stream: StreamState,
        positions: torch.Tensor,
        forward_batch: Any,
        step_state: dict[str, Any],
    ) -> StreamState:
        """What a layer leaves of the stream it is given. step_state keeps the candidate source's blocks."""
        kind = self._kinds[index]
        assert kind == "sparse_layer" or len(step_state["captured"]) == 0
        call = self._layer_call(index, stream, positions, forward_batch, step_state)
        out = self._kernels[kind](**call)(**call)
        if kind == "candidate_source_layer":
            *out, step_state["candidate_blocks"] = out
        return StreamState(*out)


# ---- What sglang reads when a server starts ----


def _build(model: Any, hf_config: Any, context: BuildContext) -> MonoRunner:
    if is_checking():
        # here, not above: check.py imports this module
        from aklr.plugins.sglang.monokernels.deepseek_v41_flash.check import CheckedMonoRunner

        return CheckedMonoRunner(model, hf_config, context.widths)
    return MonoRunner(model, hf_config, context.widths)


def config_disable_reasons(cfg: Any, hf_config: Any) -> list[str]:
    """Why AKLR's kernels cannot run the steps of a server of these arguments: sglang then refuses to start,
    telling this.
    """
    reasons = conflict_reasons(hf_config)
    if cfg.speculative_algorithm is not None and cfg.speculative_algorithm.upper() != "DSPARK":
        reasons.append(
            "AKLR's kernels of DeepSeek-V4.1's layers run decode steps and DSpark's verify steps"
            f" (--speculative-algorithm DSPARK), not those of {cfg.speculative_algorithm}"
        )
    return reasons


def _layer_disable_reasons(layer: Any) -> list[str]:
    """Why a layer, the target's or the draft model's, is not as its kernel reads it."""
    attn, moe = layer.self_attn, layer.mlp
    down = [attn.wqkv_a] if attn.fuse_wqa_wkv else [attn.wq_a, attn.wkv]
    linears = [*down, attn.wq_b, attn.wo_b]
    if getattr(attn, "indexer", None) is not None:
        linears.append(attn.indexer.wq_b)
    checks = [
        (
            all(getattr(linear, "weight_scale_mx_e8m0", None) is not None for linear in linears)
            and not any(getattr(linear, "mxfp8_native_ready", False) for linear in linears),
            "its fp8 linears are not on sglang's aiter route",
        ),
        (
            len({_is_shuffled(linear) for linear in linears}) == 1,
            "some of its fp8 weights are in aiter's 16 x 16 tiles and others not",
        ),
        (attn.wo_a.weight.dtype == torch.bfloat16, "its wo_a is not bf16"),
        (
            getattr(moe.experts.w13_weight, "is_shuffled", False),
            "its experts are not in fp4 in aiter's layout",
        ),
        (moe.num_fused_shared_experts == 1, "its shared expert is not merged into the routed ones"),
    ]
    compressor = getattr(attn, "compressor", None)
    if compressor is not None and attn.compress_ratio == 2:
        checks.append((compressor.use_fused_gate, "its compressor keeps its two projections apart"))
    return [why for holds, why in checks if not holds]


def layers_disable_reasons(layers: list[Any]) -> list[str]:
    """Why sglang's layers, as it loaded them, are not what the kernels read: each reason once."""
    of_layers: dict[str, list[int]] = {}
    for index, layer in enumerate(layers):
        for why in _layer_disable_reasons(layer):
            of_layers.setdefault(why, []).append(index)
    return [
        (f"layer {of[0]}" if len(of) == 1 else f"{len(of)} layers, {of[0]} to {of[-1]}") + f": {why}"
        for why, of in of_layers.items()
    ]


def model_disable_reasons(model: Any, hf_config: Any, copies: dict) -> list[str]:
    """Why AKLR's kernels cannot run the steps of the model as sglang loaded it: sglang then refuses to
    start, telling this.
    """
    layers = list(model.model.layers)
    engrams = [layer.engram for layer in layers if layer.engram is not None]
    checks = [
        (
            all(each.embed.host_table is None and each.embed.peer is None for each in engrams),
            "its Engram tables are not on the GPUs, a part on each: --engram-config placement gpu, lookup"
            " all_reduce",
        ),
        (
            all(getattr(each.wkv, "weight_scale_mx_e8m0", None) is not None for each in engrams),
            "Engram's fp8 linears are not on sglang's aiter route",
        ),
        (not any(each.embed.mxfp4 for each in engrams), "its Engram tables are in fp4, not fp8"),
    ]
    return layers_disable_reasons(layers) + [why for holds, why in checks if not holds]


# the most a layer's kernel may be from sglang's own, which sums in another order
NUMERICS = Numerics(kind=NumericsKind.TOLERANCE, bounds={"layer.out.rel": 0.06})

SPEC = MonoSpec(
    name="aklr_deepseek_v41_flash",
    devices={"gfx950": DeviceLimits(widths=SERVED_ROWS, tp_sizes=TP_SIZES, resident_blocks=RESIDENT_BLOCKS)},
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"dsv4"}),
        server_args={
            "kv_cache_dtype": frozenset({"fp8_e4m3"}),
            "fp8_gemm_runner_backend": frozenset({"aiter"}),
            # aiter's MoE of all the experts, the shared one the last, in fp4 as the others
            "moe_runner_backend": frozenset({"auto", "aiter"}),
            "enforce_shared_experts_fusion": frozenset({True}),
            "init_expert_location": frozenset({"trivial"}),  # an expert is in the slot of its number
            # the window's KV in pages, not a ring a request
            "enable_encoder_swa_bounded_replay": frozenset({False}),
            "expert_distribution_recorder_mode": frozenset({None}),
        },
        hf_config=MODEL_CONFIG | {"model_type": "deepseek_v41"},
        env={
            "SGLANG_DSV4_FP4_EXPERTS": True,
            "SGLANG_DSV4_FP4_DEQUANT": False,
            "SGLANG_USE_AITER_MOE_GU_ITLV": True,
            "SGLANG_DSV4_KV_LAYOUT": "v4",
            "SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE": False,
            "SGLANG_HIP_DSV41_INDEX_K_PAGE8": False,
            "SGLANG_RAGGED_VERIFY_MODE": "static",
            "SGLANG_DSPARK_EMBED_IN_GRAPH": True,  # the draft's step is given tokens
            "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
        },
    ),
    numerics=NUMERICS,
    model_disable_reasons=model_disable_reasons,
    build=_build,
    api_version=1,  # sglang's MONOKERNEL_API_VERSION
    config_disable_reasons=config_disable_reasons,
    # what no kernel here reads: sglang then does not make it for a step it hands over
    unread_metadata=frozenset() if is_checking() else frozenset({StepMetadata.LOW_RATIO_DECODE_SCHEDULE}),
)
