# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3's mono kernel: sglang hands it the model's verify steps of up to 16 rows (SERVED_ROWS), and it
runs each as sglang's own forward does, part by part: the token embedding and the layers in turn, each
computed by AKLR's kernel for it, then the final norm, which is sglang's own, and the logits, by AKLR's
kernel of the output layer; sglang's logits processor makes the step's output of them. A step it took is
never left to sglang's own embedding, layers or output layer: where a kernel is missing or cannot run, the
server stops with an error that tells why, most when it starts. With the check switch on
(AKLR_PLUGIN_SGLANG_MONO_CHECK=1) the steps are run by check.py's CheckedMonoRunner instead.
"""

from typing import Any, cast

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
)
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool

from aklr.core.operator import DistOperator, Tensor
from aklr.plugins.sglang.monokernels import conflict_reasons
from aklr.plugins.sglang.monokernels.choose import choose_kernels, evaluated_sizes, is_checking
from aklr.plugins.sglang.monokernels.glm53.embed.operator import Glm53Embed
from aklr.plugins.sglang.monokernels.glm53.head.operator import Glm53Head
from aklr.plugins.sglang.monokernels.glm53.layers.operator import (
    Glm53DenseIndexLayer,
    Glm53MoeIndexLayer,
    Glm53MoeLayer,
)
from aklr.plugins.sglang.monokernels.glm53.layers.reference import INDEX_TOPK

# ---- Constants ----

# A step's rows sglang is told to hand over: up to the most that every layer's kernel takes (16: four requests
# of a verify step's four rows). Any other step sglang runs itself, and its log tells which.
SERVED_ROWS = tuple(range(1, 17))
TP_SIZES = (8,)
# the workgroups of a layer kernel's launch, one a compute unit of an MI355X: each waits for the others, so
# all must run at once
RESIDENT_BLOCKS = 256
# the operator of each kind of layer, sglang.glm53_<kind>@1, by the kind's name; all three are in layers/
LAYER_OPERATORS: dict[str, type[DistOperator]] = {
    "dense_index_layer": Glm53DenseIndexLayer,
    "moe_index_layer": Glm53MoeIndexLayer,
    "moe_layer": Glm53MoeLayer,
}
ROTARY_TABLES = ("cos_cache", "sin_cache", "index_cos", "index_sin")  # the rotary tables, a position a row
STAND_IN_SIZE = 1024  # a stand-in's size where no kernel was evaluated at one: no less than a step's rows
# What sglang sizes by its server, the layers' kernels read by address. Their limits on it:
MAX_KV_CACHE_BYTES = 2**31  # a layer's KV cache: an entry is read at an offset of bytes, a signed 32-bit one
MAX_INDEX_KEYS = 1 << 21  # the keys a page table lists, 64 a page: the room for a row's scores (entry.py)


# ---- The inputs of a layer's kernel: draft.py prepares its layer's with these too ----


def layer_kind(layer: Any) -> str:
    """Which kind of layer one of sglang's is: a name of LAYER_OPERATORS."""
    if layer.self_attn.skip_topk:  # attends the top-k of the layer before, else its own
        assert layer.is_layer_sparse, "a dense layer that shares the top-k has no kind here"
        return "moe_layer"
    return "moe_index_layer" if layer.is_layer_sparse else "dense_index_layer"


def layer_weights(layer: Any, kind: str) -> dict[str, Any]:
    """The inputs of the kind's operator that are a layer's own: sglang's tensors, as it holds them."""
    attn, mlp = layer.self_attn, layer.mlp
    qkv_a, q_b, o = attn.fused_qkv_a_proj_with_mqa, attn.q_b_proj, attn.o_proj
    inputs = {
        "cos_cache": attn.rotary_emb.cos_cache,
        "sin_cache": attn.rotary_emb.sin_cache,
        "input_norm_weight": layer.input_layernorm.weight,
        "qkv_a_weight": qkv_a.weight,
        "qkv_a_scale": qkv_a.weight_scale_inv,
        "q_a_norm_weight": attn.q_a_layernorm.weight,
        "kv_a_norm_weight": attn.kv_a_layernorm.weight,
        "q_b_weight": q_b.weight,
        "q_b_scale": q_b.weight_scale_inv,
        "w_kc": attn.w_kc,
        "w_vc": attn.w_vc,
        "w_scale": attn.w_scale,
        "o_weight": o.weight,
        "o_scale": o.weight_scale_inv,
        "post_norm_weight": layer.post_attention_layernorm.weight,
    }
    if kind != "moe_layer":
        indexer = attn.indexer
        inputs |= {
            "wq_b_weight": indexer.wq_b.weight,
            "wq_b_scale": indexer.wq_b.weight_scale_inv,
            "wk_weight": indexer.wk.weight,
            "wk_scale": indexer.wk.weight_scale_inv,
            "weights_proj_weight": indexer.weights_proj.weight,
            "k_norm_weight": indexer.k_norm.weight,
            "k_norm_bias": indexer.k_norm.bias,
        }
    if kind == "dense_index_layer":
        from sglang.kernels.ops.attention.dsa.fp8_fused_writer_hip import prepare_aiter_rope_caches

        # the tables as sglang's index writer takes them (Indexer._aiter_fused_fp8_rope_caches): views
        rotary, table = attn.indexer.rotary_emb, inputs["cos_cache"]
        inputs["index_cos"], inputs["index_sin"] = prepare_aiter_rope_caches(
            rotary.cos_cache, rotary.sin_cache, device=table.device, dtype=table.dtype
        )
        inputs |= {
            "gate_up_weight": mlp.gate_up_proj.weight,
            "gate_up_scale": mlp.gate_up_proj.weight_scale_inv,
            "down_weight": mlp.down_proj.weight,
            "down_scale": mlp.down_proj.weight_scale_inv,
        }
    else:
        inputs |= {
            "router_weight": mlp.gate.weight,
            "correction_bias": mlp.gate.e_score_correction_bias,
            "w13_weight": mlp.experts.w13_weight,
            "w13_scale": mlp.experts.w13_weight_scale_inv,
            "w2_weight": mlp.experts.w2_weight,
            "w2_scale": mlp.experts.w2_weight_scale_inv,
        }
    return inputs


def stand_in_calls(
    operator: type[DistOperator], widths: tuple[int, ...], own: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Calls of the operator that stand for those of steps of the widths, on a layer's own inputs, as
    choose_kernels takes them. sglang's caches are not there yet when a spec is built, and a kernel is
    picked by sizes of the caches and tables that are not the server's (evaluated_sizes). So the caches
    here are empty ones of those sizes, never sglang's, and the tables sglang's first rows. The rows are a
    request's first: row r at position r, in KV slot r, attending slots 0 to r.
    """
    inputs = cast(dict[str, Tensor], operator.definition.inputs)  # none of a layer's is a scalar
    device = own["input_norm_weight"].device
    sizes = evaluated_sizes(operator, device)

    def shape(name: str, rows: int = 0) -> list[int]:
        return [(sizes | {"rows": rows}).get(axis.name, STAND_IN_SIZE) for axis in inputs[name].shape]

    def zeros(name: str, rows: int = 0) -> torch.Tensor:
        return torch.zeros(shape(name, rows), dtype=inputs[name].dtypes[0], device=device)

    caches = {name: zeros(name) for name in ("kv_cache", "index_k_cache") if name in inputs}
    calls = {}
    for rows in widths:
        row, slot = torch.arange(rows, device=device), torch.arange(INDEX_TOPK, device=device)
        call = {
            "hidden_states": zeros("hidden_states", rows),
            "positions": row,
            "out_cache_loc": row,
            "seq_lens": (row + 1).int(),
            "topk_indices": torch.where(slot <= row[:, None], slot, -1).int(),
            **{name: table[: shape(name)[0]] for name, table in own.items() if name in ROTARY_TABLES},
        }
        call = own | caches | call
        calls[f"{rows} rows"] = {name: call[name] if name in call else zeros(name, rows) for name in inputs}
    return calls


def kv_pool() -> Any:
    """sglang's KV pool of the model whose step is being run. The layers' kernels read and write its caches
    by address: an error where they are not what the kernels read.
    """
    pool = get_token_to_kv_pool()
    if type(pool) is not DSATokenToKVPool:
        raise RuntimeError(
            f"AKLR's kernels of GLM-5.3's layers read the caches of sglang's DSATokenToKVPool, and this"
            f" server's KV pool is a {type(pool).__name__}"
        )
    return pool


def index_inputs(forward_batch: Any) -> dict[str, Any]:
    """What a layer with an indexer reads of a step beside its own caches, every such layer's alike."""
    metadata = get_attn_backend().get_indexer_metadata(0, forward_batch)
    index = {"page_table": metadata.get_page_table_64(), "seq_lens": metadata.get_seqlens_expanded()}
    pages = index["page_table"].shape[1]
    if pages * 64 > MAX_INDEX_KEYS:
        raise RuntimeError(
            f"AKLR's kernels of GLM-5.3's indexer layers have room for the scores of {MAX_INDEX_KEYS} keys,"
            " and"
            f" this server's page table lists {pages * 64}: serve a shorter context"
        )
    return index


def layer_call(
    own: dict[str, Any],
    pool: Any,
    layer: int,
    index: dict[str, Any] | None,
    positions: Any,
    forward_batch: Any,
) -> dict[str, Any]:
    """A layer's call of its kernel in a step, on sglang's tensors of the step, but for the stream and a
    top-k it is given: own are its own inputs (weights), layer its number in the pool, and index what
    index_inputs gives, for a layer with an indexer.
    """
    call = own | {"kv_cache": pool.get_key_buffer(layer)}
    call |= {"positions": positions, "out_cache_loc": forward_batch.out_cache_loc}
    if call["kv_cache"].nbytes > MAX_KV_CACHE_BYTES:
        raise RuntimeError(
            "AKLR's kernels of GLM-5.3's layers read a layer's KV cache of up to"
            f" {MAX_KV_CACHE_BYTES / 2**30:g}"
            f" GiB, and this server's is {call['kv_cache'].nbytes / 2**30:.2f} GiB: serve fewer"
            " tokens (--max-total-tokens)"
        )
    if index is not None:
        call |= index | {"index_k_cache": pool.get_index_k_with_scale_buffer(layer)}
    return call


# ---- A step ----


class MonoRunner:
    """What sglang runs a step it routes here with: the step of DeepseekV2ForCausalLM.forward and of the
    DeepseekV2Model.forward it calls, as sglang 1.0.0 has them (a test tells when they change), without
    the branches no server of this spec takes:
    - pipeline parallelism, two-batch overlap, context parallelism (a gather of the top-k), EAGLE3's
      hidden states, EPLB: not among SPEC.features, so sglang refuses to start with any;
    - a decode step, the recorder of the experts' distribution: sglang refuses to start without
      speculative decoding or with the recorder (config_disable_reasons);
    - an idle step: sglang routes decode and verify steps alone here;
    - llama_4_scaling and the allocator of the experts' GEMM outputs: not this model's.
    The asserts are of these.

    The embedding, each layer and the output layer are computed by the kernel picked for them when this is
    built: a kind of layer's on a stand-in call of its first layer, as its layers' calls are alike but for
    their weights. A layer's kernel takes the whole stream and gives it whole, the residual added, as
    sglang's own layers do not.

    sglang's forward ends in its logits processor, which computes the logits itself and has no parameter
    for logits computed already. So, as sgl-amd-mono does, the processor's _get_logits is replaced when
    this is built: in a step run here it gives the kernel's logits, in any other sglang's own. It is the
    one method of sglang's this changes.
    """

    def __init__(self, model: Any, widths: tuple[int, ...]) -> None:
        self._model = model
        backbone = model.model
        assert (backbone.start_layer, backbone.end_layer) == (0, len(backbone.layers))
        assert backbone.llama_4_scaling_config is None
        assert backbone.gemm_output_zero_allocator_size == 0
        self._embed_weight = backbone.embed_tokens.weight  # this rank's rows of it
        ids = {
            f"{rows} rows": torch.zeros(rows, dtype=torch.int64, device=self._embed_weight.device)
            for rows in widths
        }
        self._embed_kernel = choose_kernels(
            Glm53Embed, {name: self._embed_call(of) for name, of in ids.items()}
        )
        self._layer_kinds = [layer_kind(layer) for layer in backbone.layers]
        # each layer's own inputs of its kind's operator, and each kind's kernels, in the order the kinds
        # first come in: every rank's alike
        self._layer_weights = [
            layer_weights(layer, of) for layer, of in zip(backbone.layers, self._layer_kinds, strict=True)
        ]
        self._layer_kernels = {
            of: choose_kernels(
                LAYER_OPERATORS[of],
                stand_in_calls(LAYER_OPERATORS[of], widths, self._layer_weights[self._layer_kinds.index(of)]),
            )
            for of in dict.fromkeys(self._layer_kinds)
        }
        normed = {
            f"{rows} rows": torch.zeros(
                rows, self._embed_weight.shape[1], dtype=torch.bfloat16, device=self._embed_weight.device
            )
            for rows in widths
        }
        self._head_kernel = choose_kernels(
            Glm53Head, {name: self._head_call(of) for name, of in normed.items()}
        )
        # the step being run: the final norm's rows and the kernel's logits of them
        self._step_logits: tuple[Any, Any] | None = None
        processor = model.logits_processor
        self._sglang_get_logits = processor._get_logits
        processor._get_logits = self._get_logits

    def _embed_call(self, input_ids: torch.Tensor) -> dict[str, Any]:
        return {"input_ids": input_ids, "embed_weight": self._embed_weight}

    def _embed(self, input_ids: torch.Tensor) -> Any:
        call = self._embed_call(input_ids)
        return self._embed_kernel(**call)(**call)

    def _head_call(self, hidden_states: torch.Tensor) -> dict[str, Any]:
        return {"hidden_states": hidden_states, "lm_head_weight": self._model.lm_head.weight}

    def _get_logits(
        self, hidden_states: Any, lm_head: Any, logits_metadata: Any, *rest: Any, **named: Any
    ) -> Any:
        """In place of the logits processor's _get_logits: the kernel's logits of the final norm's rows in a
        step run here, sglang's own in any other.
        """
        if self._step_logits is None:
            return self._sglang_get_logits(hidden_states, lm_head, logits_metadata, *rest, **named)
        normed, logits = self._step_logits
        if hidden_states is not normed:
            raise RuntimeError(
                "AKLR's kernel of GLM-5.3's output layer computed the logits of a step's final norm, and"
                " sglang's logits processor asks for the logits of other hidden states in that step"
            )
        return logits

    def _processor_output(self, input_ids: torch.Tensor, hidden_states: Any, forward_batch: Any) -> Any:
        """A step's output, of the final norm's rows: the logits processor's, as the model's forward ends,
        its logits the kernel's (_get_logits).
        """
        processor = self._model.logits_processor
        # set after the model is loaded: either would have the processor leave _get_logits out, or ask it
        # for one rank's logits
        assert not processor.sharded_verify and not processor.defer_verify_gather
        call = self._head_call(hidden_states)
        self._step_logits = (hidden_states, self._head_kernel(**call)(**call))
        try:
            return processor(input_ids, hidden_states, self._model.lm_head, forward_batch, None)
        finally:
            self._step_logits = None

    def _layer_calls(self, positions: torch.Tensor, forward_batch: Any) -> list[dict[str, Any]]:
        """Each layer's call of its kernel in a step, but for the stream and the top-k, which the layers
        before it give.
        """
        pool, index = kv_pool(), index_inputs(forward_batch)
        return [
            layer_call(
                self._layer_weights[layer],
                pool,
                layer,
                None if of == "moe_layer" else index,
                positions,
                forward_batch,
            )
            for layer, of in enumerate(self._layer_kinds)
        ]

    def _run_layers(self, positions: torch.Tensor, hidden_states: Any, forward_batch: Any) -> Any:
        """The layers' kernels in turn, each on the whole stream the one before gave; a layer without an
        indexer attends the top-k of the last layer with one. The last one's stream is whole, the residual
        added, and is left for the final norm as written: sglang's own last layer leaves the two apart, for
        the final norm to add.
        """
        topk_indices = None
        for of, call in zip(self._layer_kinds, self._layer_calls(positions, forward_batch), strict=True):
            call["hidden_states"] = hidden_states
            if of == "moe_layer":
                call["topk_indices"] = topk_indices
                hidden_states = self._layer_kernels[of](**call)(**call)
            else:
                hidden_states, topk_indices = self._layer_kernels[of](**call)(**call)
        return residual_batch.set_written(hidden_states, forward_batch)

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
        model = self._model
        assert plan.key.forward_mode == "target_verify"
        assert pp_proxy_tensors is None and not forward_batch.can_run_tbo
        assert not model.capture_aux_hidden_states
        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            hidden_states = self._embed(input_ids) if input_embeds is None else input_embeds
            hidden_states = self._run_layers(positions, hidden_states, forward_batch)
            hidden_states = residual_batch.final_norm(hidden_states, forward_batch, model.model.norm)
        return self._processor_output(input_ids, hidden_states, forward_batch)


# ---- What sglang reads when a server starts ----


def _build(model: Any, hf_config: Any, context: BuildContext) -> MonoRunner:
    if is_checking():
        from aklr.plugins.sglang.monokernels.glm53.check import CheckedMonoRunner  # it imports this module

        return CheckedMonoRunner(model, context.widths)
    return MonoRunner(model, context.widths)


def config_disable_reasons(cfg: Any, hf_config: Any) -> list[str]:
    """Why AKLR's kernels cannot run the steps of a server of these arguments: sglang then refuses to start,
    telling this.
    """
    reasons = conflict_reasons(hf_config)
    if cfg.speculative_algorithm is None:
        reasons.append(
            "AKLR's kernels of GLM-5.3's layers run verify steps alone, the steps they were compared with"
            " sglang's layers in, and a server without speculative decoding (--speculative-algorithm)"
            " has none"
        )
    if cfg.expert_distribution_recorder_mode is not None:
        reasons.append(
            "--expert-distribution-recorder-mode: AKLR's kernels of GLM-5.3's layers do not tell the"
            " recorder which experts a token is routed to"
        )
    return reasons


def output_layer_disable_reasons(model: Any) -> list[str]:
    """Why the kernel of the output layer cannot compute the logits of the model as sglang loaded it, the
    target or its draft model. The kernel gives what the logits processor's _get_logits does where it
    multiplies by the LM head in bf16, gathers the ranks' logits over the TP group and widens them to fp32,
    and nothing else.
    """
    processor = model.logits_processor
    reasons = []
    gathers = processor.do_tensor_parallel_all_gather and not processor.do_tensor_parallel_all_gather_dp_attn
    if not gathers or processor.use_attn_tp_group:
        reasons.append(
            "AKLR's kernel of GLM-5.3's output layer gathers the logits over the TP group, as sglang's logits"
            " processor does without DP attention or a DP LM head"
        )
    if processor.use_fp32_lm_head or processor.use_fp32_lm_head_output:
        reasons.append("AKLR's kernel of GLM-5.3's output layer multiplies by the LM head in bf16, not fp32")
    reasons += [
        f"AKLR's kernel of GLM-5.3's output layer does not apply the logits processor's {name}"
        for name in ("logit_scale", "final_logit_softcapping")
        if getattr(processor, name)
    ]
    return reasons


def model_disable_reasons(model: Any, hf_config: Any, copies: dict) -> list[str]:
    """Why AKLR's kernels cannot run the steps of the model as sglang loaded it: sglang then refuses to
    start, telling this.
    """
    return output_layer_disable_reasons(model)


# the most a kernel may be from sglang's own, which sums in another order; the worst layer served was 0.18
NUMERICS = Numerics(kind=NumericsKind.TOLERANCE, bounds={"layer.out.rel": 0.25, "head.logits.rel": 0.01})

SPEC = MonoSpec(
    name="aklr_glm53",
    devices={"gfx950": DeviceLimits(widths=SERVED_ROWS, tp_sizes=TP_SIZES, resident_blocks=RESIDENT_BLOCKS)},
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(),
    numerics=NUMERICS,
    model_disable_reasons=model_disable_reasons,
    build=_build,
    api_version=1,  # sglang's MONOKERNEL_API_VERSION
    config_disable_reasons=config_disable_reasons,
)
