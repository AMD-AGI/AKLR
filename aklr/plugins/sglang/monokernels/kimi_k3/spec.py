# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's mono kernel: sglang hands it the model's DSpark verify steps of one request, 8 rows
(SERVED_ROWS), and it runs each as sglang's own forward does. The token embedding, the dense layer 0, the
final read and the logits processor are sglang's own. Each other layer is two blocks, each computed by
AKLR's kernel for it: the layer's attention (kda or mla), from the stream entering the layer to the input
of its o_proj, then moe, from there to the stream the layer leaves. A step it took is never left to
sglang's own MoE layers: where a kernel is missing or cannot run, the server stops with an error that
tells why, most when it starts. With the check switch on (AKLR_PLUGIN_SGLANG_MONO_CHECK=1) the steps are
run by check.py's CheckedMonoRunner instead.
"""

from typing import Any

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
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.attention.linear.utils import select_verify_intermediate_state_indices
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList, AuxHiddenStatePacker
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.quantization import mxfp4
from sglang.srt.managers.mm_utils import prepare_mm_inputs
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention, KimiK3MLAAttention, KimiK3MoE
from sglang.srt.multimodal.modality import Modality
from sglang.srt.utils.common import BumpAllocator

from aklr.core.operator import Operator
from aklr.plugins.sglang.monokernels import conflict_reasons
from aklr.plugins.sglang.monokernels.choose import choose_kernels, is_checking
from aklr.plugins.sglang.monokernels.kimi_k3.kda.operator import KimiK3Kda
from aklr.plugins.sglang.monokernels.kimi_k3.mla.operator import KimiK3Mla
from aklr.plugins.sglang.monokernels.kimi_k3.moe.operator import KimiK3Moe

# ---- Constants ----

# the rows of a step sglang is told to hand over: a DSpark verify step of one request
# (--speculative-dspark-block-size 7 and the token before them)
VERIFY_TOKENS = 8
SERVED_ROWS = (VERIFY_TOKENS,)
TP_SIZES = (8,)
# the workgroups of moe's launch, one a compute unit of an MI355X: each waits for the others, so all must
# run at once
RESIDENT_BLOCKS = 256
# the operator of a layer's attention block, by the kind of its attention: it gives core, the input of o_proj
ATTENTION_OPERATORS: dict[str, type[Operator]] = {"kda": KimiK3Kda, "mla": KimiK3Mla}
# the rows of a slot's ReplaySSM ring in a call that stands for a step's: two verify steps' tokens
STAND_IN_RING = 2 * VERIFY_TOKENS
# what moe's definition fixes of the model that no tensor's shape tells, by its name in the text config
MOE_CONFIG = {
    "hidden_act": "situ",
    "activation_situ_beta": 4.0,
    "activation_situ_linear_beta": 25.0,
    "rms_norm_eps": 1e-5,
    "num_experts_per_token": 16,
    "moe_router_activation_func": "sigmoid",
    "moe_renormalize": True,
    "routed_scaling_factor": 1.0,
    "num_expert_group": 1,
    "topk_group": 1,
    "latent_moe_use_norm": True,
}


# ---- The layers, and the inputs of the blocks ----


def backbone_of(model: Any) -> Any:
    """sglang's KimiK3LinearModel of the model: the embedding, the layers and the final read."""
    return model.language_model.model


def moe_layers(backbone: Any) -> dict[int, Any]:
    """The backbone's layers with a MoE, by their numbers: each is an attention block and moe."""
    return {index: layer for index, layer in enumerate(backbone.layers) if isinstance(layer.mlp, KimiK3MoE)}


def attention_kind(layer: Any) -> str | None:
    """Which kind of attention one of sglang's layers has: kda or mla, or None for any other."""
    if isinstance(layer.self_attn, KimiK3DeltaAttention):
        return "kda"
    return "mla" if isinstance(layer.self_attn, KimiK3MLAAttention) else None


def moe_kind(layer: Any) -> tuple[int, bool]:
    """(the bank's rows that are set where the layer's MLP side reads it, whether the layer started a block
    of the bank's): a layer's call of moe is of this kind in every step.
    """
    return layer.prev_valid_blocks + int(layer.is_block_write_layer), layer.is_block_write_layer


def bank_rows(backbone: Any) -> int:
    """The rows of a token's bank, as sglang's forward opens it: one a block of layers."""
    return -(-backbone.end_layer // backbone.config.attn_res_block_size)


def moe_weights(layer: Any) -> dict[str, Any]:
    """moe's inputs that are a layer's own: sglang's tensors, as it holds them."""
    moe = layer.mlp
    experts, shared = moe.experts, moe.shared_experts
    return {
        "o_weight": layer.self_attn.o_proj.weight,
        "res_proj_weight": layer.mlp_res_proj.weight,
        "res_norm_weight": layer.mlp_res_norm.weight,
        "post_norm_weight": layer.post_attention_layernorm.weight,
        "router_weight": moe.gate.weight,
        "correction_bias": moe.gate.e_score_correction_bias,
        "latent_down_weight": moe.routed_expert_down_proj.weight,
        "shared_gate_up_weight": shared.gate_up_proj.weight,
        "shared_down_weight": shared.down_proj.weight,
        "w13_weight": experts.w13_weight,
        "w13_scale": experts.w13_weight_scale,
        "w2_weight": experts.w2_weight,
        "w2_scale": experts.w2_weight_scale,
        "latent_norm_weight": moe.routed_expert_norm.weight,
        "latent_up_weight": moe.routed_expert_up_proj.weight,
    }


def moe_call(
    own: dict[str, Any], core: Any, prefix: Any, bank: torch.Tensor, n_blocks: int
) -> dict[str, Any]:
    """A call of moe: own are a layer's own inputs (moe_weights), the rest what a step gives."""
    call = own | {"core": core, "prefix": prefix, "bank": bank, "n_blocks": n_blocks}
    return {name: call[name] for name in KimiK3Moe.definition.inputs}


def moe_kind_name(rows: int, n_blocks: int, new_block: bool) -> str:
    """What a kind of moe's calls is told by."""
    return f"{rows} rows, {n_blocks} of the bank's rows set" + (
        ", a block's first layer" if new_block else ""
    )


def moe_stand_in_calls(
    widths: tuple[int, ...], kinds: dict[tuple[int, bool], dict[str, Any]], rows_of_bank: int
) -> dict[str, dict[str, Any]]:
    """Calls of moe that stand for those of steps of the widths, as choose_kernels takes them: one for each
    kind of layer, on the own inputs of the kind's first layer (kinds). The attention's output, the stream
    and the bank are zeros of a step's shapes.
    """
    calls = {}
    for rows in widths:
        for (n_blocks, new_block), own in kinds.items():
            zeros = own["o_weight"].new_zeros  # of the stream's dtype, on the rank's device
            d_model, o_cols = own["o_weight"].shape
            calls[moe_kind_name(rows, n_blocks, new_block)] = moe_call(
                own,
                zeros(rows, o_cols),
                None if new_block else zeros(rows, d_model),
                zeros(rows, rows_of_bank, d_model),
                n_blocks,
            )
    return calls


# ---- The inputs of the attention blocks, kda and mla ----


def attention_weights(layer: Any) -> dict[str, Any]:
    """A layer's own inputs of its attention block: sglang's tensors, as it holds them."""
    attn = layer.self_attn
    own = {
        "res_proj_weight": layer.self_attention_res_proj.weight,
        "res_norm_weight": layer.self_attention_res_norm.weight,
        "in_norm_weight": layer.input_layernorm.weight,
    }
    if attention_kind(layer) == "kda":
        return own | {
            "in_proj_weight": attn._qkvgbfa_layer.weight,
            "fb_weight": attn._bfa_f_b_w,
            "conv_weight": attn.attn.conv_weights,
            "a_log": attn.A_log,
            "dt_bias": attn.dt_bias,
            "o_norm_weight": attn.o_norm.weight,
        }
    return own | {
        "qkv_a_weight": attn.fused_qkv_a_proj_with_mqa.weight,
        "q_a_norm_weight": attn.q_a_layernorm.weight,
        "kv_a_norm_weight": attn.kv_a_layernorm.weight,
        "q_b_weight": attn.q_b_proj.weight,
        "w_kc": attn.w_kc,
        "w_vc": attn.w_vc,
        "g_weight": attn.g_proj.weight,
    }


def kda_state(layer: Any, forward_batch: Any, requests: int) -> dict[str, Any]:
    """kda's inputs that are the KDA state of a step: the layer's pools and the requests' slots of them and
    lines of the verify steps' windows, as sglang's KDA backend takes them in a verify step
    (KDAAttnBackend._forward_target_verify). The asserts are of what kda computes: chains of draft tokens
    of one length, whose records go to the rings of the requests' slots, with no state kept of each token.
    """
    backend = get_attn_backend().linear_attn_backend
    metadata = backend.forward_metadata
    cache = backend.state_layer_cache(layer.self_attn.attn.layer_id)
    tree = (metadata.retrieve_next_token, metadata.retrieve_next_sibling, metadata.retrieve_parent_token)
    assert tree == (None, None, None) and forward_batch.ragged_verify_layout is None
    assert getattr(cache, "intermediate_ssm", None) is None
    assert backend.state_pool is None or not backend.state_pool.replayssm_request_ring
    slots = metadata.mamba_cache_indices
    lines = select_verify_intermediate_state_indices(
        backend.verify_intermediate_state_indices,
        forward_batch.req_pool_indices,
        lambda: slots[: metadata.query_start_loc.shape[0] - 1] >= 0,
        backend.req_to_token_pool.size,
    )
    return {
        "conv_state": cache.conv[0],
        "cache_indices": slots[:requests],
        "conv_window": cache.intermediate_conv_window[0],
        "window_indices": lines[:requests],
        "ssm_state": cache.temporal,
        "ring_k": cache.replayssm_rawk,
        "ring_v": cache.replayssm_rawv,
        "ring_g": cache.replayssm_g,
        "ring_beta": cache.replayssm_beta,
    }


def kda_stand_in_state(own: dict[str, Any], requests: int) -> dict[str, Any]:
    """The KDA state of a call that stands for a step's (kda_state): pools of a slot and a line a request
    and a spare, of the sizes the layer's weights (own) tell, all zeros, request r on slot and line r.
    """
    (conv_dim, taps), (d_proj, d_head) = own["conv_weight"].shape, own["fb_weight"].shape
    heads, slots = d_proj // d_head, requests + 1
    device = own["conv_weight"].device

    def zeros(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=device)

    ring = (slots, heads, STAND_IN_RING, d_head)
    indices = torch.arange(requests, dtype=torch.int32, device=device)
    return {
        "conv_state": zeros(slots, taps - 1, conv_dim),
        "cache_indices": indices,
        "conv_window": zeros(slots, VERIFY_TOKENS, taps - 1, conv_dim),
        "window_indices": indices.clone(),
        "ssm_state": zeros(slots, heads, d_head, d_head, dtype=torch.float32),
        "ring_k": zeros(*ring),
        "ring_v": zeros(*ring),
        "ring_g": zeros(*ring, dtype=torch.float32),
        "ring_beta": zeros(*ring[:3], dtype=torch.float32),
    }


def mla_state(layer: Any, forward_batch: Any) -> dict[str, Any]:
    """mla's inputs that are the KV state of a step: the layer's KV cache, as the pool of the model's full
    attention layers holds it, the entries the step's tokens are written to, and the requests' entries, as
    sglang's aiter backend listed them for the step (AiterAttnBackend.init_forward_metadata).
    """
    backend = get_attn_backend().full_attn_backend
    metadata, pool = backend.forward_metadata, backend.token_to_kv_pool
    full = pool.full_kv_pool
    held = pool.full_attention_layer_id_mapping[layer.self_attn.attn_mqa.layer_id] - full.start_layer
    return {
        "kv_cache": full.kv_buffer[held],
        "out_cache_loc": forward_batch.out_cache_loc,
        "kv_indptr": metadata.kv_indptr,
        "kv_indices": metadata.kv_indices,
    }


def mla_stand_in_state(own: dict[str, Any], rows: int) -> dict[str, Any]:
    """The KV state of a call that stands for a step's (mla_state): a KV cache of sglang's padding entry,
    the tokens' and a spare, zeros, of the entry the layer's weights (own) tell, and one request that holds
    its tokens' entries alone, those after the padding one.
    """
    device = own["qkv_a_weight"].device
    d_kv = own["qkv_a_weight"].shape[0] - own["q_a_norm_weight"].shape[0]
    entries = torch.arange(1, rows + 1, dtype=torch.int32, device=device)
    return {
        "kv_cache": torch.zeros(rows + 2, 1, d_kv, dtype=torch.uint8, device=device),
        "out_cache_loc": entries.long(),
        "kv_indptr": torch.tensor([0, rows], dtype=torch.int32, device=device),
        "kv_indices": entries,
    }


def attention_call(
    attention: str,
    own: dict[str, Any],
    prefix: torch.Tensor,
    bank: torch.Tensor,
    n_blocks: int,
    state: dict[str, Any],
) -> dict[str, Any]:
    """A call of the block of an attention, kda or mla: own are a layer's own inputs (attention_weights),
    state the step's state of the attention (kda_state, mla_state), prefix the stream entering the layer,
    whole, and bank the bank with n_blocks rows set, which the attention-side read takes.
    """
    call = own | state | {"prefix": prefix, "bank": bank, "n_blocks": n_blocks}
    return {name: call[name] for name in ATTENTION_OPERATORS[attention].definition.inputs}


def attention_kind_name(rows: int, n_blocks: int) -> str:
    """What a kind of an attention block's calls is told by."""
    return f"{rows} rows, {n_blocks} of the bank's rows read"


def attention_stand_in_calls(
    attention: str, widths: tuple[int, ...], kinds: dict[int, dict[str, Any]], rows_of_bank: int
) -> dict[str, dict[str, Any]]:
    """Calls of the block of an attention, kda or mla, that stand for those of steps of the widths, as
    choose_kernels takes them: one for each kind of layer, the bank's rows its read takes, on the own
    inputs of the kind's first layer (kinds). The stream and the bank are zeros of a step's shapes.
    """
    calls = {}
    for rows in widths:
        for n_blocks, own in kinds.items():
            zeros = own["in_norm_weight"].new_zeros  # of the stream's dtype, on the rank's device
            d_model = own["in_norm_weight"].shape[0]
            prefix, bank = zeros(rows, d_model), zeros(rows, rows_of_bank, d_model)
            if attention == "kda":
                state = kda_stand_in_state(own, rows // VERIFY_TOKENS)
            else:
                state = mla_stand_in_state(own, rows)
            calls[attention_kind_name(rows, n_blocks)] = attention_call(
                attention, own, prefix, bank, n_blocks, state
            )
    return calls


# ---- A step ----


class MonoRunner:
    """What sglang runs a step it routes here with: the step of KimiK3ForConditionalGeneration.forward and
    of what it calls in turn (general_mm_embed_routine, KimiK3LinearForCausalLM.forward,
    KimiK3LinearModel.forward and KimiK3DecoderLayer.forward), as sglang 1.0.0 has them, without the
    branches no server of this spec takes:
    - pipeline parallelism (a stream or a bank from the rank before, or for the rank after), DP attention,
      context parallelism, expert parallelism, two-batch overlap: not among SPEC.features, so sglang
      refuses to start with any;
    - a decode step, a step with images, an idle step: sglang routes the verify steps of SERVED_ROWS alone
      here (config_disable_reasons), and images are embedded in extend steps;
    - MegaMoE, a MoE that leaves the stream to its boundary, KDA's weights spread over the ranks (DWDP):
      SPEC.requires and model_disable_reasons refuse them;
    - a layer's output captured at the next layer's input: that is of a model without the bank.
    The asserts are of these.

    A block is computed by the kernel picked for it when this is built: a kind of layer's on a stand-in
    call of its first layer, as its layers' calls are alike but for their weights. kda and mla compute the
    layer's attention-side read of the bank themselves, and moe gives the stream the layer leaves whole.
    The bank's rows are written and counted by sglang's own bank alone.
    """

    def __init__(self, model: Any, widths: tuple[int, ...]) -> None:
        self._model = model
        backbone = self._backbone = backbone_of(model)
        assert (backbone.start_layer, backbone.end_layer) == (0, len(backbone.layers))
        assert backbone.pp_group.world_size == 1
        assert backbone.attn_bank is not None and backbone.kda_dwdp is None
        layers = moe_layers(backbone)
        assert all(layer._ffn_writes_stream and not layer.mlp._use_mega_moe for layer in layers.values())
        # each MoE layer's own inputs of moe and its kind, and the kinds' kernels
        self._moe_weights = {index: moe_weights(layer) for index, layer in layers.items()}
        self._moe_kinds = {index: moe_kind(layer) for index, layer in layers.items()}
        self._moe_kernels = choose_kernels(KimiK3Moe, self._moe_stand_ins(widths))
        # each MoE layer's own inputs of its attention block, and the kernels of each attention's block
        self._attention_weights = {index: attention_weights(layer) for index, layer in layers.items()}
        self._attention_kernels = {
            attention: choose_kernels(operator, self._attention_stand_ins(attention, widths))
            for attention, operator in ATTENTION_OPERATORS.items()
        }

    def _moe_stand_ins(self, widths: tuple[int, ...]) -> dict[str, dict[str, Any]]:
        """The calls of moe that stand for those of steps of the widths (moe_stand_in_calls), the kinds in
        the order their first layers come in: every rank's alike.
        """
        kinds: dict[tuple[int, bool], dict[str, Any]] = {}
        for index, kind in self._moe_kinds.items():
            kinds.setdefault(kind, self._moe_weights[index])
        return moe_stand_in_calls(widths, kinds, bank_rows(self._backbone))

    def _attention_stand_ins(self, attention: str, widths: tuple[int, ...]) -> dict[str, dict[str, Any]]:
        """The calls of the block of an attention, kda or mla, that stand for those of steps of the widths
        (attention_stand_in_calls), the kinds in the order their first layers come in: every rank's alike.
        """
        kinds: dict[int, dict[str, Any]] = {}
        for index, own in self._attention_weights.items():
            layer = self._backbone.layers[index]
            if attention_kind(layer) == attention:
                kinds.setdefault(layer.prev_valid_blocks, own)
        return attention_stand_in_calls(attention, widths, kinds, bank_rows(self._backbone))

    @torch.no_grad()
    def forward(
        self,
        plan: Plan,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        get_embedding: bool = False,
        pp_proxy_tensors: Any = None,
    ) -> Any:
        """As the model's forward, whose parameters these are after plan, and the general_mm_embed_routine
        it calls: sglang's own embedding of the tokens (prepare_mm_inputs), then the language model.
        """
        model, key = self._model, plan.key
        assert (key.forward_mode, key.batch_size, key.tokens_per_request) == (
            "target_verify",
            1,
            VERIFY_TOKENS,
        )
        assert pp_proxy_tensors is None
        input_embeds = prepare_mm_inputs(
            input_ids,
            forward_batch,
            model.language_model,
            {"positions": positions, "pp_proxy_tensors": pp_proxy_tensors},
            None,  # multimodal_model
            {Modality.IMAGE: model.get_image_feature},
        )
        with torch.profiler.record_function("sglang.vlm.language_model_prefill"):
            return self._run_language_model(
                None,
                positions=positions,
                forward_batch=forward_batch,
                input_embeds=input_embeds,
            )

    def _run_language_model(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        forward_batch: Any,
        input_embeds: torch.Tensor | None = None,
    ) -> Any:
        """As KimiK3LinearForCausalLM.forward: the backbone, then sglang's logits processor."""
        language_model = self._model.language_model
        hidden_states = self._run_backbone(input_ids, positions, forward_batch, input_embeds)
        aux_hidden_states = None
        if language_model.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states
        return language_model.logits_processor(
            input_ids, hidden_states, language_model.lm_head, forward_batch, aux_hidden_states
        )

    def _run_backbone(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        forward_batch: Any,
        input_embeds: torch.Tensor | None,
    ) -> Any:
        """As KimiK3LinearModel.forward: the stream and the bank started, the layers in turn, the hidden
        states DSpark's draft model reads captured after their layers, then sglang's final read.
        """
        backbone = self._backbone
        hidden_states = backbone.embed_tokens(input_ids) if input_embeds is None else input_embeds
        residual_batch.start(forward_batch)
        zero_allocator = BumpAllocator(
            buffer_size=2 * len(backbone.layers), dtype=torch.float32, device=hidden_states.device
        )
        backbone.attn_bank.open(hidden_states, bank_rows(backbone), None)
        packs_aux = backbone.packs_aux_hidden_states
        aux_hidden_states = (
            AuxHiddenStatePacker.for_batch(forward_batch, len(backbone.dspark_layers_to_capture))
            if packs_aux
            else AuxHiddenStateList()
        )
        captures = backbone.dspark_layers_to_capture or ()
        recorder = get_global_expert_distribution_recorder()
        for index in range(len(backbone.layers)):
            with recorder.with_current_layer(index):
                hidden_states = self._run_layer(
                    index, positions, hidden_states, forward_batch, zero_allocator
                )
            if index in captures:
                aux_hidden_states.append(backbone._dspark_capture_stream(index, hidden_states, forward_batch))
        hidden_states = residual_batch.final_norm(
            hidden_states, forward_batch, backbone._final_read, capture=None, skip_empty=True
        )
        backbone.attn_bank.close()
        if packs_aux:
            return hidden_states, aux_hidden_states.finalize()
        if backbone.dspark_layers_to_capture is not None:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _run_layer(
        self,
        index: int,
        positions: torch.Tensor,
        hidden_states: Any,
        forward_batch: Any,
        zero_allocator: Any,
    ) -> Any:
        """As KimiK3DecoderLayer.forward: a layer without a MoE is sglang's own, whole. Of any other, the
        attention block gives core and moe the stream the layer leaves, which sglang is told is written.
        """
        if index not in self._moe_weights:
            return self._backbone.layers[index](
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                capture_gathered=None,
            )
        core = self._run_attention_block(index, hidden_states, forward_batch)
        call = self._moe_call(index, core, forward_batch)
        return residual_batch.set_written(self._moe_kernels(**call)(**call), forward_batch)

    def _run_attention_block(self, index: int, hidden_states: Any, forward_batch: Any) -> Any:
        """A layer's attention block in a step, by the kernel of its attention's operator: core, the input
        of the layer's o_proj. The stream entering the layer is made whole and told written by sglang's
        residual_batch.fold. A block's first layer, which is never an MLA one, then banks it by sglang's
        own AttnResidual.write: after the read, as sglang's attention-side read does.
        """
        layer = self._backbone.layers[index]
        attention = attention_kind(layer)
        bank = self._backbone.attn_bank.require()
        assert bank.num_valid_blocks == layer.prev_valid_blocks, (index, bank.num_valid_blocks)
        assert attention == "kda" or (attention == "mla" and not layer.is_block_write_layer), index
        prefix = residual_batch.fold(hidden_states, forward_batch)
        call = self._attention_call(index, prefix, forward_batch)
        core = self._attention_kernels[attention](**call)(**call)
        if layer.is_block_write_layer:
            bank.write(prefix)
        return core

    def _attention_call(self, index: int, prefix: torch.Tensor, forward_batch: Any) -> dict[str, Any]:
        """A layer's call of its attention block in a step: prefix, the bank's rows the layers before set,
        and the attention's state of the step. No read of the bank waits in it for the layer.
        """
        layer = self._backbone.layers[index]
        bank = self._backbone.attn_bank.require()
        assert bank.staged is None, index
        kda = attention_kind(layer) == "kda"
        if kda:
            state = kda_state(layer, forward_batch, prefix.shape[0] // VERIFY_TOKENS)
        else:
            state = mla_state(layer, forward_batch)
        return attention_call(
            "kda" if kda else "mla",
            self._attention_weights[index],
            prefix,
            bank.block_residual,
            layer.prev_valid_blocks,
            state,
        )

    def _moe_call(self, index: int, core: Any, forward_batch: Any) -> dict[str, Any]:
        """A layer's call of moe in a step: core, and sglang's stream and bank as the layer's MLP side finds
        them: the stream written so far in this block of layers (not read where the layer started the
        block: the bank's last row is that stream), and the bank with its rows that are set.
        """
        n_blocks, new_block = self._moe_kinds[index]
        bank = self._backbone.attn_bank.require()
        assert bank.num_valid_blocks == n_blocks, (index, bank.num_valid_blocks, n_blocks)
        prefix = None if new_block else residual_batch.written_residual(forward_batch)
        return moe_call(self._moe_weights[index], core, prefix, bank.block_residual, n_blocks)


# ---- What sglang reads when a server starts ----


def _build(model: Any, hf_config: Any, context: BuildContext) -> MonoRunner:
    if is_checking():
        from aklr.plugins.sglang.monokernels.kimi_k3.check import CheckedMonoRunner  # it imports this module

        return CheckedMonoRunner(model, context.widths)
    return MonoRunner(model, context.widths)


def config_disable_reasons(cfg: Any, hf_config: Any) -> list[str]:
    """Why AKLR's kernels cannot run the steps of a server of these arguments: sglang then refuses to start,
    telling this.
    """
    reasons = conflict_reasons(hf_config)
    if (cfg.speculative_algorithm or "").upper() != "DSPARK":
        reasons.append(
            "AKLR's kernels of Kimi-K3 run DSpark's verify steps alone, the steps they are compared with"
            " sglang's layers in (--speculative-algorithm DSPARK)"
        )
    tokens = cfg.speculative_num_draft_tokens
    if tokens is not None and int(tokens) != VERIFY_TOKENS:
        reasons.append(
            f"AKLR's kernels of Kimi-K3 run a request's verify step of {VERIFY_TOKENS} rows"
            f" (--speculative-dspark-block-size {VERIFY_TOKENS - 1}), and this server's is of {tokens}"
        )
    if cfg.expert_distribution_recorder_mode is not None:
        reasons.append(
            "--expert-distribution-recorder-mode: AKLR's kernel of Kimi-K3's MoE does not tell the recorder"
            " which experts a token is routed to"
        )
    text = getattr(hf_config, "text_config", None) or hf_config
    found = {
        name: text.get(name) if isinstance(text, dict) else getattr(text, name, None) for name in MOE_CONFIG
    }
    reasons += [
        f"the model's {name} is {found[name]!r}, and AKLR's kernel of Kimi-K3's MoE computes {value!r}"
        for name, value in MOE_CONFIG.items()
        if found[name] != value
    ]
    if not mxfp4._aiter_situ_uses_a8w4():
        reasons.append(
            "AKLR's kernel of Kimi-K3's MoE computes the routed experts as aiter does with"
            " AITER_SITUV2_A8W4=1 (MXFP4 weights, gate and up interleaved, MXFP8 inputs), and this server's"
            " experts are not to run so"
        )
    return reasons


def layer_reasons(layer: Any) -> list[str]:
    """Why a MoE layer, as sglang loaded it, is not what its blocks compute of their inputs."""
    attn, moe = layer.self_attn, layer.mlp
    experts, o_proj = moe.experts, attn.o_proj
    method = experts.quant_method
    weights = (experts.w13_weight, experts.w2_weight)
    checks = [
        (attention_kind(layer) is not None, "its attention is neither KDA nor MLA"),
        (
            hasattr(attn, "forward_pre_o_proj") and getattr(attn, "use_output_gate", True),
            "its attention does not stop at the input of o_proj (forward_pre_o_proj, with MLA's output gate)",
        ),
        (
            not layer.all_reduce_fusion and not layer._sp_moe,
            "the sum of o_proj's outputs is fused with the all-reduce or kept on a rank's rows (SP-MoE)",
        ),
        (
            o_proj.weight.dtype == torch.bfloat16 and getattr(o_proj, "bias", None) is None,
            "o_proj is not a bf16 weight without a bias",
        ),
        (
            layer.use_attn_residuals and layer._ffn_writes_stream,
            "its MoE does not write the stream the layer leaves (the bank, and a latent MoE on every row)",
        ),
        (
            moe.use_latent_moe and moe.routed_expert_norm is not None and moe.shared_experts is not None,
            "its MoE is not a latent one with a norm and shared experts",
        ),
        (
            getattr(experts, "situ_gate_up_interleaved", False) is True
            and all(getattr(weight, "is_shuffled", False) is True for weight in weights),
            "its experts' weights are not laid out as aiter's A8W4 kernel reads them, gate and up"
            " interleaved (AITER_SITUV2_A8W4=1)",
        ),
        (
            not getattr(method, "hidden_pad", 0) and not getattr(method, "intermediate_pad", 0),
            "its experts' weights are padded (SGLANG_AITER_K3_OPT=1 leaves them at their sizes)",
        ),
    ]
    if attention_kind(layer) == "kda":
        checks.append(
            (
                _kda_in_projection_is_merged(attn),
                "its KDA in-projection is not one weight of the rows of q, k and v, of the output gate, of"
                " f_a and of b, in that order, as sglang merges them on gfx950"
                " (SGLANG_ROCM_K3_FUSE_KDA_INPROJ)",
            )
        )
    return [why for holds, why in checks if not holds]


def _kda_in_projection_is_merged(attn: Any) -> bool:
    """Whether sglang merged a KDA attention's in-projection into the one weight kda reads, its rows those
    of q, k and v, of the output gate, of f_a and of b, then padding (KimiK3DeltaAttention's
    _merge_kda_inproj_weights_hip).
    """
    if getattr(attn, "_qkvgbfa_layer", None) is None or getattr(attn, "_bfa_f_b_w", None) is None:
        return False
    d_proj, d_head = attn._bfa_f_b_w.shape
    return list(attn._qkvgbfa_sizes[:4]) == [3 * d_proj, d_proj, d_head, attn.A_log.numel()]


def model_disable_reasons(model: Any, hf_config: Any, copies: dict) -> list[str]:
    """Why AKLR's kernels cannot run the steps of the model as sglang loaded it: sglang then refuses to
    start, telling this.
    """
    backbone = backbone_of(model)
    layers = moe_layers(backbone)
    if backbone.attn_bank is None:
        return ["the model has no attention-residual bank (attn_res_block_size), which the blocks read"]
    if not layers:
        return ["the model has no layer with a MoE"]
    reasons = []
    if backbone.kda_dwdp is not None:
        reasons.append("KDA's weights are spread over the ranks (--kda-dwdp-size)")
    of_layers: dict[str, list[int]] = {}
    for index, layer in layers.items():
        for why in layer_reasons(layer):
            of_layers.setdefault(why, []).append(index)
    reasons += [
        (f"layer {of[0]}" if len(of) == 1 else f"{len(of)} layers, {of[0]} to {of[-1]}") + f": {why}"
        for why, of in of_layers.items()
    ]
    return reasons


# the most a block may be from sglang's own part: kda's core and what moe makes a layer add by their
# operators' criteria (45 dB, 25 dB); mla's core by the worst layer served, 0.23: sglang's queries are fp8
NUMERICS = Numerics(
    kind=NumericsKind.TOLERANCE,
    bounds={"kda.core.rel": 0.006, "mla.core.rel": 0.3, "moe.layer_out.rel": 0.06},
)

SPEC = MonoSpec(
    name="aklr_kimi_k3",
    devices={"gfx950": DeviceLimits(widths=SERVED_ROWS, tp_sizes=TP_SIZES, resident_blocks=RESIDENT_BLOCKS)},
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        server_args={
            # the experts each rank holds are every token's, in the checkpoint's order
            "moe_a2a_backend": frozenset({None, "none"}),
            "init_expert_location": frozenset({"trivial"}),
            "ep_dispatch_algorithm": frozenset({None}),
            # a verify step's KDA records go to the ReplaySSM rings, which kda writes
            "enable_linear_replayssm_spec": frozenset({True}),
        },
        env={
            "SGLANG_USE_AITER": True,  # the experts' weights are laid out for aiter
            "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
            "SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM": False,  # the stream is whole on every rank
        },
    ),
    numerics=NUMERICS,
    model_disable_reasons=model_disable_reasons,
    build=_build,
    api_version=1,  # sglang's MONOKERNEL_API_VERSION
    config_disable_reasons=config_disable_reasons,
)
