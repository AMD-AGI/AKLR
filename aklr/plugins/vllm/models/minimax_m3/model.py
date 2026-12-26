# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 as AKLR builds it on AMD GPUs: the text model vLLM registers, its MTP draft, its DSpark draft
and its VL model, the models inside them, their decoder layers and the VL model's vision tower. The VL model
builds its text model by the text architecture's name, so it builds AKLR's.

They are built as vLLM 0.35.0 builds them (vllm/models/minimax_m3/amd/model.py, amd/mtp.py,
common/dspark.py and common/vision_tower.py), but for the Gemma RMS norms (layers/gemma_rms_norm) and the
vision tower's projector and patch merger where a GPU holds them whole (layers/vision_mlp), which are AKLR's.
The rest is vLLM's: the attention, the MLP and MoE, the vision transformer, the forwards, the mono and
specialized decodes, and the loading of the weights. Where AKLR has kernels, its are the MoE layers' decode
steps on several GPUs (layers/moe_half), the fused MoE (layers/fused_moe), the sparse attention
(layers/sparse_attention, layers/nvfp4_attention) and the activation of the DSpark draft's MLP
(layers/dspark_swiglu_mxfp8).
"""

from functools import partial
from typing import Any

import torch
from torch import nn
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size, in_single_pp_stage
from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
    allreduce_gemma_rms_norm_mxfp8,
    fused_allreduce_gemma_rms_norm,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.models.qwen3_dflash import _resolve_layer_attention
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    WeightsMapper,
    get_fused_shared_expert_layers,
    init_vllm_registered_model,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
    pp_splits_layer_sharing,
    spec_decode_needs_target_embed,
)
from vllm.model_executor.models.vision import is_vit_use_data_parallel
from vllm.models.minimax_m3.amd.glue import M3Glue
from vllm.models.minimax_m3.amd.glue.carry import Mxfp8Carry
from vllm.models.minimax_m3.amd.indexer_msa import (
    MiniMaxM3IndexerMSAImpl,
    msa_indexer_cp_enabled,
    select_msa_indexer_impl_cls,
)
from vllm.models.minimax_m3.amd.indexer_nvfp4 import init_rocm_nvfp4_indexer_decode_cp
from vllm.models.minimax_m3.amd.model import (
    MiniMaxM3Attention,
    MiniMaxM3DecoderLayer,
    MiniMaxM3MLP,
    MiniMaxM3Model,
    MiniMaxM3MoE,
    MiniMaxM3SparseForCausalLM,
    MiniMaxM3SparseForConditionalGeneration,
    _can_fuse_input_norm_mxfp8,
    _is_moe_layer,
    _redirect_fused_shared_experts,
    _should_skip_index_topk,
    _sparse_attention_layer_ids,
    logger,
)
from vllm.models.minimax_m3.amd.mtp import (
    MiniMaxM3MTP,
    MiniMaxM3MultiTokenPredictor,
    MiniMaxM3MultiTokenPredictorLayer,
    _build_sparse_indexer_context,
    _SparseIndexerContext,
)
from vllm.models.minimax_m3.amd.ops import gemma_fused_add_rmsnorm_mxfp8
from vllm.models.minimax_m3.amd.ops.sparse_pa import ASM_PAGE_SIZE
from vllm.models.minimax_m3.common.dspark import (
    MiniMaxM3DSparkAttention,
    MiniMaxM3DSparkDecoderLayer,
    MiniMaxM3DSparkForCausalLM,
    MiniMaxM3DSparkModel,
)
from vllm.models.minimax_m3.common.sparse_attention import minimax_m3_use_aiter_sparse_pa
from vllm.models.minimax_m3.common.vision_tower import (
    MiniMaxVLMultiModalProjector,
    MiniMaxVLPatchMerger,
    MiniMaxVLVisionModel,
    MiniMaxVLVisionTransformer,
)
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import get_kv_quant_mode

from aklr.core.logger import logger as aklr_logger
from aklr.plugins.vllm.models import vllm_model
from aklr.plugins.vllm.models.minimax_m3.layers.dspark_swiglu_mxfp8.layer import AklrMiniMaxM3DSparkMLP
from aklr.plugins.vllm.models.minimax_m3.layers.fused_moe.layer import AklrMiniMaxM3MoE
from aklr.plugins.vllm.models.minimax_m3.layers.gemma_rms_norm.layer import (
    MiniMAXGemmaRMSNorm as AklrMiniMAXGemmaRMSNorm,
)
from aklr.plugins.vllm.models.minimax_m3.layers.moe_half.layer import AklrMiniMaxM3DecodeMoEHalf
from aklr.plugins.vllm.models.minimax_m3.layers.sparse_attention.layer import AklrMiniMaxM3SparseAttention
from aklr.plugins.vllm.models.minimax_m3.layers.vision_mlp.layer import (
    AklrMiniMaxVLMultiModalProjector,
    AklrMiniMaxVLPatchMerger,
)


class AklrMiniMaxM3DecoderLayer(MiniMaxM3DecoderLayer):  # type: ignore[misc]  # vLLM's class
    """A decoder layer: its attention, its MoE or dense MLP, and its two norms, AKLR's, as what follows the
    attention in a decode step on several GPUs is. The rest of its forward is vLLM's.
    """

    def __init__(
        self,
        config: Any,
        prefix: str,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        force_sparse_attn: bool = False,
        force_moe: bool = False,
        topk_indices_buffer: torch.Tensor | None = None,
        msa_indexer_impl_cls: type[MiniMaxM3IndexerMSAImpl] | None = None,
        sparse_bt_buffer: torch.Tensor | None = None,
        sparse_ctx_buffer: torch.Tensor | None = None,
        indexer_cp: bool = False,
    ) -> None:
        # vLLM's MiniMaxM3DecoderLayer.__init__, but for the class of the two norms
        super(MiniMaxM3DecoderLayer, self).__init__()
        self.hidden_size = config.hidden_size
        # DecoderLayers are created with `make_layers` which passes the prefix
        # with the layer's index.
        layer_id = int(prefix.split(sep=".")[-1])
        self.layer_id = layer_id

        is_sparse_attention_layer = force_sparse_attn or layer_id in _sparse_attention_layer_ids(config)

        if is_sparse_attention_layer:
            self.self_attn = AklrMiniMaxM3SparseAttention(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                cache_config=cache_config,
                topk_indices_buffer=topk_indices_buffer,
                msa_indexer_impl_cls=msa_indexer_impl_cls,
                sparse_bt_buffer=sparse_bt_buffer,
                sparse_ctx_buffer=sparse_ctx_buffer,
                indexer_cp=indexer_cp,
            )
        else:
            self.self_attn = MiniMaxM3Attention(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                cache_config=cache_config,
            )

        # Dense layers store the FFN under `mlp`; MoE layers under
        # `block_sparse_moe` -- matching the checkpoint's naming.
        self.is_moe_layer = force_moe or _is_moe_layer(config, layer_id)
        if self.is_moe_layer:
            can_be_ours = not AklrMiniMaxM3MoE.config_disable_reasons(get_current_vllm_config())
            self.block_sparse_moe = (AklrMiniMaxM3MoE if can_be_ours else MiniMaxM3MoE)(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.block_sparse_moe",
            )
        else:
            self.mlp = MiniMaxM3MLP(
                config=config,
                intermediate_size=config.dense_intermediate_size,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )

        # config.use_gemma_norm is True for M3 -> Gemma-style RMSNorm.
        self.input_layernorm = AklrMiniMAXGemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = AklrMiniMAXGemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.fuse_input_norm_mxfp8 = _can_fuse_input_norm_mxfp8(self.self_attn.qkv_proj)
        if self.fuse_input_norm_mxfp8:
            logger.info_once("Fusing input_layernorm with qkv_proj's MXFP8 input quant")
        # The FFN's first projection: the dense MLP's, or the MoE shared
        # expert's (the routed experts take bf16).
        ffn_mlp = self.block_sparse_moe.shared_experts if self.is_moe_layer else self.mlp
        self.fuse_post_norm_mxfp8 = ffn_mlp is not None and _can_fuse_input_norm_mxfp8(ffn_mlp.gate_up_proj)
        if ffn_mlp is not None:
            ffn_mlp.fuse_act_quant_mxfp8 = _can_fuse_input_norm_mxfp8(ffn_mlp.down_proj)
        if self.fuse_post_norm_mxfp8:
            logger.info_once("Fusing post_attention_layernorm with the FFN gate_up_proj's MXFP8 input quant")
        self._decode_moe_half = AklrMiniMaxM3DecodeMoEHalf(self)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | Mxfp8Carry,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor | Mxfp8Carry, torch.Tensor]:
        """vLLM's MiniMaxM3DecoderLayer.forward, but for what AklrMiniMaxM3DecodeMoEHalf takes."""
        attn_input: torch.Tensor | QuantizedActivation
        if isinstance(hidden_states, Mxfp8Carry):
            attn_input = QuantizedActivation(
                hidden_states.x_q,
                hidden_states.x_s,
                torch.bfloat16,
                hidden_states.x_q.shape,
                kMxfp8Dynamic,
            )
            residual = hidden_states.res_local
        elif residual is None:
            residual = hidden_states
            attn_input = self.input_layernorm(hidden_states)
        elif self.fuse_input_norm_mxfp8:
            x_q, x_scale, residual = gemma_fused_add_rmsnorm_mxfp8(
                hidden_states,
                residual,
                self.input_layernorm.weight,
                self.input_layernorm.variance_epsilon,
            )
            attn_input = QuantizedActivation(
                x_q, x_scale, hidden_states.dtype, hidden_states.shape, kMxfp8Dynamic
            )
        else:
            attn_input, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=attn_input)

        half = self._decode_moe_half.run(hidden_states, residual)
        if half is not None:
            return half
        if self._m3_glue is not None:
            glued = self._m3_glue.moe_half(self, hidden_states, residual)
            if glued is not None:
                return glued  # type: ignore[no-any-return]  # vLLM's

        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        if self.fuse_post_norm_mxfp8:
            # None when a fused all-reduce + norm kernel applies: that path keeps the linear's own quant
            fused = allreduce_gemma_rms_norm_mxfp8(
                hidden_states,
                residual,
                self.post_attention_layernorm,
                return_normed=self.is_moe_layer,
            )
            if fused is not None:
                x_q, x_scale, normed, residual = fused
                qa = QuantizedActivation(x_q, x_scale, hidden_states.dtype, x_q.shape, kMxfp8Dynamic)
                if self.is_moe_layer:
                    assert normed is not None
                    return ffn(normed, shared_prequant=qa), residual
                return ffn(qa), residual
        hidden_states, residual = fused_allreduce_gemma_rms_norm(
            hidden_states, residual, self.post_attention_layernorm
        )
        return ffn(hidden_states), residual


class AklrMiniMaxM3Model(MiniMaxM3Model):  # type: ignore[misc]  # vLLM's class
    """The text backbone: its decoder layers and its final norm, AKLR's. Its forward is vLLM's."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's MiniMaxM3Model.__init__, but for the class of the decoder layers and of the final norm
        super(MiniMaxM3Model, self).__init__()

        config = vllm_config.model_config.hf_text_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.specialized_decode_config = None
        self.specialized_decode = None

        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank or spec_decode_needs_target_embed(vllm_config):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Reserved top-k indices buffer shared by all sparse-attention indexer
        # layers (mirrors DeepseekV4); the indexer writes its per-head decode/
        # prefill block selection into it, the attend reads it back.
        self.msa_indexer_impl_cls = None
        self.sparse_bt_buffer = None
        self.sparse_ctx_buffer = None
        self.indexer_cp = False
        if _sparse_attention_layer_ids(config):
            tp_size = get_tensor_model_parallel_world_size()
            num_index_heads = max(1, config.index_n_heads // tp_size)
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            self.topk_indices_buffer: torch.Tensor | None = torch.empty(
                num_index_heads,
                max_tokens,
                config.index_topk_blocks,
                dtype=torch.int32,
            )

            num_kv_heads = max(1, config.num_key_value_heads // tp_size)
            indexer_kv_dtype = vllm_config.attention_config.resolve_indexer_kv_dtype("bf16")
            use_nvfp4_kv = get_kv_quant_mode(vllm_config.cache_config.cache_dtype).is_nvfp4
            impl_cls = (
                None
                if use_nvfp4_kv
                else select_msa_indexer_impl_cls(
                    topk_blocks=config.index_topk_blocks,
                    sparse_block_size=config.index_block_size,
                    index_head_dim=config.index_head_dim,
                    indexer_kv_dtype=indexer_kv_dtype,
                )
            )
            if impl_cls is not None and minimax_m3_use_aiter_sparse_pa(
                num_kv_heads, emits_sparse_block_table=True
            ):
                rows = max_tokens * num_kv_heads
                self.msa_indexer_impl_cls = impl_cls
                self.sparse_bt_buffer = torch.empty(
                    rows,
                    config.index_topk_blocks * (config.index_block_size // ASM_PAGE_SIZE),
                    dtype=torch.int32,
                )
                self.sparse_ctx_buffer = torch.empty(rows, dtype=torch.int32)
            self.indexer_cp = msa_indexer_cp_enabled(
                vllm_config,
                msa_indexer_selected=self.msa_indexer_impl_cls is not None,
            )
            if use_nvfp4_kv:
                # A TP collective (IPC buffers), outside graph capture.
                init_rocm_nvfp4_indexer_decode_cp(vllm_config.model_config.max_model_len)
        else:
            self.topk_indices_buffer = None
        sparse_layers = _sparse_attention_layer_ids(config)
        skip_layers = {i for i in sparse_layers if _should_skip_index_topk(config, i)}
        if pp_splits_layer_sharing(config.num_hidden_layers, sparse_layers, skip_layers):
            # The top-k is sharded over TP index heads, so PP cannot send it.
            raise NotImplementedError(
                "use_index_cache with a PP stage that starts on a top-k sharing "
                "layer is not supported. Set VLLM_PP_LAYER_PARTITION so every "
                "stage starts on a top-k computing layer."
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: AklrMiniMaxM3DecoderLayer(
                config,
                prefix,
                cache_config=cache_config,
                quant_config=quant_config,
                topk_indices_buffer=self.topk_indices_buffer,
                msa_indexer_impl_cls=self.msa_indexer_impl_cls,
                sparse_bt_buffer=self.sparse_bt_buffer,
                sparse_ctx_buffer=self.sparse_ctx_buffer,
                indexer_cp=self.indexer_cp,
            ),
            prefix=f"{prefix}.layers",
        )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            MiniMaxM3MoE,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )

        if get_pp_group().is_last_rank:
            self.norm = AklrMiniMAXGemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        self._mono = None
        if vllm_config.kernel_config.monokernel:
            self._init_monokernel(vllm_config)

        # MiniMax-M3.1 TP4 glue paths (glue/): None where they do not apply
        self.m3_glue = M3Glue.create(self, vllm_config)
        reasons = M3Glue._refusals(self, vllm_config)
        if reasons:
            aklr_logger.info(
                "%s has vLLM's decode MoE, not %s: %s",
                type(self).__name__,
                AklrMiniMaxM3DecodeMoEHalf.__name__,
                "; ".join(reasons),
            )


@vllm_model(architecture="MiniMaxM3SparseForCausalLM", version="==0.35.0")
class AklrMiniMaxM3SparseForCausalLM(MiniMaxM3SparseForCausalLM):  # type: ignore[misc]  # vLLM's class
    """MiniMax-M3's text model, which its VL model builds too. Its forward and weight loading are vLLM's."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's MiniMaxM3SparseForCausalLM.__init__, but for the class of the model inside
        super(MiniMaxM3SparseForCausalLM, self).__init__()
        config = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.model = AklrMiniMaxM3Model(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        if self.model.fused_shared_expert_layers and rocm_aiter_ops.is_fusion_moe_shared_experts_enabled():
            redirect = partial(_redirect_fused_shared_experts, model=self.model)
            transforms = WeightsMapper(weights_transforms=[redirect])
            self.hf_to_vllm_mapper = self.hf_to_vllm_mapper | transforms  # type: ignore[has-type]  # vLLM's class attribute, not installed where lint runs
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors


class AklrMiniMaxM3MultiTokenPredictorLayer(MiniMaxM3MultiTokenPredictorLayer):  # type: ignore[misc]  # vLLM's
    """An MTP layer: its three norms and its decoder layer, AKLR's. Its forward is vLLM's."""

    def __init__(self, vllm_config: VllmConfig, prefix: str, indexer_ctx: _SparseIndexerContext) -> None:
        # vLLM's MiniMaxM3MultiTokenPredictorLayer.__init__, but for the class of the norms and of the
        # decoder layer
        super(MiniMaxM3MultiTokenPredictorLayer, self).__init__()

        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.enorm = AklrMiniMAXGemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = AklrMiniMAXGemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            config.hidden_size * 2,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.eh_proj",
        )
        self.transformer_layer = AklrMiniMaxM3DecoderLayer(
            config=config,
            prefix=prefix,
            cache_config=cache_config,
            quant_config=quant_config,
            force_sparse_attn=True,
            force_moe=True,
            topk_indices_buffer=indexer_ctx.topk_indices_buffer,
            msa_indexer_impl_cls=indexer_ctx.msa_indexer_impl_cls,
            sparse_bt_buffer=indexer_ctx.sparse_bt_buffer,
            sparse_ctx_buffer=indexer_ctx.sparse_ctx_buffer,
            indexer_cp=indexer_ctx.indexer_cp,
        )
        self.final_layernorm = AklrMiniMAXGemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class AklrMiniMaxM3MultiTokenPredictor(MiniMaxM3MultiTokenPredictor):  # type: ignore[misc]  # vLLM's class
    """The MTP layers, AKLR's, and the embedding. Its forward is vLLM's."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's MiniMaxM3MultiTokenPredictor.__init__, but for the class of the layers
        super(MiniMaxM3MultiTokenPredictor, self).__init__()

        assert vllm_config.speculative_config is not None
        # Use the draft (MTP) config, not the target model's. This is flat for a
        # standalone checkpoint, and the promoted text_config for a bundled one.
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.num_mtp_layers = config.num_mtp_modules
        indexer_ctx = _build_sparse_indexer_context(config, vllm_config)
        if indexer_ctx.msa_indexer_impl_cls is None:
            indexer_kv_dtype = vllm_config.attention_config.resolve_indexer_kv_dtype("bf16")
            if indexer_kv_dtype != "bf16":
                from vllm.platforms.rocm import on_gfx942

                if not on_gfx942():
                    raise NotImplementedError(
                        f"MiniMax M3 MTP could not select the MSA indexer, leaving "
                        f"its draft layers on the bf16 indexer, so "
                        f"indexer_kv_dtype={indexer_kv_dtype!r} has nowhere to go. "
                        f"See the preceding 'MSA unavailable' log line for why. Drop "
                        f"indexer_kv_dtype from --attention-config, or speculate "
                        f"with an EAGLE3 drafter instead."
                    )
        self.layers = torch.nn.ModuleDict(
            {
                str(idx): AklrMiniMaxM3MultiTokenPredictorLayer(
                    vllm_config, f"{prefix}.layers.{idx}", indexer_ctx
                )
                for idx in range(self.num_mtp_layers)
            }
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )


@vllm_model(architecture="MiniMaxM3MTP", version="==0.35.0")
class AklrMiniMaxM3MTP(MiniMaxM3MTP):  # type: ignore[misc]  # vLLM's class
    """MiniMax-M3's MTP draft. Its forward, logits and weight loading are vLLM's."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's MiniMaxM3MTP.__init__, but for the class of the predictor inside
        super(MiniMaxM3MTP, self).__init__()

        self._tracks_own_embed = in_single_pp_stage()
        if self._tracks_own_embed:
            # Preserve embeddings from loaders that bypass load_weights.
            self.has_own_embed_tokens = vllm_config.load_config.load_format != "dummy"

        assert vllm_config.speculative_config is not None
        self.config = vllm_config.speculative_config.draft_model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.model = AklrMiniMaxM3MultiTokenPredictor(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)


class AklrMiniMaxM3DSparkDecoderLayer(MiniMaxM3DSparkDecoderLayer):  # type: ignore[misc]  # vLLM's class
    """A DSpark draft layer: its attention, its MLP and its two norms, AKLR's. Its forward is vLLM's."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config: Any,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        # vLLM's MiniMaxM3DSparkDecoderLayer.__init__, but for the class of the MLP and of the two norms
        nn.Module.__init__(self)
        if not getattr(config, "dspark_use_dense_ffn", False):
            raise NotImplementedError("MiniMax DSpark supports dense FFN drafts only.")
        self.hidden_size = config.hidden_size
        sliding_window, causal = _resolve_layer_attention(config, layer_idx)
        # An FP8 draft cache means the backend reads an FP8 query, which the
        # fused QK-norm/RoPE kernel emits directly.
        kv_cache_dtype = getattr(cache_config, "cache_dtype", "auto")
        self.self_attn = MiniMaxM3DSparkAttention(
            config,
            sliding_window=sliding_window,
            causal=causal,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            query_pre_quantized=str(kv_cache_dtype).startswith("fp8"),
        )
        self.mlp = AklrMiniMaxM3DSparkMLP(config, quant_config, prefix=f"{prefix}.mlp")
        hidden_size, eps = config.hidden_size, config.rms_norm_eps
        self.input_layernorm = AklrMiniMAXGemmaRMSNorm(hidden_size, eps=eps)
        self.post_attention_layernorm = AklrMiniMAXGemmaRMSNorm(hidden_size, eps=eps)


class AklrMiniMaxM3DSparkModel(MiniMaxM3DSparkModel):  # type: ignore[misc]  # vLLM's class
    """The DSpark draft's backbone: its layers, its context norm and its final norm, AKLR's. Its forward is
    vLLM's.
    """

    decoder_layer_cls = AklrMiniMaxM3DSparkDecoderLayer

    def __init__(self, *, vllm_config: VllmConfig, start_layer_id: int = 0, prefix: str = "") -> None:
        # vLLM's MiniMaxM3DSparkModel.__init__, but for the class of the two norms
        super(MiniMaxM3DSparkModel, self).__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        hidden_size, eps = self.config.hidden_size, self.config.rms_norm_eps
        self.hidden_norm = AklrMiniMAXGemmaRMSNorm(hidden_size, eps=eps)
        self.norm = AklrMiniMAXGemmaRMSNorm(hidden_size, eps=eps)
        self._mono_drafter = None
        if current_platform.is_rocm() and vllm_config.kernel_config.monokernel:
            from vllm.models.minimax_m3.amd.mono.selection import (
                DRAFTER,
                enabled_monokernels,
            )

            if DRAFTER in enabled_monokernels(vllm_config):
                from vllm.models.minimax_m3.amd.mono.drafter.dispatch import (
                    DrafterDecode,
                )

                self._mono_drafter = DrafterDecode(self, vllm_config)


@vllm_model(architecture="DSparkMiniMaxDraftModel", version="==0.35.0")
class AklrMiniMaxM3DSparkForCausalLM(MiniMaxM3DSparkForCausalLM):  # type: ignore[misc]  # vLLM's class
    """MiniMax-M3's DSpark draft. Its constructor, forward and weight loading are vLLM's."""

    model_cls = AklrMiniMaxM3DSparkModel


class AklrMiniMaxVLVisionModel(MiniMaxVLVisionModel):  # type: ignore[misc]  # vLLM's class
    """The VL model's vision tower: its projector and patch merger, AKLR's where a GPU holds them whole. Its
    vision transformer, forward and weight loading are vLLM's.
    """

    def __init__(
        self,
        config: Any,
        text_hidden_size: int,
        projector_hidden_size: int | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        # vLLM's MiniMaxVLVisionModel.__init__, but for the class of the projector and of the patch merger
        super(MiniMaxVLVisionModel, self).__init__()
        spatial_merge_size: int = config.spatial_merge_size
        self.spatial_merge_size = spatial_merge_size
        self.use_data_parallel = is_vit_use_data_parallel()

        # The released checkpoint ships no ``post_layernorm`` weights and
        # uses ``vision_feature_layer=-1`` with ``vision_feature_select_strategy
        # ="full"``, i.e. the raw last encoder hidden state (CLIP's
        # ``last_hidden_state`` is taken before the post layernorm). Applying an
        # untrained post layernorm here would corrupt the visual features.
        self.vision_model = MiniMaxVLVisionTransformer(
            config=config,
            require_post_norm=False,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "vision_model"),
        )
        # the signature has no vllm_config: vLLM's loader sets the current one while it builds the model
        vllm_config = get_current_vllm_config()
        projector_reasons = AklrMiniMaxVLMultiModalProjector.config_disable_reasons(vllm_config)
        merger_reasons = AklrMiniMaxVLPatchMerger.config_disable_reasons(vllm_config)
        projector = MiniMaxVLMultiModalProjector if projector_reasons else AklrMiniMaxVLMultiModalProjector
        merger = MiniMaxVLPatchMerger if merger_reasons else AklrMiniMaxVLPatchMerger
        for aklr_class, reasons in (
            (AklrMiniMaxVLMultiModalProjector, projector_reasons),
            (AklrMiniMaxVLPatchMerger, merger_reasons),
        ):
            if reasons:
                logger.info(
                    "%s has vLLM's class, not %s: %s",
                    type(self).__name__,
                    aklr_class.__name__,
                    "; ".join(reasons),
                )
        self.multi_modal_projector = projector(
            vision_hidden_size=config.hidden_size,
            text_hidden_size=text_hidden_size,
            projector_hidden_size=projector_hidden_size,
            multimodal_projector_bias=getattr(config, "multimodal_projector_bias", True),
            projector_hidden_act=getattr(config, "projector_hidden_act", "gelu"),
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "multi_modal_projector"),
        )
        self.patch_merge_mlp = merger(
            spatial_merge_size=spatial_merge_size,
            text_hidden_size=text_hidden_size,
            projector_hidden_size=projector_hidden_size,
            patch_merge_bias=getattr(config, "patch_merge_bias", True),
            projector_hidden_act=getattr(config, "projector_hidden_act", "gelu"),
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "patch_merge_mlp"),
        )

        # Tower compute dtype; the patch embedding weight stays fp32 (see
        # MiniMaxVLPatchEmbed), so take it from the projector instead.
        self.dtype = self.multi_modal_projector.linear_1.weight.dtype
        self.out_hidden_size = text_hidden_size


@vllm_model(architecture="MiniMaxM3SparseForConditionalGeneration", version="==0.35.0")
class AklrMiniMaxM3SparseForConditionalGeneration(MiniMaxM3SparseForConditionalGeneration):  # type: ignore[misc]  # vLLM's class
    """MiniMax-M3's VL model: its vision tower, AKLR's, and its text model, which is built by the text
    architecture's name and so is AKLR's. Its processor, forward, encoder CUDA graphs and weight loading are
    vLLM's.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's MiniMaxM3SparseForConditionalGeneration.__init__, but for the class of the vision tower
        super(MiniMaxM3SparseForConditionalGeneration, self).__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.multimodal_config = vllm_config.model_config.multimodal_config
        assert self.multimodal_config is not None
        self.use_data_parallel = self.multimodal_config.mm_encoder_tp_mode == "data"

        text_hidden_size = getattr(config.text_config, "hidden_size", None)
        assert text_hidden_size is not None, "text_config.hidden_size is required"
        projector_hidden_size = getattr(config, "projector_hidden_size", None)

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.vision_tower = AklrMiniMaxVLVisionModel(
                config=config.vision_config,
                text_hidden_size=text_hidden_size,
                projector_hidden_size=projector_hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "vision_tower"),
            )

        self.language_model = init_vllm_registered_model(
            vllm_config=vllm_config,
            hf_config=config.text_config,
            prefix=maybe_prefix(prefix, "language_model"),
            architectures=["MiniMaxM3SparseForCausalLM"],
        )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors
