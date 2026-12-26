# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3 and Kimi-K3.1 as AKLR builds them on AMD GPUs: the text model vLLM registers, the model inside it,
its decoder layers and their MoE, and the MTP draft model, its predictor and its layers.

They are built as vLLM 0.35.0 builds them (vllm/models/kimi_k3/amd/linear.py and mtp.py), but for the parts
AKLR has a class of its own for. Such a part is AKLR's in a server the class supports, and vLLM's in any
other. The attention residuals (layers/attn_res) and the first and the last step of the latent MoE
(layers/latent_moe_front and latent_moe_tail) are AKLR's where it has a kernel. The rest is vLLM's: the
forwards and the loading of the weights.

vLLM's KimiK3ForConditionalGeneration, which KimiK3ForConditionalGeneration and
KimiK31ForConditionalGeneration name, builds its language model by the architecture KimiLinearForCausalLM
through vLLM's registry (init_vllm_registered_model), so it is built of AklrKimiLinearForCausalLM here
without a class of its own.
"""

import copy
from collections import Counter
from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    KimiGatedDeltaNetAttention as KimiLinearGatedDeltaNetAttention,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.models.utils import PPMissingLayer, make_layers, maybe_prefix
from vllm.models.kimi_k3.amd.dsa import KimiK3DSAAttention
from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.amd.linear import (
    KimiDecoderLayer,
    KimiLinearForCausalLM,
    KimiLinearModel,
    KimiMLAAttention,
    KimiMLP,
    KimiMoE,
    KimiRoutedInputLinear,
    KimiRoutedOutputTransform,
)
from vllm.models.kimi_k3.amd.mtp import (
    KimiK3MTP,
    KimiK3MultiTokenPredictor,
    KimiK3MultiTokenPredictorLayer,
    SharedHead,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime import specialized_decode_config
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils.math_utils import cdiv

from aklr.core.logger import logger
from aklr.plugins.vllm.models import vllm_model
from aklr.plugins.vllm.models.kimi_k3.layers.attn_res.layer import AklrAttnRes
from aklr.plugins.vllm.models.kimi_k3.layers.latent_moe_front.layer import AklrLatentMoEFront
from aklr.plugins.vllm.models.kimi_k3.layers.latent_moe_tail.layer import AklrLatentMoERunner
from aklr.plugins.vllm.models.kimi_k3.layers.routed_output_transform.layer import (
    AklrKimiRoutedOutputTransform,
)
from aklr.plugins.vllm.models.kimi_k3.layers.shared_experts.layer import AklrKimiK3SharedExperts

# AKLR's shared experts of a latent MoE. A server is built with the first that has no reason against its
# config, else with vLLM's KimiMLP.
SHARED_EXPERTS = (AklrKimiK3SharedExperts,)
# AKLR's output transforms of a latent MoE. A server is built with the first that has no reason against its
# config, else with vLLM's KimiRoutedOutputTransform.
ROUTED_OUTPUT_TRANSFORMS = (AklrKimiRoutedOutputTransform,)


class AklrKimiMoE(KimiMoE):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """A decoder layer's MoE: its gate, its shared experts, its latent projections, its routed output
    transform and its routed experts. Its processing of the loaded weights is vLLM's, and so is its forward
    where AKLR has no kernel for the MoE's front.
    """

    def __init__(
        self,
        config: KimiLinearConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        layer_idx: int = 0,
    ) -> None:
        # vLLM's KimiMoE.__init__, but for the classes of the shared experts, the routed output transform and
        # the runner
        torch.nn.Module.__init__(self)
        hidden_size = config.hidden_size
        moe_intermediate_size = config.moe_intermediate_size
        num_experts = config.num_experts
        num_experts_per_token = config.num_experts_per_token
        assert moe_intermediate_size is not None
        assert num_experts is not None
        assert num_experts_per_token is not None
        moe_renormalize = config.moe_renormalize
        routed_expert_hidden_size = config.routed_expert_hidden_size
        self.use_latent_moe = routed_expert_hidden_size is not None
        self.moe_hidden_size = (
            routed_expert_hidden_size if routed_expert_hidden_size is not None else hidden_size
        )
        self.latent_moe_use_norm = config.latent_moe_use_norm
        self.tp_size = get_tensor_model_parallel_world_size()
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_shared_experts = config.num_shared_experts
        self.layer_idx = layer_idx
        self.padded_moe_intermediate_size = moe_intermediate_size
        min_moe_intermediate_per_partition = getattr(config, "min_moe_intermediate_per_partition", 256)
        enable_ep = get_current_vllm_config().parallel_config.enable_expert_parallel
        if self.tp_size > 1 and not enable_ep:
            moe_intermediate_per_partition = moe_intermediate_size // self.tp_size
            if moe_intermediate_per_partition < min_moe_intermediate_per_partition:
                self.padded_moe_intermediate_size = min_moe_intermediate_per_partition * self.tp_size
        activation_situ_beta = config.activation_situ_beta if config.hidden_act == "situ" else None
        activation_situ_linear_beta = (
            config.activation_situ_linear_beta if config.hidden_act == "situ" else None
        )

        # Route with fp32 logits for numerically stable expert selection.
        self.gate = GateLinear(
            input_size=hidden_size,
            output_size=num_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )

        # Preserve FP32 checkpoint values and match FP32 router logits.
        self.gate.e_score_correction_bias = nn.Parameter(torch.empty(num_experts, dtype=torch.float32))

        if self.num_shared_experts is not None:
            shared_intermediate_size = moe_intermediate_size * self.num_shared_experts
            shared_experts = next(
                (
                    shared
                    for shared in SHARED_EXPERTS
                    if not shared.config_disable_reasons(get_current_vllm_config())
                ),
                KimiMLP,
            )
            self.shared_experts = shared_experts(
                hidden_size=config.hidden_size,
                intermediate_size=shared_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
                activation_situ_beta=activation_situ_beta,
                activation_situ_linear_beta=activation_situ_linear_beta,
            )
        else:
            self.shared_experts = None

        self.routed_expert_down_proj: ReplicatedLinear | None
        self.routed_expert_norm: RMSNorm | None
        self.routed_expert_up_proj: ReplicatedLinear | ColumnParallelLinear | None
        self.routed_output_transform: KimiRoutedOutputTransform | None
        if self.use_latent_moe:
            # The checkpoint stores this projection in BF16; only an explicit
            # online quantization config may change its weight precision.
            down_quant_config = quant_config
            if quant_config is not None and quant_config.get_name() != "online":
                down_quant_config = quant_config.online_quantization_config
            input_linear = (
                KimiRoutedInputLinear if getattr(config, "dsa_config", None) is not None else ReplicatedLinear
            )
            self.routed_expert_down_proj = input_linear(
                hidden_size,
                self.moe_hidden_size,
                bias=False,
                quant_config=down_quant_config,
                prefix=f"{prefix}.routed_expert_down_proj",
            )
            self.routed_expert_norm = (
                RMSNorm(self.moe_hidden_size, eps=config.rms_norm_eps) if self.latent_moe_use_norm else None
            )
            shard_up_proj = (
                self.tp_size > 1
                and hidden_size % self.tp_size == 0
                and self.num_shared_experts is not None
                and self.routed_scaling_factor == 1.0
            )
            if shard_up_proj:
                # gather_output is a fallback restoring the full hidden dim for
                # the unfused tail. The fused tail reads from .weight directly
                # so it is not triggered
                self.routed_expert_up_proj = ColumnParallelLinear(
                    self.moe_hidden_size,
                    hidden_size,
                    bias=False,
                    gather_output=True,
                    quant_config=None,
                    prefix=f"{prefix}.routed_expert_up_proj",
                )
            else:
                self.routed_expert_up_proj = ReplicatedLinear(
                    self.moe_hidden_size,
                    hidden_size,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.routed_expert_up_proj",
                )
            routed_output_transform = next(
                (
                    transform
                    for transform in ROUTED_OUTPUT_TRANSFORMS
                    if not transform.config_disable_reasons(get_current_vllm_config())
                ),
                KimiRoutedOutputTransform,
            )
            self.routed_output_transform = routed_output_transform(
                self.routed_expert_norm,
                self.routed_expert_up_proj,
                row_sharded=shard_up_proj,
            )
        else:
            self.routed_expert_down_proj = None
            self.routed_expert_norm = None
            self.routed_expert_up_proj = None
            self.routed_output_transform = None

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=num_experts,
            top_k=num_experts_per_token,
            hidden_size=self.moe_hidden_size,
            intermediate_size=self.padded_moe_intermediate_size,
            intermediate_size_unpadded=moe_intermediate_size,
            activation=config.hidden_act,
            activation_situ_beta=activation_situ_beta,
            activation_situ_linear_beta=activation_situ_linear_beta,
            renormalize=moe_renormalize,
            quant_config=quant_config,
            use_grouped_topk=config.use_grouped_topk,
            num_expert_group=config.num_expert_group,
            topk_group=config.topk_group,
            prefix=f"{prefix}.experts",
            scoring_func=config.moe_router_activation_func,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_input_transform=self.routed_expert_down_proj,
            routed_output_transform=self.routed_output_transform,
            runner_cls=AklrLatentMoERunner if self.use_latent_moe else None,
        )
        moe_parallel = self.experts.moe_config.moe_parallel_config
        if (
            isinstance(self.routed_expert_down_proj, KimiRoutedInputLinear)
            and not moe_parallel.is_sequence_parallel
            and moe_parallel.dp_size == moe_parallel.pcp_size == moe_parallel.ep_size == 1
        ):
            # The sharded path adds an all_gather, so all ranks must take it or none.
            self.routed_expert_down_proj.enable_token_sharding()
        if self.padded_moe_intermediate_size != moe_intermediate_size:
            # Zero what a direct reload zero-fills at begin (weights and scales,
            # whatever their names), so a cold start matches a reload.
            for param in self.experts.routed_experts.parameters(recurse=False):
                if getattr(param, "fill_on_reload", False):
                    param.data.zero_()
        self.merged_front_weight: torch.Tensor | None = None
        self._front = AklrLatentMoEFront(self) if self.use_latent_moe else None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """vLLM's KimiMoE.forward."""
        out = None if self._front is None else self._front.run(hidden_states)
        return super().forward(hidden_states) if out is None else out  # type: ignore[no-any-return]  # vLLM's


class AklrKimiDecoderLayer(KimiDecoderLayer):  # type: ignore[misc]  # vLLM's class
    """A decoder layer: its attention, its MoE or dense MLP, its norms and its attention residuals, which are
    AKLR's. The rest of its forward is vLLM's.
    """

    def __init__(
        self,
        config: KimiLinearConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        # vLLM's KimiDecoderLayer.__init__, but for the class of the MoE
        torch.nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])

        self.is_moe = config.is_moe
        layer_idx = self.layer_idx
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        if config.is_kda_layer(layer_idx):
            # Kimi-K3 sets use_full_rank_gate and uses the ROCm-specific K3 KDA
            # layer; Kimi-Linear keeps the shared low-rank-gate implementation.
            kda_config = config.linear_attn_config
            assert kda_config is not None
            if kda_config.get("use_full_rank_gate", False):
                self.self_attn = KimiK3DeltaAttention(
                    config,
                    vllm_config,
                    prefix=f"{prefix}.self_attn",
                )
            else:
                self.self_attn = KimiLinearGatedDeltaNetAttention(
                    config,
                    vllm_config,
                    prefix=f"{prefix}.self_attn",
                )
        else:
            qk_nope_head_dim = config.qk_nope_head_dim
            qk_rope_head_dim = config.qk_rope_head_dim
            v_head_dim = config.v_head_dim
            kv_lora_rank = config.kv_lora_rank
            mla_use_nope = config.mla_use_nope
            assert qk_nope_head_dim is not None
            assert qk_rope_head_dim is not None
            assert v_head_dim is not None
            assert kv_lora_rank is not None
            assert mla_use_nope, "Kimi-K3 MLA (MultiHeadLatentAttention) is NoPE-only"
            if config.is_dsa_layer(layer_idx):
                self.self_attn = KimiK3DSAAttention(
                    config=config,
                    hidden_size=self.hidden_size,
                    num_heads=config.num_attention_heads,
                    qk_nope_head_dim=qk_nope_head_dim,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=v_head_dim,
                    q_lora_rank=config.q_lora_rank,
                    kv_lora_rank=kv_lora_rank,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    topk_indices_buffer=topk_indices_buffer,
                )
            else:
                self.self_attn = KimiMLAAttention(
                    layer_idx=layer_idx,
                    hidden_size=self.hidden_size,
                    num_heads=config.num_attention_heads,
                    quant_config=quant_config,
                    cache_config=cache_config,
                    model_config=model_config,
                    prefix=f"{prefix}.self_attn",
                    config=config,
                    qk_nope_head_dim=qk_nope_head_dim,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=v_head_dim,
                    q_lora_rank=config.q_lora_rank,
                    kv_lora_rank=kv_lora_rank,
                    use_nope=mla_use_nope,
                )

        if (
            self.is_moe
            and config.num_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % config.moe_layer_freq == 0
        ):
            self.block_sparse_moe = AklrKimiMoE(
                config=config,
                quant_config=quant_config,
                prefix=f"{prefix}.block_sparse_moe",
                layer_idx=layer_idx,
            )
            self.mlp = self.block_sparse_moe
        else:
            self.mlp = KimiMLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                activation_situ_beta=config.activation_situ_beta,
                activation_situ_linear_beta=config.activation_situ_linear_beta,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        attn_res_block_size = config.attn_res_block_size
        self.use_attn_residuals = attn_res_block_size is not None
        if attn_res_block_size is not None:
            self.attn_res_block_size = attn_res_block_size
            self.is_block_write_layer = layer_idx % self.attn_res_block_size == 0
            self.block_write_idx = layer_idx // self.attn_res_block_size
            self.prev_valid_blocks = cdiv(layer_idx, self.attn_res_block_size)
            self.self_attention_res_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.mlp_res_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.self_attention_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.self_attention_res_proj",
            )
            self.mlp_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.mlp_res_proj",
            )
            self._attn_res = AklrAttnRes()

    def forward_attn_residual(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
        prefix_delta: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # vLLM's, but for the attention residuals
        prefix_sum = hidden_states
        attention_quant_key = (
            self.self_attn.get_input_quant_key()
            if isinstance(self.self_attn, (KimiK3DeltaAttention, KimiMLAAttention))
            else None
        )
        hidden_states = self._attn_res(
            prefix_sum,
            block_residual,
            self.self_attention_res_proj,
            self.self_attention_res_norm,
            self.prev_valid_blocks,
            delta=prefix_delta,
            output_norm=self.input_layernorm,
            write_block=self.is_block_write_layer,
            quant_key=attention_quant_key,
        )

        if self.is_block_write_layer:
            prefix_sum = None

        hidden_states = self._run_self_attn(positions, hidden_states)

        if prefix_sum is None:
            prefix_sum = hidden_states
            prefix_delta = None
        else:
            prefix_delta = hidden_states

        mlp_valid_blocks = self.prev_valid_blocks + (1 if self.is_block_write_layer else 0)
        hidden_states = self._attn_res(
            prefix_sum,
            block_residual,
            self.mlp_res_proj,
            self.mlp_res_norm,
            mlp_valid_blocks,
            delta=prefix_delta,
            output_norm=self.post_attention_layernorm,
            quant_key=(self.mlp.get_input_quant_key() if isinstance(self.mlp, KimiMLP) else None),
        )

        hidden_states = self.mlp(hidden_states)
        return prefix_sum, block_residual, hidden_states


class AklrKimiLinearModel(KimiLinearModel):  # type: ignore[misc]  # vLLM's class
    """The text model inside: the embedding, the decoder layers, the final norm and the output attention
    residual, which is AKLR's. The rest of its forward and its loading of the weights are vLLM's.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's KimiLinearModel.__init__, but for the class of the decoder layers
        torch.nn.Module.__init__(self)

        config = vllm_config.model_config.hf_text_config
        self.config = config

        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Single model-level top-k buffer shared by all DSA layers; required
        # by KimiK3DSAAttention.
        self.topk_indices_buffer: torch.Tensor | None = None
        if config.dsa_config is not None and any(
            config.is_dsa_layer(layer_idx) for layer_idx in range(config.num_hidden_layers)
        ):
            topk_buffer_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.topk_indices_buffer = torch.empty(
                (
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.dsa_config.index_topk,
                ),
                dtype=torch.int32,
                device=topk_buffer_device,
            )

        def get_layer(prefix: str) -> AklrKimiDecoderLayer:
            return AklrKimiDecoderLayer(
                config,
                vllm_config,
                prefix,
                topk_indices_buffer=self.topk_indices_buffer,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            get_layer,
            prefix=f"{prefix}.layers",
        )

        if config.dsa_config is not None:
            # A DSA layer silently built as dense MLA would be invisible in
            # outputs; check the wiring matches dsa_config.
            n_dsa_built = sum(
                isinstance(layer.self_attn, KimiK3DSAAttention)
                for layer in self.layers[self.start_layer : self.end_layer]
            )
            n_dsa_expected = sum(
                config.is_dsa_layer(layer_idx) for layer_idx in range(self.start_layer, self.end_layer)
            )
            assert n_dsa_built == n_dsa_expected, (
                f"DSA wiring broken: built {n_dsa_built} DSA attention layers "
                f"but dsa_config expects {n_dsa_expected}."
            )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.attn_res_block_size is not None:
                self.output_attn_res_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
                self.output_attn_res_proj = ReplicatedLinear(
                    config.hidden_size,
                    1,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.output_attn_res_proj",
                )
        else:
            self.norm = PPMissingLayer()
            if config.attn_res_block_size is not None:
                self.output_attn_res_norm = PPMissingLayer()
                self.output_attn_res_proj = PPMissingLayer()

        world_size = get_tensor_model_parallel_world_size()
        assert config.num_attention_heads % world_size == 0, (
            "num_attention_heads must be divisible by world_size"
        )
        self.max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self._attn_res = AklrAttnRes()
        _log_what_is_built(self, vllm_config)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        step: Any = None,  # specialized_decode's plan
        **kwargs: Any,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        # vLLM's KimiLinearModel.forward, but for the output attention residual
        if get_pp_group().is_first_rank:
            hidden_states = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        aux_hidden_states = self._maybe_add_hidden_state([], self.start_layer, hidden_states, residual)

        if self.config.attn_res_block_size is None:
            for layer_idx, layer in enumerate(
                self.layers[self.start_layer : self.end_layer],
                start=self.start_layer,
            ):
                hidden_states, residual = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    residual=residual,
                )
                self._maybe_add_hidden_state(aux_hidden_states, layer_idx + 1, hidden_states, residual)

            if not get_pp_group().is_last_rank:
                return IntermediateTensors({"hidden_states": hidden_states, "residual": residual})

            # NOTE: the final norm is applied in compute_logits instead of here.
            if residual is not None:
                hidden_states = hidden_states + residual
            if aux_hidden_states:
                return hidden_states, aux_hidden_states
            return hidden_states

        attn_res_block_num = cdiv(self.end_layer, self.config.attn_res_block_size)
        block_residual = self._new_block_residual(hidden_states, attn_res_block_num)
        if residual is not None:
            block_residual[:, : residual.size(1), :].copy_(residual)
        residual = block_residual
        prefix_delta = None

        for layer_idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer],
            start=self.start_layer,
        ):
            kernel = step.layer(layer_idx) if step is not None else None
            hidden_states, residual, prefix_delta = (kernel or layer)(
                positions, hidden_states, residual, prefix_delta
            )
            if (layer_idx + 1) in self.aux_hidden_state_layers:
                self._maybe_add_hidden_state(
                    aux_hidden_states,
                    layer_idx + 1,
                    hidden_states + prefix_delta,
                    residual,
                )

        if not get_pp_group().is_last_rank:
            hidden_states = hidden_states + prefix_delta
            return IntermediateTensors({"hidden_states": hidden_states, "residual": residual})

        hidden_states = self._attn_res(
            hidden_states,
            residual,
            self.output_attn_res_proj,
            self.output_attn_res_norm,
            attn_res_block_num,
            delta=prefix_delta,
        )
        # NOTE: the final norm is applied in compute_logits instead of here.
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


# Kimi-Linear has the same architecture, so it is built of this class too: its blocks check its config.
@vllm_model(architecture="KimiLinearForCausalLM", version="==0.35.0")
class AklrKimiLinearForCausalLM(KimiLinearForCausalLM):  # type: ignore[misc]  # vLLM's class
    """What vLLM builds for the architecture KimiLinearForCausalLM, and as the language model of
    KimiK3ForConditionalGeneration and KimiK31ForConditionalGeneration.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's KimiLinearForCausalLM.__init__, but for the class of the model inside
        # raises for an unsupported deployment before any weight is allocated
        decode_config = specialized_decode_config(vllm_config)
        torch.nn.Module.__init__(self)
        self.init_specialized_decode(decode_config)
        self.model_config = vllm_config.model_config
        self.vllm_config = vllm_config
        self.config = self.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.quant_config = quant_config
        self.model = AklrKimiLinearModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(self.config.vocab_size, scale=logit_scale)


class AklrKimiK3MultiTokenPredictorLayer(KimiK3MultiTokenPredictorLayer):  # type: ignore[misc]  # vLLM's
    """An MTP layer: its two input norms, its projection, its shared head and its decoder layer. Its forward
    is vLLM's.
    """

    def __init__(
        self,
        config: KimiLinearConfig,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        # vLLM's KimiK3MultiTokenPredictorLayer.__init__, but for the class of the decoder layer
        torch.nn.Module.__init__(self)
        self.config = config
        quant_config = vllm_config.quant_config

        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)

        self.shared_head = SharedHead(config=config, prefix=prefix, quant_config=quant_config)
        # The MTP block is a standard KimiDecoderLayer, but it must NOT use the
        # attn-residual (block-residual) scheme even when the base model does:
        # the draft starts from the target's hidden state, without the main
        # model's accumulated per-block residual tensor. We disable it by
        # shallow-copying the config with ``attn_res_block_size=None``.
        block_config = copy.copy(config)
        block_config.attn_res_block_size = None
        # NOTE: the prefix must end in the numeric spec-layer index so that
        # KimiDecoderLayer can parse ``layer_idx`` and pick MLA (full attn).
        self.mtp_block = AklrKimiDecoderLayer(block_config, vllm_config, prefix=prefix)


class AklrKimiK3MultiTokenPredictor(KimiK3MultiTokenPredictor):  # type: ignore[misc]  # vLLM's class
    """The MTP draft model inside: its layers, its embedding and its logits. Its forward is vLLM's."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's KimiK3MultiTokenPredictor.__init__, but for the class of the MTP layers
        torch.nn.Module.__init__(self)
        config: KimiLinearConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = config.num_nextn_predict_layers

        self.layers = torch.nn.ModuleDict(
            {
                str(idx): AklrKimiK3MultiTokenPredictorLayer(config, vllm_config, f"{prefix}.layers.{idx}")
                for idx in range(
                    self.mtp_start_layer_idx,
                    self.mtp_start_layer_idx + self.num_mtp_layers,
                )
            }
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        _log_what_is_built(self, vllm_config)


@vllm_model(architecture="KimiK3MTPModel", version="==0.35.0")
class AklrKimiK3MTP(KimiK3MTP):  # type: ignore[misc]  # vLLM's class
    """What vLLM builds for the architecture KimiK3MTPModel, the MTP draft model of Kimi-K3 and
    Kimi-K3.1.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's KimiK3MTP.__init__, but for the class of the model inside
        torch.nn.Module.__init__(self)
        self.config = vllm_config.model_config.hf_text_config
        self.quant_config = vllm_config.quant_config
        self.model = AklrKimiK3MultiTokenPredictor(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )


def _log_what_is_built(model: nn.Module, vllm_config: VllmConfig) -> None:
    """Logs each part left to vLLM and why, then the AKLR classes in the model built, those of custom_ops/
    and pluggable_layers/ among them.
    """
    if all(shared.config_disable_reasons(vllm_config) for shared in SHARED_EXPERTS):
        for shared in SHARED_EXPERTS:
            logger.info(
                "%s has vLLM's shared experts, not %s: %s",
                type(model).__name__,
                shared.__name__,
                "; ".join(shared.config_disable_reasons(vllm_config)),
            )
    if all(transform.config_disable_reasons(vllm_config) for transform in ROUTED_OUTPUT_TRANSFORMS):
        for transform in ROUTED_OUTPUT_TRANSFORMS:
            logger.info(
                "%s has vLLM's routed output transform, not %s: %s",
                type(model).__name__,
                transform.__name__,
                "; ".join(transform.config_disable_reasons(vllm_config)),
            )
    inside = [module for module in model.modules() if module is not model]
    ours = Counter(type(module).__name__ for module in inside if type(module).__module__.startswith("aklr."))
    built = ", ".join(f"{times} {name}" for name, times in sorted(ours.items()))
    logger.info("%s is built with %s", type(model).__name__, built)
