# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3 as AKLR builds it on AMD GPUs: the class sglang registers for the architecture, the model inside
it and its decoder layers.

They are built as sglang 1.0.0 builds them (sglang/srt/models/deepseek_v2.py), but for the parts AKLR has a
class of its own for. Such a part is AKLR's where the class supports the model's config, and sglang's
elsewhere. The rest is sglang's: the forwards and the loading of the weights.

Each class here has the name of sglang's class it is built in place of, as sglang goes by a class's name in
places: a model class is registered for the architecture of its name, and two batch overlap picks its
operations by the decoder layer's.
"""

import itertools
from collections import Counter
from typing import Any

import torch
from sglang.srt.configs.model_config import is_deepseek_dsa
from sglang.srt.distributed import divide
from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary import get_attn_tp_context, is_dense_ffn_fully_dp
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import get_num_fused_shared_experts, is_deepep_class_backend
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.models import deepseek_v2, glm4_moe
from sglang.srt.models.deepseek_common.utils import _is_cuda, _is_musa, _use_aiter_gfx95
from sglang.srt.models.deepseek_v2 import (
    DeepseekV2AttentionMLA,
    DeepseekV2MLP,
    DeepseekV2MoE,
    pp_stage_needs_embedding,
)
from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import LazyValue

from aklr.core.logger import logger
from aklr.plugins.sglang.models import sgl_model
from aklr.plugins.sglang.models.glm53.moe.layer import AklrGlm53MoEFp8, AklrGlm53MoEMxfp4

# AKLR's MoEs, one for each format of the experts' weights. A model is built with the first that has no
# reason against its config, else with sglang's.
MOES = (AklrGlm53MoEFp8, AklrGlm53MoEMxfp4)


class DeepseekV2DecoderLayer(deepseek_v2.DeepseekV2DecoderLayer):  # type: ignore[misc]  # sglang's class
    """A decoder layer: its attention, its MoE or dense MLP, and its two norms. Its forward is sglang's."""

    def __init__(
        self,
        config: Any,
        layer_id: int,
        quant_config: Any = None,
        moe_quant_config_override: Any = None,
        is_nextn: bool = False,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
        skip_rope: bool = False,
        build_stages: bool = True,
    ) -> None:
        # sglang's DeepseekV2DecoderLayer.__init__, but for the class of the MoE
        torch.nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.config = config
        if hasattr(config, "rope_parameters"):
            rope_theta = config.rope_parameters["rope_theta"]
            assert rope_theta is not None, f"rope_theta not found in config: {config}"
            rope_type = config.rope_parameters.get("rope_type")
            rope_scaling = config.rope_parameters if rope_type != "default" else None
        else:
            rope_theta = config.rope_theta
            rope_scaling = config.rope_scaling
        max_position_embeddings = config.max_position_embeddings
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(get_spec().speculative_algorithm)
        self.layer_id = layer_id
        self.is_nextn = is_nextn
        if is_nextn and getattr(config, "mla_nope", False):
            # The NextN draft must match the NoPE target layers, or its Q/K
            # and the KV it verifies against live in different spaces.
            skip_rope = True
        self.self_attn = DeepseekV2AttentionMLA(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=(config.q_lora_rank if hasattr(config, "q_lora_rank") else None),
            kv_lora_rank=config.kv_lora_rank,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            layer_id=layer_id,
            reduce_results=False,
            prefix=add_prefix("self_attn", prefix),
            alt_stream=alt_stream,
            skip_rope=skip_rope,
            is_nextn=is_nextn,
        )
        if not hasattr(config, "q_lora_rank") and envs.SGLANG_USE_AG_AFTER_QLORA.get():
            raise ValueError("SGLANG_USE_AG_AFTER_QLORA only supports the model with q_lora_rank")

        self.is_layer_sparse = self._is_layer_sparse(config, layer_id, is_nextn=is_nextn)

        if self.is_layer_sparse:
            moe_quant_config = moe_quant_config_override or quant_config
            moe = next(
                (moe for moe in MOES if not moe.config_disable_reasons(config, moe_quant_config)),
                DeepseekV2MoE,
            )
            self.mlp = moe(
                config=config,
                quant_config=moe_quant_config,
                prefix=add_prefix("mlp", prefix),
                layer_id=self.layer_id,
                alt_stream=alt_stream,
                is_nextn=is_nextn,
                reduce_results=False,
            )
        else:
            mlp_parallel_group = "replicated" if is_dense_ffn_fully_dp() else "tp"
            self.mlp = DeepseekV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                parallel_group=mlp_parallel_group,
                swiglu_limit=getattr(config, "swiglu_limit", None),
                reduce_results=False,
                allow_fused_down=False,
            )

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self._gfx95_quant_format = self._detect_gfx95_quant_format()

        # A subclass that brings its own norms builds the stages after them.
        if build_stages:
            self.attn_boundary, self.ffn_boundary = self._build_stages(
                input_layernorm=self.input_layernorm,
                post_attention_layernorm=self.post_attention_layernorm,
                qkv_latent_func=self.self_attn.prepare_qkv_latent,
            )


class DeepseekV2Model(deepseek_v2.DeepseekV2Model):  # type: ignore[misc]  # sglang's class
    """The model inside: the embedding, the decoder layers and the final norm. Its forward is sglang's."""

    def __init__(self, config: Any, quant_config: Any = None, prefix: str = "") -> None:
        # sglang's DeepseekV2Model.__init__, but for the class of the decoder layers
        torch.nn.Module.__init__(self)
        self.config = config
        self.use_dsa = is_deepseek_dsa(config)
        self.padding_id = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.first_k_dense_replace = config.first_k_dense_replace
        self.pp_group = get_parallel().pp_group

        if pp_stage_needs_embedding(self.pp_group, get_spec().speculative_algorithm):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                **get_embedding_tp_kwargs(),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.alt_stream = (
            torch.cuda.Stream()
            if (
                _is_cuda
                or _is_musa
                or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
                or envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
            )
            else None
        )

        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: DeepseekV2DecoderLayer(
                config=config,
                layer_id=idx,
                quant_config=quant_config,
                prefix=prefix,
                alt_stream=self.alt_stream,
                skip_rope=config.qk_rope_head_dim == 0,
            ),
            prefix=add_prefix("layers", prefix),
            offloader_kwargs={
                "submodule_accessor": lambda layer: (
                    layer.mlp.experts if isinstance(layer.mlp, DeepseekV2MoE) else layer.mlp
                ),
                "whitelist_param_names_creator": lambda module: (
                    [
                        "w13_weight",
                        "w2_weight",
                        # only for nvfp4
                        *(
                            [
                                "w13_blockscale_swizzled",
                                "w2_blockscale_swizzled",
                            ]
                            if hasattr(module, "w13_blockscale_swizzled")
                            else []
                        ),
                    ]
                    if isinstance(module, FusedMoE)
                    else []
                ),
            },
            stage_facts=lambda idx: DeepseekV2DecoderLayer.stage_facts(config, idx),
        )

        local_layer_ids = list(range(self.start_layer, self.end_layer))
        self.next_full_attention_layer_id = dict(itertools.pairwise(local_layer_ids))
        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer(return_tuple=True)

        self.gemm_output_zero_allocator_size = 0
        if (
            _use_aiter_gfx95
            and config.n_routed_experts == 256
            and getattr(self.embed_tokens, "embedding_dim", None) == 7168
        ):
            num_moe_layers = sum(
                [
                    1
                    for i in range(len(self.layers))
                    if isinstance(getattr(self.layers[i], "mlp", None), DeepseekV2MoE)
                ]
            )

            allocate_size = 0
            for i in range(len(self.layers)):
                if isinstance(getattr(self.layers[i], "mlp", None), DeepseekV2MoE):
                    # Keep the original deepep-class scope here and only add DeepEP v2,
                    # so unrelated backends' allocator sizing is unchanged.
                    is_a2a_moe = is_deepep_class_backend() or get_moe_a2a_backend().is_deepep_v2()
                    tp_size = 1 if is_a2a_moe else get_parallel().tp_size
                    intermediate_size = config.moe_intermediate_size * config.n_shared_experts
                    share_expert_output_size_per_partition = divide(intermediate_size * 2, tp_size)
                    allocate_size = share_expert_output_size_per_partition
                    break

            # sglang imports this one on the GPUs the condition above names only
            self.gemm_output_zero_allocator_size = deepseek_v2.get_dsv3_gemm_output_zero_allocator_size(
                config.n_routed_experts,
                num_moe_layers,
                allocate_size,
                getattr(self.embed_tokens, "embedding_dim", 0),
            )
        self.layers_to_capture = []  # type: ignore[var-annotated]  # as sglang has it
        self.enable_a2a_moe = (
            get_moe_a2a_backend().is_deepep()
            or get_moe_a2a_backend().is_ascend_ops()
            or get_moe_a2a_backend().is_mooncake()
            or get_moe_a2a_backend().is_deepep_v2()
        )

        # llama_4_scaling: for supporting Mistral-Large-3 model
        self.llama_4_scaling_config = getattr(config, "llama_4_scaling", None)

        from sglang.srt.layers.layer_boundary.fusions.cutedsl import install_cutedsl_fusion

        install_cutedsl_fusion(
            # PP pads self.layers with PPMissingLayer, which has no stage boundaries.
            # A pipeline exit completes any handoff before sending its tensors.
            self.layers[self.start_layer : self.end_layer],
            hidden_size=config.hidden_size,
            top_k=config.num_experts_per_tok,
            rms_epsilon=config.rms_norm_eps,
            # Only the dual-stream path hands off, which needs an unfused shared
            # expert; with V3/R1's default shared-experts fusion only AR + norm fuse.
            # A TP1 shared expert is added after the all-reduce and cannot move it.
            can_defer_finalize=lambda layer: (
                isinstance(layer.mlp, DeepseekV2MoE)
                and layer.mlp.experts.supports_deferred_finalize
                and layer.mlp.num_fused_shared_experts == 0
                and not layer.mlp._shared_expert_tp1
            ),
            label="DeepSeek-V3/GLM",
        )


# GLM-5.2 has the same architecture, so it is built of this class too.
@sgl_model(architecture="GlmMoeDsaForCausalLM", version="==1.0.0")
class GlmMoeDsaForCausalLM(glm4_moe.GlmMoeDsaForCausalLM):  # type: ignore[misc]  # sglang's class
    """What sglang builds for the architecture GlmMoeDsaForCausalLM."""

    def __init__(self, config: Any, quant_config: Any = None, prefix: str = "") -> None:
        # sglang's DeepseekV2ForCausalLM.__init__, which its GlmMoeDsaForCausalLM inherits, but for the
        # class of the model inside
        torch.nn.Module.__init__(self)

        # for quark model load
        # Fuse q_a_proj and kv_a_proj_with_mqa along output dimension when q_lora_rank is not None
        self.fuse_qkv_a_proj = hasattr(config, "q_lora_rank") and config.q_lora_rank is not None
        if self.fuse_qkv_a_proj:
            self.packed_modules_mapping["fused_qkv_a_proj_with_mqa"] = [
                "q_a_proj",
                "kv_a_proj_with_mqa",
            ]

        # Quant configs like Quark may rely on the model to provide fused-module
        # mappings so exclusion checks can unfuse derived names back to the
        # checkpoint's source layer names.
        if quant_config is not None:
            quant_config.update_packed_modules_mapping(self.packed_modules_mapping)

        self.pp_group = get_parallel().pp_group
        self.config = config
        self.quant_config = quant_config
        # The weight loader reads this after the build.
        self.num_fused_shared_experts = get_num_fused_shared_experts()
        self.use_dsa = is_deepseek_dsa(config)
        self.model = DeepseekV2Model(config, quant_config, prefix=add_prefix("model", prefix))

        if self.pp_group.is_last_rank:
            if self.pp_group.world_size == 1 and config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=add_prefix("lm_head", prefix),
                    use_attn_tp_group=get_parallel().enable_dp_lm_head,
                )
        else:
            # ranks other than the last rank will have a placeholder layer
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config)

        self._routed_experts_weights_of_layer = LazyValue(
            lambda: {
                layer_id: self.model.layers[layer_id].mlp.get_moe_weights()
                for layer_id in range(self.model.start_layer, self.model.end_layer)
                if isinstance(self.model.layers[layer_id].mlp, DeepseekV2MoE)
            }
        )
        self.capture_aux_hidden_states = False

        q_lora_rank = config.q_lora_rank if hasattr(config, "q_lora_rank") else None
        get_attn_tp_context().init_context(q_lora_rank, is_deepseek_dsa(config))

        self._log_what_is_built(config, quant_config)

    def _log_what_is_built(self, config: Any, quant_config: Any) -> None:
        """Logs each part left to sglang and why, then the AKLR classes in the model built."""
        if all(moe.config_disable_reasons(config, quant_config) for moe in MOES):
            for moe in MOES:
                logger.info(
                    "%s has sglang's MoE, not %s: %s",
                    type(self).__name__,
                    moe.__name__,
                    "; ".join(moe.config_disable_reasons(config, quant_config)),
                )
        inside = [module for module in self.modules() if module is not self]
        ours = Counter(
            type(module).__name__ for module in inside if type(module).__module__.startswith("aklr.")
        )
        built = ", ".join(f"{times} {name}" for name, times in sorted(ours.items()))
        logger.info("%s of AKLR is built with %s", type(self).__name__, built)


# what sglang's ModelRegistry reads of a model file: the classes it is to register, each for the
# architecture of its name
EntryClass = GlmMoeDsaForCausalLM
