# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3 as AKLR builds it on AMD GPUs: the model vLLM registers, the model inside it and its decoder
layers, and the MTP draft vLLM builds of the same checkpoint, whose layer is such a decoder layer.

They are built as vLLM 0.35.0 builds them (vllm/models/deepseek_v32/amd/model.py and amd/mtp.py), but for
the parts AKLR has a class of its own for. Such a part is AKLR's in a server the class supports, and
vLLM's in any other. With --monokernel the model hands its decode steps to its mono kernel (mono/spec.py).
The rest is vLLM's: the other forwards and the loading of the weights.
"""

from collections import Counter
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_rank
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.deepseek_mtp import SharedHead
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
    pp_topk_buffers,
)
from vllm.models.deepseek_v32.amd.model import (
    DeepseekV32DecoderLayer,
    DeepseekV32ForCausalLM,
    DeepseekV32Model,
)
from vllm.models.deepseek_v32.amd.mtp import (
    DeepseekV32MTP,
    DeepseekV32MultiTokenPredictor,
    DeepseekV32MultiTokenPredictorLayer,
)
from vllm.models.deepseek_v32.amd.rocm import DeepseekV32MLAAttention
from vllm.platforms import current_platform

from aklr.core.logger import logger
from aklr.plugins.vllm.models import vllm_model
from aklr.plugins.vllm.models.glm53.layers.mlp.layer import AklrGlm53MLPFp8
from aklr.plugins.vllm.models.glm53.layers.moe.layer import AklrGlm53MoEFp8, AklrGlm53MoEMxfp4
from aklr.plugins.vllm.models.glm53.mono import spec as mono_spec

# AKLR's MoEs, one for each format of the experts' weights. A server is built with the first that has no
# reason against its config, else with vLLM's.
MOES = (AklrGlm53MoEFp8, AklrGlm53MoEMxfp4)


class AklrGlm53DecoderLayer(DeepseekV32DecoderLayer):  # type: ignore[misc]  # vLLM's class
    """A decoder layer: its attention, its MoE or dense MLP, and its two norms. Its forward is vLLM's."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        config: Any = None,
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        # vLLM's DeepseekV32DecoderLayer.__init__, but for the classes of the MoE and the dense MLP
        torch.nn.Module.__init__(self)

        if config is None:
            config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.hidden_size = config.hidden_size
        moe_layer_freq = getattr(config, "moe_layer_freq", 1)
        layer_idx = int(prefix.split(sep=".")[-1])
        self.layer_idx = layer_idx
        self.use_mha = False

        self.self_attn = DeepseekV32MLAAttention(
            vllm_config=vllm_config,
            config=config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
        )

        self.zero_mlp_output = False
        if (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % moe_layer_freq == 0
        ):
            moe = next((moe for moe in MOES if not moe.config_disable_reasons(vllm_config)), DeepseekV2MoE)
            self.mlp = moe(
                config=config,
                parallel_config=parallel_config,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
            moe_cfg = self.mlp.experts.moe_config
            pc = moe_cfg.moe_parallel_config
            # Validated on MoRI only. DeepEP, pplx and the other combines
            # keep the previous always-skip behavior.
            if pc.use_mori_epv1_kernels or pc.use_mori_epv2_kernels:
                # Combine is already all-reduced; the next fused norm sums TP.
                self.zero_mlp_output = get_tensor_model_parallel_rank() > 0
            else:
                moe_cfg.skip_final_all_reduce = True
        else:
            mlp = DeepseekV2MLP if AklrGlm53MLPFp8.config_disable_reasons(vllm_config) else AklrGlm53MLPFp8
            self.mlp = mlp(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                reduce_results=False,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)


class AklrGlm53Model(DeepseekV32Model):  # type: ignore[misc]  # vLLM's class
    """The model inside: the embedding, the decoder layers and the final norm.

    vLLM has no entry for a plugin's mono kernel, as sglang has. So with --monokernel this class does that
    entry's work (mono/spec.py): it refuses a server the mono kernel cannot run, has the mono kernel built
    once the weights are loaded, and hands it the steps it supports.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's DeepseekV32Model.__init__, but for the class of the decoder layers
        torch.nn.Module.__init__(self)

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.device = current_platform.device_type

        self.vocab_size = config.vocab_size
        self.is_v32 = True
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=self.device,
        )

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: AklrGlm53DecoderLayer(
                vllm_config=vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
            ),
            prefix=f"{prefix}.layers",
        )

        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            DeepseekV2MoE,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.pp_buffers = pp_topk_buffers(config, self.topk_indices_buffer, range(config.num_hidden_layers))
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size, self.pp_buffers
        )

        self.aux_hidden_state_layers = tuple[int, ...]()
        self.num_redundant_experts = vllm_config.parallel_config.eplb_config.num_redundant_experts

        self.monokernel = vllm_config.kernel_config.monokernel  # --monokernel
        # set once the weights are loaded (process_weights_after_loading)
        self.mono: mono_spec.MonoRunner | None = None
        if self.monokernel:
            reasons = mono_spec.config_disable_reasons(vllm_config)
            if reasons:
                raise ValueError("--monokernel cannot run this setup: " + "; ".join(reasons))
        self._log_what_is_built(vllm_config)

    def process_weights_after_loading(self) -> None:
        """vLLM calls this once the model's weights are loaded and processed."""
        if self.monokernel:
            self.mono = mono_spec.build(self)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> Any:
        if self.mono is not None and self.mono.supports_step(positions, inputs_embeds):
            return self.mono.forward(input_ids, positions, intermediate_tensors, inputs_embeds)
        return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)

    def _log_what_is_built(self, vllm_config: VllmConfig) -> None:
        """Logs each part left to vLLM and why, then the AKLR classes in the model built, those of
        custom_ops/ and pluggable_layers/ among them.
        """
        if all(moe.config_disable_reasons(vllm_config) for moe in MOES):
            for moe in MOES:
                logger.info(
                    "%s has vLLM's MoE, not %s: %s",
                    type(self).__name__,
                    moe.__name__,
                    "; ".join(moe.config_disable_reasons(vllm_config)),
                )
        mlp_reasons = AklrGlm53MLPFp8.config_disable_reasons(vllm_config)
        if mlp_reasons:
            logger.info(
                "%s has vLLM's dense MLP, not %s: %s",
                type(self).__name__,
                AklrGlm53MLPFp8.__name__,
                "; ".join(mlp_reasons),
            )
        inside = [module for module in self.modules() if module is not self]
        ours = Counter(
            type(module).__name__ for module in inside if type(module).__module__.startswith("aklr.")
        )
        built = ", ".join(f"{times} {name}" for name, times in sorted(ours.items()))
        logger.info("%s is built with %s", type(self).__name__, built)


# GLM-5.2 has the same architecture, so it is built of this class too.
@vllm_model(architecture="GlmMoeDsaForCausalLM", version="==0.35.0")
class AklrGlm53ForCausalLM(DeepseekV32ForCausalLM):  # type: ignore[misc]  # vLLM's class
    """What vLLM builds for the architecture GlmMoeDsaForCausalLM."""

    model_cls = AklrGlm53Model


class AklrGlm53MultiTokenPredictorLayer(DeepseekV32MultiTokenPredictorLayer):  # type: ignore[misc]  # vLLM's class
    """An MTP layer: its norms, projection, shared head and decoder layer. Its forward is vLLM's."""

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        # vLLM's DeepseekV32MultiTokenPredictorLayer.__init__, but for the class of the decoder layer
        torch.nn.Module.__init__(self)
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        quant_config = vllm_config.quant_config

        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = torch.nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)

        topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=current_platform.device_type,
        )
        self.shared_head = SharedHead(config=config, prefix=prefix, quant_config=quant_config)
        self.mtp_block = AklrGlm53DecoderLayer(
            vllm_config,
            prefix,
            config=config,
            topk_indices_buffer=topk_indices_buffer,
        )


class AklrGlm53MultiTokenPredictor(DeepseekV32MultiTokenPredictor):  # type: ignore[misc]  # vLLM's class
    """The MTP layers, the embedding and the logits processor. Its forward and logits are vLLM's."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's DeepseekV32MultiTokenPredictor.__init__, but for the class of the MTP layers
        torch.nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = config.num_nextn_predict_layers
        self.layers = torch.nn.ModuleDict(
            {
                str(idx): AklrGlm53MultiTokenPredictorLayer(vllm_config, f"{prefix}.layers.{idx}")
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


# vLLM builds this architecture for the MTP draft of a GLM-5.2 or GLM-5.3 checkpoint, and of a DeepSeek-V3.2
# one (config/speculative.py). AKLR's blocks in its decoder layer each check the server's config as in the
# model: a DeepSeek-V3.2 draft, routed by 8 groups, gets vLLM's MoE.
@vllm_model(architecture="DeepseekV32MTPModel", version="==0.35.0")
class AklrGlm53MTP(DeepseekV32MTP):  # type: ignore[misc]  # vLLM's class
    """What vLLM builds for the architecture DeepseekV32MTPModel. Its forward, logits and weight loading are
    vLLM's.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's DeepseekV32MTP.__init__, but for the class of the predictor inside
        super(DeepseekV32MTP, self).__init__()
        self.config = vllm_config.model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.model = AklrGlm53MultiTokenPredictor(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.set_moe_parameters()
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], self.config.hidden_size
        )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            DeepseekV2MoE,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )
