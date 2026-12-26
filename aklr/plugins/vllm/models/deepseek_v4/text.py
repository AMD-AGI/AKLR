# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DeepSeek-V4 language model inside, as AKLR builds it on AMD GPUs: the model, its decoder layers and
their MoEs, built as vLLM 0.35.0 builds them (vllm/models/deepseek_v4/amd/model.py) but for the shared
expert of each MoE, AKLR's in a server it supports (layers/shared_expert/). The MTP and DSpark drafts build
their layers of these classes too (mtp.py, dspark.py). The forwards and the loading of the weights are
vLLM's.
"""

import copy
from collections import Counter
from typing import Any

import torch
import vllm.envs as envs
from torch import nn
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.utils import resolve_layer_fused_shared_expert
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.mhc import (
    HAS_AITER_MHC,
    HAS_TILELANG_MHC,
    HCHeadOp,
    MHCFusedPostPreOp,
    MHCPostOp,
    MHCPreOp,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    extract_layer_index,
    get_fused_shared_expert_layers,
    make_layers,
)
from vllm.models.deepseek_v4.amd.mega_moe import DeepseekV4AiterMegaMoEExperts
from vllm.models.deepseek_v4.amd.model import (
    _AITER_MHC_FUSED_RMSNORM_SIZES,
    DeepseekV4DecoderLayer,
    DeepseekV4HeterogeneousSharedRoutedExperts,
    DeepseekV4MLP,
    DeepseekV4Model,
    DeepseekV4MoE,
    _heterogeneous_shared_expert_enabled,
    _validate_aiter_mega_moe_config,
)
from vllm.models.deepseek_v4.amd.mono_decode import MonoDecodeLayer
from vllm.models.deepseek_v4.amd.rocm import DeepseekV4ROCMAiterMLAAttention
from vllm.models.deepseek_v4.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID
from vllm.models.deepseek_v4.common.spec_decode import needs_mtp_hidden_buffer
from vllm.platforms import current_platform
from vllm.utils.torch_utils import aux_stream

from aklr.core.logger import logger
from aklr.plugins.vllm.models.deepseek_v4.layers.shared_expert.layer import AklrDeepseekV4SharedExpert


def chosen_class(aklr_class: Any, vllm_class: type, vllm_config: VllmConfig) -> type:
    """aklr_class where it has no reason against the server's config, else vllm_class."""
    return vllm_class if aklr_class.config_disable_reasons(vllm_config) else aklr_class


class AklrDeepseekV4MoE(DeepseekV4MoE):  # type: ignore[misc]  # vLLM's class
    """A decoder layer's MoE: its gate, its routed experts and its shared expert. Its forwards are vLLM's."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        fuse_heterogeneous_shared_expert: bool = False,
    ) -> None:
        # vLLM's DeepseekV4MoE.__init__, but for the class of the shared expert
        nn.Module.__init__(self)

        self.tp_size = get_tensor_model_parallel_world_size()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.prefix = prefix

        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.hidden_size = config.hidden_size

        self.n_routed_experts = config.n_routed_experts
        self.n_activated_experts = config.num_experts_per_tok
        self.moe_intermediate_size = config.moe_intermediate_size
        self.swiglu_limit = config.swiglu_limit
        self.renormalize = config.norm_topk_prob
        self.scoring_func = getattr(config, "scoring_func", "sqrtsoftplus")

        self.gate = GateLinear(
            input_size=config.hidden_size,
            output_size=config.n_routed_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )

        self.gate.e_score_correction_bias = None
        self.gate.tid2eid = None
        self.gate.bias_vl = None
        self.image_sentinel_lo = IMAGE_SENTINEL_BASE_ID if getattr(config, "vision_n_layers", 0) > 0 else 0
        num_hash_layers = getattr(config, "num_hash_layers", None)  # Set by V4.1
        if num_hash_layers is None:
            num_hash_layers = config.mlp_layer_types.count("hash_moe")
        is_hash_moe = extract_layer_index(prefix) < num_hash_layers
        self.hash_indices_dtype = torch.int32
        if is_hash_moe:
            # hash MoE doesn't use e_score_correction_bias
            # Use randint instead of empty to avoid garbage values causing
            # invalid memory access in dummy mode (--load-format="dummy")
            self.gate.tid2eid = nn.Parameter(
                torch.randint(
                    0,
                    config.n_routed_experts,
                    (config.vocab_size, config.num_experts_per_tok),
                    dtype=self.hash_indices_dtype,
                ),
                requires_grad=False,
            )
        if getattr(config, "topk_method", None) == "noaux_tc" and (
            not is_hash_moe or getattr(config, "vision_n_layers", 0) > 0
        ):
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )

        if getattr(config, "vision_n_layers", 0) > 0:
            self.gate.bias_vl = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )

        self.n_shared_experts = config.n_shared_experts

        self.fuse_heterogeneous_shared_expert = fuse_heterogeneous_shared_expert
        self.is_fused_shared_expert_enabled = False
        if getattr(config, "n_shared_experts", None) and not self.fuse_heterogeneous_shared_expert:
            # Fused shared experts are not supported under data parallelism:
            # the fused path cannot load the FP8 shared expert into the MXFP4
            # routed slot. Fail fast with an actionable message.
            if (
                not vllm_config.parallel_config.enable_expert_parallel
                and vllm_config.parallel_config.data_parallel_size > 1
                and rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()
            ):
                raise ValueError(
                    "DeepSeek-V4 fused shared experts "
                    "(VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1) are not "
                    "supported with data parallelism "
                    "(data_parallel_size > 1). Set "
                    "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0 to run the "
                    "shared expert as an unfused FP8 MLP."
                )
            self.is_fused_shared_expert_enabled = resolve_layer_fused_shared_expert(
                quant_config, prefix, disable_under_ep=True
            )

        self.use_mega_moe = vllm_config.kernel_config.moe_backend == "aiter_mega_moe"
        fuse_mega_moe_shared_expert = (
            self.use_mega_moe
            and config.n_shared_experts == 1
            and resolve_layer_fused_shared_expert(quant_config, prefix, moe_backend="aiter_mega_moe")
        )
        shared_quant_config = quant_config
        if fuse_mega_moe_shared_expert:
            # MegaMoE requantizes the checkpoint weights itself.
            assert quant_config is not None
            shared_quant_config = copy.copy(quant_config)
            shared_quant_config.online_quantization_config = None

        if config.n_shared_experts is None or self.is_fused_shared_expert_enabled:
            self.shared_experts = None
        else:
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts

            shared_expert = chosen_class(AklrDeepseekV4SharedExpert, DeepseekV4MLP, vllm_config)
            self.shared_experts = shared_expert(
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=config.hidden_act,
                swiglu_limit=self.swiglu_limit,
                quant_config=shared_quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )

        self.tp_rank = get_tensor_model_parallel_rank()
        assert config.n_routed_experts % self.tp_size == 0

        self.n_local_experts = config.n_routed_experts // self.tp_size
        self.experts_start_idx = self.tp_rank * self.n_local_experts
        self.experts_end_idx = self.experts_start_idx + self.n_local_experts

        if self.use_mega_moe:
            parallel_config = vllm_config.parallel_config
            _validate_aiter_mega_moe_config(vllm_config, self.supports_eplb)
            ep_size = get_ep_group().world_size
            self.n_logical_experts = config.n_routed_experts
            self.n_redundant_experts = (
                parallel_config.eplb_config.num_redundant_experts if parallel_config.enable_eplb else 0
            )
            self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
            if self.n_physical_experts % ep_size != 0:
                raise ValueError(
                    f"AITER MegaMoE needs n_physical_experts="
                    f"{self.n_physical_experts} divisible by ep_size={ep_size}; "
                    "adjust num_redundant_experts."
                )
            self.n_local_physical_experts = self.n_physical_experts // ep_size
            self.experts = DeepseekV4AiterMegaMoEExperts(
                vllm_config,
                num_experts=self.n_physical_experts,
                num_logical_experts=self.n_logical_experts,
                top_k=config.num_experts_per_tok,
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size,
                swiglu_limit=self.swiglu_limit,
                fuse_shared_expert=fuse_mega_moe_shared_expert,
                prefix=f"{prefix}.experts",
            )
            self.shared_experts_stream = (
                aux_stream()
                if self.shared_experts is not None
                and not self.experts.fuse_shared_expert
                and not envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM
                else None
            )
            self.shared_experts_events = (
                (torch.cuda.Event(), torch.cuda.Event()) if self.shared_experts_stream is not None else None
            )
            return

        fuse_shared_into_routed = self.is_fused_shared_expert_enabled or self.fuse_heterogeneous_shared_expert
        self.experts = FusedMoEFactory(
            shared_experts=(None if fuse_shared_into_routed else self.shared_experts),
            n_shared_experts=(config.n_shared_experts if fuse_shared_into_routed else None),
            fuse_shared_experts=fuse_shared_into_routed,
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            intermediate_pad=self.experts_intermediate_pad,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=self.scoring_func,
            routed_scaling_factor=self.routed_scaling_factor,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            hash_indices_table=self.gate.tid2eid,
            bias_vl=self.gate.bias_vl,
            image_sentinel_lo=self.image_sentinel_lo,
            swiglu_limit=self.swiglu_limit,
            router_logits_dtype=torch.float32,
            routed_experts_cls=(
                DeepseekV4HeterogeneousSharedRoutedExperts if self.fuse_heterogeneous_shared_expert else None
            ),
            routed_experts_args=(
                {
                    "shared_expert": self.shared_experts,
                    "shared_expert_id": config.n_routed_experts,
                }
                if self.fuse_heterogeneous_shared_expert
                else None
            ),
        )


class AklrDeepseekV4DecoderLayer(DeepseekV4DecoderLayer):  # type: ignore[misc]  # vLLM's class
    """A decoder layer: its attention, its MoE, its two norms and its mHC weights. Its forwards are vLLM's."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
        fuse_heterogeneous_shared_expert: bool = False,
    ) -> None:
        # vLLM's DeepseekV4DecoderLayer.__init__, but for the class of the MoE
        nn.Module.__init__(self)

        # Lazy import to avoid top-level tilelang dependency.
        # Registers both torch.ops.vllm.mhc_pre and mhc_post
        import vllm.model_executor.layers.mhc  # noqa: F401 - imported for its registration of the mhc ops

        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size

        self.rms_norm_eps = config.rms_norm_eps
        self.attn = DeepseekV4ROCMAiterMLAAttention(
            vllm_config,
            prefix=f"{prefix}.attn",
            topk_indices_buffer=topk_indices_buffer,
            aux_stream_list=aux_stream_list,
        )
        self.ffn = AklrDeepseekV4MoE(
            vllm_config,
            prefix=f"{prefix}.ffn",
            fuse_heterogeneous_shared_expert=fuse_heterogeneous_shared_expert,
        )

        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.ffn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.hc_post_alpha = 2.0
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.hidden_size
        self.hc_attn_fn = nn.Parameter(
            torch.empty(
                (mix_hc, hc_dim),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_fn = nn.Parameter(
            torch.empty(
                (mix_hc, hc_dim),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_base = nn.Parameter(
            torch.empty(
                mix_hc,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_base = nn.Parameter(
            torch.empty(
                mix_hc,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_scale = nn.Parameter(
            torch.empty(
                3,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.empty(
                3,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.mhc_pre = MHCPreOp()
        self.mhc_post = MHCPostOp()
        self.mhc_fused_post_pre = MHCFusedPostPreOp()
        # AITER mhc kernels (pre/post/fused) require hc_mult == 4.
        use_aiter_mhc = HAS_AITER_MHC and self.hidden_size % 256 == 0 and self.hc_mult == 4
        # Prefer AITER fused post+pre when eligible; otherwise TileLang.
        self.use_fused_mhc = use_aiter_mhc or HAS_TILELANG_MHC
        # Fold attn/ffn RMSNorm into MHC only when the active backend's
        # fused-rmsnorm path supports this hidden size.
        if use_aiter_mhc:
            self.fuse_mhc_rmsnorm = self.hidden_size in _AITER_MHC_FUSED_RMSNORM_SIZES
        else:
            self.fuse_mhc_rmsnorm = HAS_TILELANG_MHC and self.use_fused_mhc
        # Decode steps of an eligible layer may run as the mono decode layer.
        self.mono = MonoDecodeLayer.create(self, vllm_config)


class AklrDeepseekV4Model(DeepseekV4Model):  # type: ignore[misc]  # vLLM's class
    """The model inside: the embedding, the decoder layers, the final norm and the mHC head. Its forwards
    and its loading of the weights are vLLM's.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's DeepseekV4Model.__init__, but for the class of the decoder layers
        nn.Module.__init__(self)

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.vocab_size = config.vocab_size
        self.hc_eps = config.hc_eps
        self.hc_mult = config.hc_mult
        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps

        aux_stream_list = [torch.cuda.Stream() for _ in range(3)]

        self.device = current_platform.device_type
        # Reserved topk indices buffer for all Indexer layers to reuse.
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

        self.fuse_heterogeneous_shared_expert = _heterogeneous_shared_expert_enabled(vllm_config)
        self.use_mega_moe = vllm_config.kernel_config.moe_backend == "aiter_mega_moe"
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: AklrDeepseekV4DecoderLayer(
                vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                aux_stream_list=aux_stream_list,
                fuse_heterogeneous_shared_expert=(self.fuse_heterogeneous_shared_expert),
            ),
            prefix=f"{prefix}.layers",
        )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            DeepseekV4MoE,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, self.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.hc_head_fn = nn.Parameter(
            torch.empty(
                self.hc_mult,
                self.hc_dim,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_head_base = nn.Parameter(
            torch.empty(
                self.hc_mult,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_head_scale = nn.Parameter(
            torch.empty(1, dtype=torch.float32),
            requires_grad=False,
        )
        self.hc_head_op = HCHeadOp()
        spec_config = vllm_config.speculative_config
        if get_pp_group().is_last_rank and needs_mtp_hidden_buffer(spec_config):
            self._mtp_hidden_buffer: torch.Tensor | None = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.hc_dim,
                dtype=vllm_config.model_config.dtype,
                device=self.device,
            )
        else:
            self._mtp_hidden_buffer = None
        log_what_is_built(self, vllm_config)


def log_what_is_built(model: nn.Module, vllm_config: VllmConfig) -> None:
    """Logs why the shared experts are vLLM's, if they are, then the AKLR classes model is built with, those
    of custom_ops/ and pluggable_layers/ among them.
    """
    reasons = AklrDeepseekV4SharedExpert.config_disable_reasons(vllm_config)
    if reasons:
        logger.info(
            "%s has vLLM's shared experts, not AklrDeepseekV4SharedExpert: %s",
            type(model).__name__,
            "; ".join(reasons),
        )
    ours = Counter(
        type(module).__name__ for module in model.modules() if type(module).__module__.startswith("aklr.")
    )
    built = ", ".join(f"{times} {name}" for name, times in sorted(ours.items()))
    logger.info("%s is built with %s", type(model).__name__, built)
