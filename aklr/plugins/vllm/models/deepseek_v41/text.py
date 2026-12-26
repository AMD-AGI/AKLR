# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DeepSeek-V4.1 language model, as AKLR builds it on AMD GPUs: the language model, its model inside,
the decoder layers and their MoEs, built as vLLM 0.35.0 builds them (vllm/models/deepseek_v41/amd/model.py)
but for the shared expert of each MoE, AKLR's in a server it supports (layers/shared_expert/). The DSpark
draft builds its layers of these classes too (dspark.py). The forwards and the loading of the weights are
vLLM's.

vLLM's MoE of DeepSeek-V4.1 builds the shared expert in the __init__ of the MoE of DeepSeek-V4 it reuses,
which it calls through super(). AklrDeepseekV41MoE puts AklrDeepseekV4MoEOfV41, that __init__ but for the
class of the shared expert, after vLLM's MoE of DeepSeek-V4.1 among its bases, so that super() there calls
it: vLLM's __init__ of DeepSeek-V4.1 runs as it is.
"""

import copy
import typing
from collections import Counter
from functools import partial
from itertools import islice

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
from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.triton import MHC_POST_COLLAPSE_RMS_NORM_KERNEL
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.utils import resolve_layer_fused_shared_expert
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.mhc import (
    HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM,
    MHCPostOp,
    MHCPreDelayedOp,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.utils import PPMissingLayer, extract_layer_index, make_layers
from vllm.models.deepseek_v4.amd.mega_moe import DeepseekV4AiterMegaMoEExperts
from vllm.models.deepseek_v4.amd.model import (
    DeepseekV4HeterogeneousSharedRoutedExperts,
    DeepseekV4MLP,
    _validate_aiter_mega_moe_config,
)
from vllm.models.deepseek_v4.amd.model import DeepseekV4MoE as DeepseekV4MoEBase
from vllm.models.deepseek_v4.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID
from vllm.models.deepseek_v4.common.spec_decode import needs_mtp_hidden_buffer
from vllm.models.deepseek_v41.amd.engram import RocmEngram
from vllm.models.deepseek_v41.amd.mhc import (
    MHC_SEAM_MIN_TOKENS,
    MHCOverlapStream,
    mhc_pre_delayed_seam,
    supports_mhc_overlap,
    supports_mhc_seam,
)
from vllm.models.deepseek_v41.amd.model import (
    DeepseekV4DecoderLayer,
    DeepseekV4Model,
    DeepseekV4MoE,
    DeepseekV41LLMForCausalLM,
    _select_dsv4_attn_cls,
    _use_sequence_parallel,
    _validate_pcp_config,
)
from vllm.models.deepseek_v41.amd.mono_decode import MonoDecodeLayer
from vllm.models.deepseek_v41.common.engram import (
    Engram,
    EngramLayout,
    NgramHashState,
    can_share_engram_tables,
)
from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
from vllm.utils.torch_utils import aux_stream

from aklr.core.logger import logger as aklr_logger
from aklr.plugins.vllm.models.deepseek_v41.layers.shared_expert.layer import AklrDeepseekV41SharedExpert
from aklr.plugins.vllm.models.deepseek_v41.vision.tower import chosen_class

logger = init_logger(__name__)  # the copied constructors log as vLLM's do


class AklrDeepseekV4MoEOfV41(DeepseekV4MoEBase):  # type: ignore[misc]  # vLLM's class
    """The part of a DeepSeek-V4.1 MoE that vLLM's MoE of DeepSeek-V4 builds: its gate, its routed experts
    and its shared expert. Built only as a base of AklrDeepseekV41MoE.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        fuse_heterogeneous_shared_expert: bool = False,
    ) -> None:
        # vLLM's DeepseekV4MoE.__init__ of DeepSeek-V4, but for the class of the shared expert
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

            shared_expert = chosen_class(AklrDeepseekV41SharedExpert, DeepseekV4MLP, vllm_config)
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


class AklrDeepseekV41MoE(DeepseekV4MoE, AklrDeepseekV4MoEOfV41):  # type: ignore[misc]  # vLLM's class
    """A decoder layer's MoE: vLLM's MoE of DeepSeek-V4.1, whose __init__ builds the rest through
    AklrDeepseekV4MoEOfV41's. Its forwards are vLLM's.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        use_sequence_parallel: bool = False,
    ) -> None:
        # vLLM's DeepseekV4MoE.__init__ of DeepSeek-V4.1 as it is, under its own signature; its super() is
        # AklrDeepseekV4MoEOfV41
        DeepseekV4MoE.__init__(self, vllm_config, prefix=prefix, use_sequence_parallel=use_sequence_parallel)


class AklrDeepseekV41DecoderLayer(DeepseekV4DecoderLayer):  # type: ignore[misc]  # vLLM's class
    """A decoder layer: its engram, its attention, its MoE, its two norms and its mHC weights. Its forwards
    are vLLM's.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
        candidate_block_buffer: torch.Tensor | None = None,
        engram_layout: EngramLayout | None = None,
        mhc_overlap: MHCOverlapStream | None = None,
    ) -> None:
        # vLLM's DeepseekV4DecoderLayer.__init__ of DeepSeek-V4.1, but for the class of the MoE
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        self.mhc_overlap = mhc_overlap
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)

        self.engram: Engram | None = None
        if engram_layout is not None:
            layer_id = extract_layer_index(prefix)
            if layer_id in engram_layout.layer_ids:
                self.engram = RocmEngram(
                    config,
                    vllm_config.quant_config,
                    engram_layout,
                    engram_layout.layer_ids.index(layer_id),
                    use_sequence_parallel=self.use_sequence_parallel,
                    prefix=f"{prefix}.engram",
                )

        self.rms_norm_eps = config.rms_norm_eps
        self.attn = _select_dsv4_attn_cls(vllm_config)(
            vllm_config,
            prefix=f"{prefix}.attn",
            topk_indices_buffer=topk_indices_buffer,
            aux_stream_list=aux_stream_list,
            candidate_block_buffer=candidate_block_buffer,
        )
        if self.use_sequence_parallel:
            self.attn.wo_b.reduce_results = False
        self.ffn = AklrDeepseekV41MoE(
            vllm_config,
            prefix=f"{prefix}.ffn",
            use_sequence_parallel=self.use_sequence_parallel,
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
        self.hc_attn_fn_broadcast: torch.Tensor | None = None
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
        self.mhc_pre_delayed = MHCPreDelayedOp()
        self.mhc_post = MHCPostOp()
        if mhc_overlap is not None:
            MHC_POST_COLLAPSE_RMS_NORM_KERNEL.register_warmup(
                hidden_size=self.hidden_size, weight_dtype=self.ffn_norm.weight.dtype
            )
        # Where aiter's fused seam kernel runs (gfx950), it folds the following
        # attn_norm / ffn_norm into its collapse, so the separate norms are
        # skipped for the seams it takes.
        self.fuse_seam_norm = HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM
        # Mega-MHC runs those seams in one launch from packed copies of the fn
        # weights. Its scratch is per stream and must exist before capture,
        # which DBO's ubatch streams do not guarantee.
        self.use_mega_mhc = (
            self.fuse_seam_norm
            and self.hc_mult == 4
            and not vllm_config.parallel_config.use_ubatching
            and bool(rocm_aiter_ops.is_mega_mhc_available())
        )
        self.hc_attn_fn_packed: torch.Tensor | None = None
        self.hc_ffn_fn_packed: torch.Tensor | None = None
        # Set at load: whether the attention / FFN seam also writes its layer
        # input as MXFP8 for the first GEMM (fused_wqa_wkv / shared gate_up).
        self.attn_seam_mxfp8 = False
        self.ffn_seam_mxfp8 = False
        # On gfx942, seams with a post block run as one AITER call
        # from MHC_SEAM_MIN_TOKENS tokens.
        self.mhc_seam = (
            partial(mhc_pre_delayed_seam, self.mhc_pre_delayed)
            if not self.fuse_seam_norm and supports_mhc_seam(self.hidden_size, self.hc_mult)
            else None
        )
        if self.mhc_seam is not None:
            logger.info_once(
                "mhc_seam: aiter mhc_fused_post_pre_delayed from %d tokens",
                MHC_SEAM_MIN_TOKENS,
            )
        # Decode steps of an eligible layer may run as the mono decode layer.
        self.mono = MonoDecodeLayer.create(self, vllm_config)
        if self.mono is not None and self.mono.ffn_only:
            # A decode step hands wo_b's TP partial to the FFN launch; forward
            # reduces it on the others.
            self.attn.wo_b.reduce_results = False


class AklrDeepseekV41Model(DeepseekV4Model):  # type: ignore[misc]  # vLLM's class
    """The model inside: the embedding, the decoder layers, the final norm and the mHC weights. Its forwards
    and its loading of the weights are vLLM's.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's DeepseekV4Model.__init__ of DeepSeek-V4.1, but for the class of the decoder layers
        nn.Module.__init__(self)

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.parallel_config = vllm_config.parallel_config
        _validate_pcp_config(vllm_config)
        self.use_mega_moe = vllm_config.kernel_config.moe_backend == "aiter_mega_moe"
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)
        if self.use_mega_moe and not vllm_config.parallel_config.enable_expert_parallel:
            raise NotImplementedError(
                "DeepSeek V4 MegaMoE currently requires expert parallel. "
                "Enable it with --enable-expert-parallel, or pick a different "
                "moe backend."
            )
        self.vocab_size = config.vocab_size
        self.hc_eps = config.hc_eps
        self.hc_mult = config.hc_mult
        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps

        # Three aux streams: one per non-default input GEMM in
        # DeepseekV4Attention._run_parallel_input_projections
        # (compressor kv_score, indexer.weights_proj). fused_wqa_wkv stays on
        # the default stream.
        aux_stream_list = [torch.cuda.Stream() for _ in range(3)]
        mhc_overlap = MHCOverlapStream() if supports_mhc_overlap(vllm_config) else None

        # Reserved topk indices buffer for all Indexer layers to reuse.
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
        )

        # Two-level candidate filtering: the indexer at
        # candidate_source_layer_id publishes the top candidate blocks of
        # compressed positions here; later ratio-1 indexers (24/28/32/36)
        # mask their scores with it.
        candidate_source_layer = getattr(config, "candidate_source_layer_id", -1)
        candidate_topk_blocks = getattr(config, "candidate_topk_blocks", 0)
        if candidate_source_layer >= 0 and candidate_topk_blocks > 0:
            self.candidate_block_buffer: torch.Tensor | None = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                candidate_topk_blocks,
                dtype=torch.int32,
            )
        else:
            self.candidate_block_buffer = None

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.engram_layout = EngramLayout.from_config(config)
        self.engram_dp_shared_memory = False
        if self.engram_layout is not None:
            engram_config = vllm_config.engram_config
            if engram_config is not None and engram_config.dp_shared_memory:
                engram_config.dp_shared_memory = can_share_engram_tables(self.engram_layout)
                self.engram_dp_shared_memory = engram_config.dp_shared_memory

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: AklrDeepseekV41DecoderLayer(
                vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                aux_stream_list=aux_stream_list,
                candidate_block_buffer=self.candidate_block_buffer,
                engram_layout=self.engram_layout,
                mhc_overlap=mhc_overlap,
            ),
            prefix=f"{prefix}.layers",
        )
        engram = next(
            (
                layer.engram
                for layer in islice(self.layers, self.start_layer, self.end_layer)
                if getattr(layer, "engram", None) is not None
            ),
            None,
        )
        if engram is not None:
            # Shared host tables and GPU peer reads look up only local tokens.
            self.engram_dp_shared_memory = engram.embed_tokens.dp_size == 1

        # Config flag is the switch. On ROCm, attention forces
        # swa_cache_layer.bounded_replay off unless the CDNA version
        # is compatible.
        self.decoder_replay_layers: DecoderReplayLayers | None = None
        self.decoder_replay_start = self.end_layer
        cut = max(config.kv_source_layer_ids)
        if (
            vllm_config.cache_config.swa_bounded_replay
            and cut < self.end_layer - 1
            and self._decoder_replay_supported(vllm_config, cut)
        ):
            assert self.layers[cut].attn.compress_ratio <= 1
            # The last KV source writes every row's KV, then replays.
            self.decoder_replay_start = cut
            # The attention metadata keys the replay layers read.
            metadata_prefixes: set[str] = set()
            for layer in islice(self.layers, cut, self.end_layer):
                attn = typing.cast(DeepseekV4DecoderLayer, layer).attn
                metadata_prefixes.add(attn.swa_cache_layer.prefix)
                if attn.compressed_cache_prefix is not None:
                    metadata_prefixes.add(attn.compressed_cache_prefix)
                if attn.indexer is not None:
                    metadata_prefixes.add(attn.indexer.k_cache.prefix)
            self.decoder_replay_layers = DecoderReplayLayers(
                config.sliding_window,
                self._run_replay_layers,
                self.layers[cut].write_kv,
                metadata_prefixes,
                self.layers[cut].attn.swa_cache_layer.prefix,
                lambda: any(i < cut for i in self.aux_hidden_state_layers),
            )
            logger.info_once(
                "Decoder SWA bounded replay: in eager prefill steps, layer %d "
                "writes its KV for every token, and the rest of it and layers "
                "%d-%d run on each request's last %d tokens only.",
                cut,
                cut + 1,
                self.end_layer - 1,
                config.sliding_window,
            )

        # The n-gram hash needs a slot-keyed rolling store of compressed ids
        # (chunked prefill / decode lookback); key it off the first local
        # layer's sliding-window KV cache. Only PP ranks owning an engram
        # layer need it.
        self.engram_hash: NgramHashState | None = None
        self.engram_swa_prefix: str | None = None
        if self.engram_layout is not None:
            local_engram = any(
                isinstance(layer, DeepseekV4DecoderLayer) and layer.engram is not None
                for layer in islice(self.layers, self.start_layer, self.end_layer)
            )
            if local_engram:
                first_layer = next(iter(islice(self.layers, self.start_layer, self.end_layer)))
                swa_cache_module = first_layer.attn.swa_cache_layer
                self.engram_hash = NgramHashState(vllm_config, self.engram_layout, swa_cache_module)
                self.engram_swa_prefix = swa_cache_module.prefix

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, self.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.mhc_post = MHCPostOp()

        spec_config = vllm_config.speculative_config
        if get_pp_group().is_last_rank and needs_mtp_hidden_buffer(spec_config):
            self._mtp_hidden_buffer: torch.Tensor | None = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.hc_dim,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None
        log_what_is_built(self, vllm_config)


class AklrDeepseekV41LLMForCausalLM(DeepseekV41LLMForCausalLM):  # type: ignore[misc]  # vLLM's class
    """The language model inside DeepseekV41ForCausalLM. vLLM's __init__ builds the model inside of
    model_cls.
    """

    model_cls = AklrDeepseekV41Model


def log_what_is_built(model: nn.Module, vllm_config: VllmConfig) -> None:
    """Logs why the shared experts are vLLM's, if they are, then the AKLR classes model is built with, those
    of custom_ops/ and pluggable_layers/ among them.
    """
    reasons = AklrDeepseekV41SharedExpert.config_disable_reasons(vllm_config)
    if reasons:
        aklr_logger.info(
            "%s has vLLM's shared experts, not AklrDeepseekV41SharedExpert: %s",
            type(model).__name__,
            "; ".join(reasons),
        )
    ours = Counter(
        type(module).__name__ for module in model.modules() if type(module).__module__.startswith("aklr.")
    )
    built = ", ".join(f"{times} {name}" for name, times in sorted(ours.items()))
    aklr_logger.info("%s is built with %s", type(model).__name__, built)
