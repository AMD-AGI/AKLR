# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DeepSeek-V4 MTP draft inside, as AKLR builds it on AMD GPUs: the predictor and its layers, built as
vLLM 0.35.0 builds them (vllm/models/deepseek_v4/amd/mtp.py) but for the decoder layer of each, AKLR's
(text.py). The forwards and the loading of the weights are vLLM's.
"""

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mhc import HCHeadOp
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.deepseek_mtp import SharedHead
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.deepseek_v4.amd.mtp import DeepSeekV4MultiTokenPredictor, DeepSeekV4MultiTokenPredictorLayer
from vllm.models.deepseek_v4.common.ops.fused_mtp_input_rmsnorm import (
    _FUSED_MTP_INPUT_RMSNORM_KERNEL,
    _MTP_SHARED_HEAD_RMSNORM_KERNEL,
)
from vllm.platforms import current_platform

from aklr.plugins.vllm.models.deepseek_v4.text import AklrDeepseekV4DecoderLayer


class AklrDeepSeekV4MultiTokenPredictorLayer(DeepSeekV4MultiTokenPredictorLayer):  # type: ignore[misc]  # vLLM's
    """An MTP layer: its norms, its projections, its mHC head, its shared head and its decoder layer. Its
    forward is vLLM's.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
    ) -> None:
        nn.Module.__init__(self)

        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        quant_config = vllm_config.quant_config
        self.rms_norm_eps = config.rms_norm_eps

        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # V4 keeps e_ and h_ proj separate (with fp8 linear quant) rather than
        # fusing them the way V3 does with eh_proj.
        self.e_proj = ReplicatedLinear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.e_proj",
        )
        self.h_proj = ReplicatedLinear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.h_proj",
        )

        self.hc_eps = config.hc_eps
        self.hc_mult = config.hc_mult
        self.hc_dim = self.hc_mult * config.hidden_size
        self.hc_head_fn = nn.Parameter(
            torch.empty(self.hc_mult, self.hc_dim, dtype=torch.float32),
            requires_grad=False,
        )
        self.hc_head_base = nn.Parameter(
            torch.empty(self.hc_mult, dtype=torch.float32),
            requires_grad=False,
        )
        self.hc_head_scale = nn.Parameter(
            torch.empty(1, dtype=torch.float32),
            requires_grad=False,
        )

        self.shared_head = SharedHead(config=config, prefix=prefix, quant_config=quant_config)
        self.mtp_block = AklrDeepseekV4DecoderLayer(
            vllm_config,
            prefix,
            topk_indices_buffer=topk_indices_buffer,
            aux_stream_list=aux_stream_list,
        )

        self.hc_head_op = HCHeadOp()

        if vllm_config.kernel_config.enable_jit_warmup:
            _FUSED_MTP_INPUT_RMSNORM_KERNEL.register_warmup()
            _MTP_SHARED_HEAD_RMSNORM_KERNEL.register_warmup()


class AklrDeepSeekV4MultiTokenPredictor(DeepSeekV4MultiTokenPredictor):  # type: ignore[misc]  # vLLM's class
    """The MTP predictor: its layers, its embedding and its logits. Its forwards are vLLM's."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's DeepSeekV4MultiTokenPredictor.__init__, but for the class of its layers
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = config.num_nextn_predict_layers
        self.device = current_platform.device_type

        topk_tokens = config.index_topk
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            topk_tokens,
            dtype=torch.int32,
            device=self.device,
        )

        # Three aux streams shared across all MTP layers, mirroring
        # DeepseekV4Model. ROCm runs the same work serially for now.
        aux_stream_list = None if current_platform.is_rocm() else [torch.cuda.Stream() for _ in range(3)]

        # to map the exact layer index from weights
        self.layers = torch.nn.ModuleDict(
            {
                str(idx): AklrDeepSeekV4MultiTokenPredictorLayer(
                    vllm_config,
                    self.topk_indices_buffer,
                    f"{prefix}.layers.{idx}",
                    aux_stream_list=aux_stream_list,
                )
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
