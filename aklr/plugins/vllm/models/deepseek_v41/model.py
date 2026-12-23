# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1 as AKLR builds it on AMD GPUs: the models vLLM registers for DeepseekV41ForCausalLM, its
vision tower and aligner around the language model DeepseekV41LLMForCausalLM, and for the draft
DSparkV41DraftModel.

Each is built as vLLM 0.35.0 builds it (vllm/models/deepseek_v41/amd/vl_model.py, dspark.py), but for the
parts AKLR has a class of its own for, AKLR's in a server the class supports and vLLM's in any other: the
vision tower (vision/tower.py) and the aligner, and the shared expert of each MoE in the decoder layers of
the language model and of the draft (text.py, dspark.py). The rest is vLLM's: the forwards, the encoder CUDA
graphs and the loading of the weights.
"""

from collections import Counter

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
from vllm.model_executor.models.vision import is_vit_use_data_parallel
from vllm.models.deepseek_v4.common.vision import DeepseekV4Aligner
from vllm.models.deepseek_v41.amd.dspark import DSparkDeepseekV4ForCausalLM
from vllm.models.deepseek_v41.amd.model import _linear_scale_param_name, _use_sequence_parallel
from vllm.models.deepseek_v41.amd.vl_model import DeepseekV41ForCausalLM, _make_deepseek_v4_vl_weights_mapper

from aklr.core.logger import logger
from aklr.plugins.vllm.models import vllm_model
from aklr.plugins.vllm.models.deepseek_v41.dspark import AklrDSparkV41DeepseekV4Model
from aklr.plugins.vllm.models.deepseek_v41.text import AklrDeepseekV41LLMForCausalLM, log_what_is_built
from aklr.plugins.vllm.models.deepseek_v41.vision.aligner.layer import AklrDeepseekV41Aligner
from aklr.plugins.vllm.models.deepseek_v41.vision.mlp.layer import AklrDeepseekV41VisionMLP
from aklr.plugins.vllm.models.deepseek_v41.vision.patch_embed.layer import AklrDeepseekV41PatchEmbed
from aklr.plugins.vllm.models.deepseek_v41.vision.rms_norm.layer import AklrDeepseekV41RMSNorm
from aklr.plugins.vllm.models.deepseek_v41.vision.tower import AklrDeepseekV41ViT, chosen_class

# AKLR's classes of the tower and the aligner, each built where the server's config has no reason against it
BLOCKS = (AklrDeepseekV41PatchEmbed, AklrDeepseekV41RMSNorm, AklrDeepseekV41VisionMLP, AklrDeepseekV41Aligner)


@vllm_model(architecture="DeepseekV41ForCausalLM", version="==0.35.0")
class AklrDeepseekV41ForCausalLM(DeepseekV41ForCausalLM):  # type: ignore[misc]  # vLLM's class
    """What vLLM builds for the architecture DeepseekV41ForCausalLM."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's DeepseekV41ForCausalLM.__init__, but for the classes of the tower, the aligner and the
        # language model
        super(DeepseekV41ForCausalLM, self).__init__()
        model_config = vllm_config.model_config
        config = model_config.hf_config
        self.config = config
        self.multimodal_config = model_config.multimodal_config
        assert self.multimodal_config is not None

        # The tower is always built; _mark_tower_model stubs it out
        # (StageMissingLayer, weights skipped) when the image limit is 0.
        with self._mark_tower_model(vllm_config, {"image"}):
            self.use_data_parallel = is_vit_use_data_parallel(config.vision_n_heads)
            self.vision = AklrDeepseekV41ViT(config, vllm_config=vllm_config)
            self.aligner = chosen_class(AklrDeepseekV41Aligner, DeepseekV4Aligner, vllm_config)(config)
            self.image_start = nn.Parameter(torch.empty(config.hidden_size, dtype=torch.float32))
            self.image_end = nn.Parameter(torch.empty(config.hidden_size, dtype=torch.float32))
            self.image_newline = nn.Parameter(torch.empty(config.hidden_size, dtype=torch.float32))
            self.vision.to(dtype=model_config.dtype)
            self.aligner.to(dtype=model_config.dtype)
            if self.multimodal_config.mm_device_do_normalize:
                self.vision.enable_mm_device_normalize()

        with self._mark_language_model(vllm_config):
            self.language_model = AklrDeepseekV41LLMForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
        # The outer mapper (see load_weights) fully resolves HF names into
        # this wrapper's namespace before AutoWeightsLoader strips the
        # "language_model." prefix and delegates to the child's load_weights,
        # so the child's own mapper must be a no-op. Its suffix rules are not
        # idempotent (e.g. "lm_head.weight".endswith("head.weight") would
        # re-fire "head.weight" -> "lm_head.weight").
        self.language_model.hf_to_vllm_mapper = WeightsMapper()
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

        expert_dtype = getattr(config, "expert_dtype", "fp4")
        self.hf_to_vllm_mapper = _make_deepseek_v4_vl_weights_mapper(
            expert_dtype, _linear_scale_param_name(vllm_config, expert_dtype)
        )
        self._log_what_is_built(vllm_config)

    def _log_what_is_built(self, vllm_config: VllmConfig) -> None:
        """Logs each of AKLR's classes left out and why, then the AKLR classes in the tower and the aligner
        built, those of custom_ops/ and pluggable_layers/ among them.
        """
        for block in BLOCKS:
            reasons = block.config_disable_reasons(vllm_config)
            if reasons:
                logger.info(
                    "%s has vLLM's class, not %s: %s", type(self).__name__, block.__name__, "; ".join(reasons)
                )
        modules = [*self.vision.modules(), *self.aligner.modules()]
        ours = Counter(
            type(module).__name__ for module in modules if type(module).__module__.startswith("aklr.")
        )
        built = ", ".join(f"{times} {name}" for name, times in sorted(ours.items()))
        logger.info("%s's vision tower and aligner are built with %s", type(self).__name__, built)


@vllm_model(architecture="DSparkV41DraftModel", version="==0.35.0")
class AklrDSparkV41DeepseekV4ForCausalLM(DSparkDeepseekV4ForCausalLM):  # type: ignore[misc]  # vLLM's class
    """What vLLM builds for the DSpark draft of DeepSeek-V4.1, the architecture DSparkV41DraftModel."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's DSparkDeepseekV4ForCausalLM.__init__ of DeepSeek-V4.1, but for the class of the model inside
        nn.Module.__init__(self)
        assert vllm_config.speculative_config is not None
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.use_mega_moe = vllm_config.kernel_config.moe_backend == "aiter_mega_moe"
        self.linear_scale_name = _linear_scale_param_name(
            vllm_config, getattr(self.config, "expert_dtype", "fp4")
        )
        self.pad_shared_expert = getattr(
            self.quant_config, "weight_block_size", None
        ) is not None and not _use_sequence_parallel(vllm_config)
        self.model = AklrDSparkV41DeepseekV4Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        # Shared with the target (aliased by the speculator's load utility).
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        log_what_is_built(self, vllm_config)
