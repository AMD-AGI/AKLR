# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4 as AKLR builds it on AMD GPUs: the models vLLM registers for DeepseekV4ForCausalLM, for
DeepseekV4ForConditionalGeneration, which vLLM builds for a DeepseekV4ForCausalLM checkpoint whose config has
vision layers, and for the drafts DeepSeekV4MTPModel and DSparkDraftModel.

Each is built as vLLM 0.35.0 builds it, but for the parts AKLR has a class of its own for, AKLR's in a
server the class supports and vLLM's in any other: the shared expert of each MoE in the decoder layers of
the language model and of the drafts (text.py, mtp.py, dspark.py), and the vision tower (vision/tower.py)
and the aligner. The language model inside DeepseekV4ForConditionalGeneration is the one registered for
DeepseekV4ForCausalLM, so AKLR's. The rest is vLLM's: the forwards and the loading of the weights.
"""

from collections import Counter

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.utils import WeightsMapper, init_vllm_registered_model, maybe_prefix
from vllm.models.deepseek_v4.amd.dspark import DSparkDeepseekV4ForCausalLM
from vllm.models.deepseek_v4.amd.model import DeepseekV4ForCausalLM
from vllm.models.deepseek_v4.amd.mtp import DeepSeekV4MTP
from vllm.models.deepseek_v4.common.vision import DeepseekV4Aligner, DeepseekV4ViT
from vllm.models.deepseek_v4.common.vl_model import (
    DeepseekV4ForConditionalGeneration,
    _make_deepseek_v4_vl_weights_mapper,
)
from vllm.models.deepseek_v4.quant_config import align_mtp_quant_config

from aklr.core.logger import logger
from aklr.plugins.vllm.models import vllm_model
from aklr.plugins.vllm.models.deepseek_v4.dspark import AklrDSparkDeepseekV4Model
from aklr.plugins.vllm.models.deepseek_v4.mtp import AklrDeepSeekV4MultiTokenPredictor
from aklr.plugins.vllm.models.deepseek_v4.text import AklrDeepseekV4Model, log_what_is_built
from aklr.plugins.vllm.models.deepseek_v4.vision.aligner.layer import AklrDeepseekV4Aligner
from aklr.plugins.vllm.models.deepseek_v4.vision.mlp.layer import AklrDeepseekV4VisionMLP
from aklr.plugins.vllm.models.deepseek_v4.vision.patch_embed.layer import AklrDeepseekV4PatchEmbed
from aklr.plugins.vllm.models.deepseek_v4.vision.rms_norm.layer import AklrDeepseekV4RMSNorm
from aklr.plugins.vllm.models.deepseek_v4.vision.tower import AklrDeepseekV4ViT, chosen_class

# AKLR's classes of the tower and the aligner, each built where the server's config has no reason against it
BLOCKS = (AklrDeepseekV4PatchEmbed, AklrDeepseekV4RMSNorm, AklrDeepseekV4VisionMLP, AklrDeepseekV4Aligner)


@vllm_model(architecture="DeepseekV4ForCausalLM", version="==0.35.0")
class AklrDeepseekV4ForCausalLM(DeepseekV4ForCausalLM):  # type: ignore[misc]  # vLLM's class
    """What vLLM builds for the architecture DeepseekV4ForCausalLM. vLLM's __init__ builds the model inside
    of model_cls.
    """

    model_cls = AklrDeepseekV4Model


@vllm_model(architecture="DeepSeekV4MTPModel", version="==0.35.0")
class AklrDeepSeekV4MTP(DeepSeekV4MTP):  # type: ignore[misc]  # vLLM's class
    """What vLLM builds for the MTP draft of DeepSeek-V4, the architecture DeepSeekV4MTPModel."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's DeepSeekV4MTP.__init__, but for the class of the predictor
        nn.Module.__init__(self)
        self.config = vllm_config.model_config.hf_config
        self.quant_config = vllm_config.quant_config
        align_mtp_quant_config(self.quant_config, self.config)
        self.model = AklrDeepSeekV4MultiTokenPredictor(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if any(
            getattr(
                layer.mtp_block.ffn,  # type: ignore[union-attr]  # torch types a submodule Tensor | Module
                "is_fused_shared_expert_enabled",
                False,
            )
            for layer in self.model.layers.values()
        ):
            raise NotImplementedError(
                "DeepSeek-V4 MTP fused shared experts are not supported yet; please open an issue."
            )
        log_what_is_built(self, vllm_config)


@vllm_model(architecture="DSparkDraftModel", version="==0.35.0")
class AklrDSparkDeepseekV4ForCausalLM(DSparkDeepseekV4ForCausalLM):  # type: ignore[misc]  # vLLM's class
    """What vLLM builds for the DSpark draft of DeepSeek-V4, the architecture DSparkDraftModel."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's DSparkDeepseekV4ForCausalLM.__init__, but for the class of the model inside
        nn.Module.__init__(self)
        assert vllm_config.speculative_config is not None
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        self.model = AklrDSparkDeepseekV4Model(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        # Assigned by load_dspark_model from the target. Avoid a transient
        # full-vocabulary allocation during DSpark startup.
        self.lm_head: nn.Module | None = None
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        log_what_is_built(self, vllm_config)


@vllm_model(architecture="DeepseekV4ForConditionalGeneration", version="==0.35.0")
class AklrDeepseekV4ForConditionalGeneration(DeepseekV4ForConditionalGeneration):  # type: ignore[misc]  # vLLM's
    """What vLLM builds for the architecture DeepseekV4ForConditionalGeneration."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's DeepseekV4ForConditionalGeneration.__init__, but for the classes of the tower and the aligner
        super(DeepseekV4ForConditionalGeneration, self).__init__()
        model_config = vllm_config.model_config
        config = model_config.hf_config
        self.config = config
        self.multimodal_config = model_config.multimodal_config
        assert self.multimodal_config is not None

        image_enabled = (
            config.vision_n_layers > 0 and self.multimodal_config.get_limit_per_prompt("image") > 0
        )
        with self._mark_tower_model(vllm_config, {"image"}):
            self.vision: DeepseekV4ViT | None = None
            self.aligner: DeepseekV4Aligner | None = None
            self.image_start: nn.Parameter | None = None
            self.image_end: nn.Parameter | None = None
            self.image_newline: nn.Parameter | None = None
            self.image_pad: nn.Parameter | None = None
            if image_enabled:
                self.vision = AklrDeepseekV4ViT(config, vllm_config=vllm_config)
                self.aligner = chosen_class(AklrDeepseekV4Aligner, DeepseekV4Aligner, vllm_config)(config)
                for name in (
                    "image_start",
                    "image_end",
                    "image_newline",
                    "image_pad",
                ):
                    setattr(
                        self,
                        name,
                        nn.Parameter(torch.empty(config.hidden_size, dtype=torch.float32)),
                    )
                self.vision.to(dtype=model_config.dtype)
                self.aligner.to(dtype=model_config.dtype)
                if self.multimodal_config.mm_device_do_normalize:
                    self.vision.enable_mm_device_normalize()

        with self._mark_language_model(vllm_config):
            # The arch convertor routes any config with a vision tower to
            # this wrapper class; mark the copy handed to the text backbone
            # so it resolves to DeepseekV4ForCausalLM instead of recursing
            # (with_hf_config deepcopies the config, the marker survives).
            config._dsv4_vl_inner = True
            try:
                self.language_model = init_vllm_registered_model(
                    vllm_config=vllm_config,
                    hf_config=config,
                    prefix=maybe_prefix(prefix, "language_model"),
                    architectures=["DeepseekV4ForCausalLM"],
                )
            finally:
                del config._dsv4_vl_inner
        # The outer mapper (see load_weights) fully resolves HF names into
        # this wrapper's namespace before AutoWeightsLoader strips the
        # "language_model." prefix and delegates to the child's load_weights,
        # so the child's own mapper must be a no-op. Its suffix rules are not
        # idempotent (e.g. "lm_head.weight".endswith("head.weight") would
        # re-fire "head.weight" -> "lm_head.weight").
        text_mapper = self.language_model.hf_to_vllm_mapper
        self.language_model.hf_to_vllm_mapper = WeightsMapper()
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

        self.hf_to_vllm_mapper = _make_deepseek_v4_vl_weights_mapper(text_mapper, image_enabled)
        if image_enabled:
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
        assert self.vision is not None and self.aligner is not None  # called once both are built
        modules = [*self.vision.modules(), *self.aligner.modules()]
        ours = Counter(
            type(module).__name__ for module in modules if type(module).__module__.startswith("aklr.")
        )
        built = ", ".join(f"{times} {name}" for name, times in sorted(ours.items()))
        logger.info("%s's vision tower and aligner are built with %s", type(self).__name__, built)
