# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark as AKLR builds it on AMD GPUs: the multimodal model vLLM registers, with the decoder layers of
its text model, and the DSpark draft model and its backbone.

They are built as vLLM 0.35.0 builds them (vllm/models/muse_spark/amd/multimodal.py, model.py and dspark.py),
but for the parts AKLR has a class of its own for. Such a part is AKLR's in a server the class supports, and
vLLM's in any other. The rest is vLLM's: the forwards and the loading of the weights.

vLLM registers no text-only Muse Spark architecture: its MuseSparkForCausalLM is built only as the base of
MuseSparkForConditionalGeneration, whose vision and audio towers are vLLM's here.
"""

from collections import Counter
from collections.abc import Sequence
from copy import copy
from typing import Any

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.online.lm_head import lm_head_padding_size, lm_head_quant_method
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE,
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.qwen3_dspark import DSparkConfidenceHead, DSparkMarkovHead
from vllm.model_executor.models.utils import get_draft_quant_config, maybe_prefix
from vllm.models.muse_spark.amd import dspark
from vllm.models.muse_spark.amd.dspark import (
    MuseSparkDSparkDecoderLayer,
    MuseSparkDSparkForCausalLM,
    MuseSparkDSparkModel,
)
from vllm.models.muse_spark.amd.model import MuseSparkDecoderLayer
from vllm.models.muse_spark.amd.multimodal import MuseSparkForConditionalGeneration
from vllm.models.muse_spark.amd.ops import fused_markov
from vllm.models.muse_spark.amd.ops.fused_markov_sampling import (
    MuseSparkFusedMarkov,
    use_fused_markov_sampling,
)
from vllm.models.muse_spark.common.layers import MuseSparkRMSNorm
from vllm.transformers_utils.configs.muse_spark import MuseSparkDSparkConfig

from aklr.core.logger import logger
from aklr.plugins.vllm.models import vllm_model
from aklr.plugins.vllm.models.muse_spark.failstop import raise_if_a_wait_gave_up
from aklr.plugins.vllm.models.muse_spark.layers.attention_boundary.layer import AklrMuseSparkDecoderLayer
from aklr.plugins.vllm.models.muse_spark.layers.attention_tail.layer import AklrMuseSparkTpDecoderLayer
from aklr.plugins.vllm.models.muse_spark.layers.dspark_boundary.layer import AklrMuseSparkDSparkBoundary
from aklr.plugins.vllm.models.muse_spark.layers.dspark_markov_sampling.layer import (
    AklrMuseSparkFusedMarkov,
)

# AKLR's decoder layers of the text model. A server is built with the first that has no reason against its
# config, else with vLLM's MuseSparkDecoderLayer.
DECODER_LAYERS = (AklrMuseSparkTpDecoderLayer, AklrMuseSparkDecoderLayer)


@vllm_model(architecture="MuseSparkForConditionalGeneration", version="==0.35.0")
class AklrMuseSparkForConditionalGeneration(MuseSparkForConditionalGeneration):  # type: ignore[misc]  # vLLM's
    """What vLLM builds for the architecture MuseSparkForConditionalGeneration: Muse Spark's text model with
    the vision and audio towers.
    """

    def _init_model(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[MuseSparkDecoderLayer] = MuseSparkDecoderLayer,
    ) -> nn.Module:
        """vLLM's MuseSparkForCausalLM._init_model, but for the class of the decoder layers."""
        if layer_type is not MuseSparkDecoderLayer:
            return super()._init_model(vllm_config, prefix, layer_type)
        layer_type = next(
            (layer for layer in DECODER_LAYERS if not layer.config_disable_reasons(vllm_config)), layer_type
        )
        model = self.model_cls(vllm_config=vllm_config, prefix=prefix, layer_type=layer_type)
        _log_what_is_built(model, vllm_config, DECODER_LAYERS, "MuseSparkDecoderLayer")
        return model

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """vLLM's, once a step: after the check of the kernels in which GPUs wait for one another."""
        raise_if_a_wait_gave_up()
        return super().compute_logits(hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """As compute_logits, for this GPU's columns of the vocabulary."""
        raise_if_a_wait_gave_up()
        return super().compute_logits_local(hidden_states)


@support_torch_compile
class AklrMuseSparkDSparkModel(MuseSparkDSparkModel):  # type: ignore[misc]  # vLLM's class
    """vLLM's backbone of the DSpark draft, compiled as vLLM compiles it, with each boundary between two
    sublayers AKLR's in the drafts AklrMuseSparkDSparkBoundary supports.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        # vLLM's MuseSparkDSparkModel.__init__, then the boundaries
        nn.Module.__init__(self)
        # DFlashQwen3Model.__init__ is skipped: its load_weights reads this
        # (the MXFP8 context K/V projection, which these BF16 layers lack).
        self._context_kv_proj = None
        # derived from the weights after loading, refilled in place on reloads
        self._stacked_kv_weight: torch.Tensor
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        if not isinstance(config, MuseSparkDSparkConfig):
            raise TypeError("MuseSparkDSparkModel requires MuseSparkDSparkConfig")
        self.config = config
        self.default_dtype = torch.get_default_dtype()
        self.vocab_size = config.vocab_size
        self.quant_config = get_draft_quant_config(vllm_config)
        self.use_aux_hidden_state = True
        self.target_layer_ids = tuple(config.target_layer_ids)
        # Avoid rerunning VllmConfig validation against the target's shared configs.
        draft_config = copy(vllm_config)
        draft_config.model_config = vllm_config.speculative_config.draft_model_config
        draft_config.quant_config = self.quant_config

        extra = vllm_config.additional_config
        if vllm_config.kernel_config.monokernel or (
            isinstance(extra, dict) and extra.get("decode_backend") == "latency_specialized"
        ):
            dspark.logger.warning_once(
                "The Muse Spark specialized decode (monokernel) is not supported "
                "on ROCm for the DSpark draft; the draft keeps its stock layers "
                "and Markov loop."
            )

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        self.mask_token_id = config.mask_token_id
        self.register_buffer(
            "mask_embedding",
            torch.zeros(config.hidden_size, dtype=vllm_config.model_config.dtype),
            persistent=False,
        )
        self.has_separate_mask_embedding = False
        self.fc = ReplicatedLinear(
            input_size=config.target_hidden_size * len(self.target_layer_ids),
            output_size=config.hidden_size,
            bias=False,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "fc"),
            return_bias=False,
        )
        self.hidden_norm = MuseSparkRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            has_weight=config.norm_affine,
            zero_centered_gamma=config.norm_zero_centered_gamma,
        )
        self.layers = nn.ModuleList(
            MuseSparkDSparkDecoderLayer(
                draft_config,
                prefix=maybe_prefix(prefix, f"layers.{layer_idx + start_layer_id}"),
            )
            for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = MuseSparkRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            has_weight=config.norm_affine,
            zero_centered_gamma=config.norm_zero_centered_gamma,
        )
        head_quantization = vllm_config.speculative_config.draft_lm_head_quantization
        self.markov_head = DSparkMarkovHead(
            config.vocab_size,
            config.draft_vocab_size,
            config.markov_rank,
            prefix=maybe_prefix(prefix, "markov_head"),
            quant_config=self.quant_config,
            # The Markov head is a second vocabulary head; quantize it like the
            # lm_head.
            quant_method=(None if head_quantization is None else lm_head_quant_method(head_quantization)),
        )
        self.confidence_head: DSparkConfidenceHead | None = None
        if config.enable_confidence_head:
            confidence_width = config.hidden_size + (
                config.markov_rank if config.confidence_head_with_markov else 0
            )
            self.confidence_head = DSparkConfidenceHead(
                confidence_width,
                prefix=maybe_prefix(prefix, "confidence_head"),
                bias=True,
                with_markov=config.confidence_head_with_markov,
            )
        # of each layer, the boundary after its attention and the one after its feed-forward; none in a draft
        # AKLR's boundary does not support
        self._boundaries: list[tuple[AklrMuseSparkDSparkBoundary, AklrMuseSparkDSparkBoundary]] = []
        reasons = AklrMuseSparkDSparkBoundary.config_disable_reasons(draft_config)
        if reasons:
            logger.info(
                "%s has vLLM's boundaries, not %s: %s",
                type(self).__name__,
                AklrMuseSparkDSparkBoundary.__name__,
                "; ".join(reasons),
            )
        else:
            following = [layer.self_attn.pre_qkv_proj_norm for layer in self.layers[1:]] + [self.norm]
            self._boundaries = [
                (
                    AklrMuseSparkDSparkBoundary(layer.post_attn_norm, layer.add_attn, layer.pre_ffn_norm),
                    AklrMuseSparkDSparkBoundary(layer.post_ffn_norm, layer.add_ffn, next_norm),
                )
                for layer, next_norm in zip(self.layers, following, strict=True)
            ]
            logger.info(
                "%s is built with %d %s",
                type(self).__name__,
                2 * len(self._boundaries),
                AklrMuseSparkDSparkBoundary.__name__,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """vLLM's forward, with the calls between two sublayers as one boundary."""
        if not self._boundaries:
            return super().forward(input_ids, positions, input_embeds)
        hidden_states = self.embed_input_ids(input_ids) if input_embeds is None else input_embeds
        stream = hidden_states.to(self.config.residual_dtype)
        sublayer_input = self.layers[0].self_attn.pre_qkv_proj_norm(
            stream.to(self.default_dtype), out_dtype=self.default_dtype
        )
        for layer, (after_attention, after_feed_forward) in zip(self.layers, self._boundaries, strict=True):
            attn_out = layer.self_attn(positions=positions, hidden_states=sublayer_input)
            sublayer_input, stream = after_attention(attn_out, stream)
            sublayer_input, stream = after_feed_forward(layer.feed_forward(sublayer_input), stream)
        return sublayer_input


@vllm_model(architecture="MuseSparkDSparkModel", version="==0.35.0")
class AklrMuseSparkDSparkForCausalLM(MuseSparkDSparkForCausalLM):  # type: ignore[misc]  # vLLM's class
    """What vLLM builds for the architecture MuseSparkDSparkModel, Muse Spark's DSpark draft model."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # vLLM's MuseSparkDSparkForCausalLM.__init__, but for the classes of the backbone and the sampler
        nn.Module.__init__(self)
        assert vllm_config.speculative_config is not None
        self.vllm_config = vllm_config
        # The draft-layer kernels under --monokernel (ROCm), set after loading.
        self.mono = None
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        target_layer_num = vllm_config.model_config.get_total_num_hidden_layers()
        self.model = AklrMuseSparkDSparkModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            start_layer_id=target_layer_num,
        )
        lm_head_quantization = vllm_config.speculative_config.draft_lm_head_quantization
        self.lm_head = ParallelLMHead(
            self.config.draft_vocab_size,
            self.config.hidden_size,
            padding_size=(
                DEFAULT_VOCAB_PADDING_SIZE
                if lm_head_quantization is None
                else lm_head_padding_size(get_tensor_model_parallel_world_size())
            ),
            prefix=maybe_prefix(prefix, "lm_head"),
            quant_method=(
                None if lm_head_quantization is None else lm_head_quant_method(lm_head_quantization)
            ),
        )
        self.logits_processor = LogitsProcessor(self.config.draft_vocab_size)
        self.target_vocab_size = vllm_config.model_config.get_vocab_size()
        self.draft_id_to_target_id = nn.Parameter(
            torch.zeros(self.config.draft_vocab_size, dtype=torch.long),
            requires_grad=False,
        )
        metap = self.config.metap
        if metap.use_metap and metap.router_has_one_inf_dim:
            width_mult = self.config.hidden_size / metap.base_width
            if metap.metap_mode == "mup":
                self.output_multiplier = width_mult**-1
            elif metap.metap_mode == "sp":
                self.output_multiplier = width_mult**-0.5
            else:
                raise ValueError(f"Unknown Metap mode {metap.metap_mode!r}")
        else:
            self.output_multiplier = 1.0
        self.output_soft_cap_temp = self.config.output_soft_cap_temp
        # With --monokernel on ROCm, a Markov round of the speculator's
        # sequential sampling is one launch. Batch-sharded sampling keeps its
        # own sharded loop.
        if (
            vllm_config.kernel_config.monokernel
            and not vllm_config.parallel_config.enable_batch_sharded_sampling
        ):
            self.sample_sequential = fused_markov.sample_sequential
        if use_fused_markov_sampling(vllm_config):
            draft_config = copy(vllm_config)
            draft_config.model_config = self.draft_model_config
            reasons = AklrMuseSparkFusedMarkov.config_disable_reasons(draft_config)
            if reasons:
                logger.info(
                    "%s has vLLM's MuseSparkFusedMarkov, not %s: %s",
                    type(self).__name__,
                    AklrMuseSparkFusedMarkov.__name__,
                    "; ".join(reasons),
                )
            fused = MuseSparkFusedMarkov(self) if reasons else AklrMuseSparkFusedMarkov(self)
            self.sample_sequential = fused.sample


def _log_what_is_built(
    model: nn.Module, vllm_config: VllmConfig, layer_types: Sequence[Any], vllm_layer: str
) -> None:
    """Logs why each of AKLR's layer classes is left out where vLLM's is built, then the AKLR classes in the
    model built, those of custom_ops/ and pluggable_layers/ among them.
    """
    if all(layer.config_disable_reasons(vllm_config) for layer in layer_types):
        for layer in layer_types:
            logger.info(
                "%s has vLLM's %s, not %s: %s",
                type(model).__name__,
                vllm_layer,
                layer.__name__,
                "; ".join(layer.config_disable_reasons(vllm_config)),
            )
    inside = [module for module in model.modules() if module is not model]
    ours = Counter(type(module).__name__ for module in inside if type(module).__module__.startswith("aklr."))
    built = ", ".join(f"{times} {name}" for name, times in sorted(ours.items()))
    logger.info("%s is built with %s", type(model).__name__, built)
