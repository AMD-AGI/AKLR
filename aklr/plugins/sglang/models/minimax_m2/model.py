# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M2 as AKLR builds it on AMD GPUs: the class sglang registers for the architecture, the model
inside it and its decoder layers.

They are built as sglang 1.0.0 builds them (sglang/srt/models/minimax_m2.py), but for the MoE, which AKLR
has classes of its own for. The MoE is AKLR's where a class supports the model's config, and sglang's
elsewhere. The rest is sglang's: the forwards and the loading of the weights.

Each class here has the name of sglang's class it is built in place of, as sglang goes by a class's name in
places: a model class is registered for the architecture of its name.
"""

from collections import Counter
from functools import partial
from typing import Any

import torch
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layer_boundary import append_stages
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from sglang.srt.models import minimax_m2
from sglang.srt.models.minimax_m2 import MiniMaxM2Attention, MiniMaxM2MoE
from sglang.srt.runtime_context import get_parallel

from aklr.core.logger import logger
from aklr.plugins.sglang.models import sgl_model
from aklr.plugins.sglang.models.minimax_m2.moe.layer import AklrMiniMaxM2MoEFp8, AklrMiniMaxM2MoEMxfp4

# AKLR's MoEs, one for each format of the experts' weights. A model is built with the first that has no
# reason against its config, else with sglang's.
MOES = (AklrMiniMaxM2MoEFp8, AklrMiniMaxM2MoEMxfp4)


class MiniMaxM2DecoderLayer(minimax_m2.MiniMaxM2DecoderLayer):  # type: ignore[misc]  # sglang's class
    """A decoder layer: its attention, its MoE and its two norms. Its forward is sglang's."""

    def __init__(self, config: Any, layer_id: int, quant_config: Any = None, prefix: str = "") -> None:
        # sglang's MiniMaxM2DecoderLayer.__init__, but for the class of the MoE
        torch.nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.layer_id = layer_id

        attn, ffn = self.stage_facts(config, layer_id)
        self.is_layer_sparse = ffn.sparse

        self.self_attn = MiniMaxM2Attention(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )

        moe = next(
            (moe for moe in MOES if not moe.config_disable_reasons(config, quant_config)), MiniMaxM2MoE
        )
        self.block_sparse_moe = moe(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("block_sparse_moe", prefix),
        )

        self.input_layernorm = RMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))

        self.attn_boundary, self.ffn_boundary = append_stages(
            (attn, self.input_layernorm),
            (ffn, self.post_attention_layernorm),
        )


class MiniMaxM2Model(minimax_m2.MiniMaxM2Model):  # type: ignore[misc]  # sglang's class
    """The model inside: the embedding, the decoder layers and the last norm. Its forward is sglang's."""

    def __init__(self, config: Any, quant_config: Any = None, prefix: str = "") -> None:
        # sglang's MiniMaxM2Model.__init__, but for the class of the decoder layers
        torch.nn.Module.__init__(self)

        self.padding_idx = getattr(config, "pad_token_id", 0)
        self.vocab_size = config.vocab_size
        self.pp_group = get_parallel().pp_group

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            use_attn_tp_group=is_dp_attention_enabled(),
        )

        def layer_fn(idx: int, prefix: str) -> torch.nn.Module:
            return MiniMaxM2DecoderLayer(
                config=config,
                layer_id=idx,
                quant_config=quant_config,
                prefix=prefix,
            )

        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            layer_fn,
            prefix=add_prefix("layers", prefix),
            stage_facts=partial(MiniMaxM2DecoderLayer.stage_facts, config),
        )
        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer(return_tuple=True)

        # For EAGLE3 support
        self.layers_to_capture: list[int] = []


@sgl_model(architecture="MiniMaxM2ForCausalLM", version="==1.0.0")
class MiniMaxM2ForCausalLM(minimax_m2.MiniMaxM2ForCausalLM):  # type: ignore[misc]  # sglang's class
    """What sglang builds for the architecture MiniMaxM2ForCausalLM."""

    def __init__(self, config: Any, quant_config: Any = None, prefix: str = "") -> None:
        # sglang's MiniMaxM2ForCausalLM.__init__, but for the class of the model inside
        torch.nn.Module.__init__(self)

        self.config = config
        self.quant_config = quant_config

        self.model = MiniMaxM2Model(config, quant_config, prefix=add_prefix("model", prefix))

        if get_parallel().pp_group.is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=None,
                prefix=add_prefix("lm_head", prefix),
            )
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config)
        self.pp_group = get_parallel().pp_group

        # For EAGLE3
        self.capture_aux_hidden_states = False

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
EntryClass = MiniMaxM2ForCausalLM
