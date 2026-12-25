# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8-Flash-Next as AKLR builds it on AMD GPUs: the classes sglang registers for the architecture and for
its draft, the models inside them and their two kinds of decoder layer.

They are sglang 1.0.0's (qwen4_exp.py and, for the draft, qwen4_exp_mtp.py in sglang/srt/models), each told
the class of the next by the way sglang leaves for it: language_model_cls, decoder_layer_types. sglang leaves
none for the parts of a layer, so a layer is built whole by sglang, and a part AKLR has a class of its own for
then takes the place of sglang's: the MoE, the gated DeltaNet, the gated residuals. The sparse attention is a
method of sglang's layer, so its layer is a subclass. A part is AKLR's where its class supports the model's
config, and sglang's elsewhere. The rest is sglang's.

Each class here has the name of sglang's class it is built in place of, as sglang goes by a class's name in
places: a model class is registered for the architecture of its name.
"""

from collections import Counter
from typing import Any

import torch
from sglang.srt.layers.hyperconnection import GatedResidual
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.models import qwen4_exp, qwen4_exp_mtp

from aklr.core.logger import logger
from aklr.plugins.sglang.models import sgl_model
from aklr.plugins.sglang.models.qwen38_flash_next.gdn.layer import AklrQwen38GatedDeltaNet
from aklr.plugins.sglang.models.qwen38_flash_next.hyper_connection.layer import AklrQwen38HyperConnection
from aklr.plugins.sglang.models.qwen38_flash_next.moe.layer import AklrQwen38MoEMxfp4
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.layer import AklrQwen38QsaLayer

# AKLR's classes for the parts of a layer that sglang has as modules
PARTS = (AklrQwen38MoEMxfp4, AklrQwen38GatedDeltaNet, AklrQwen38HyperConnection)


class Qwen4ExpLinearDecoderLayer(qwen4_exp.Qwen4ExpLinearDecoderLayer):  # type: ignore[misc]  # sglang's class
    """sglang's layer of linear attention, with AKLR's parts."""

    def __init__(
        self, config: Any, layer_id: int, quant_config: Any = None, *args: Any, **kwargs: Any
    ) -> None:
        super().__init__(config, layer_id, quant_config, *args, **kwargs)
        _replace_moe(self, config, quant_config)
        _replace_gdn(self, config, quant_config)
        _replace_residuals(self, config, quant_config)


class Qwen4ExpAttentionDecoderLayer(AklrQwen38QsaLayer):
    """sglang's layer of sparse attention, with AKLR's attention and parts."""

    def __init__(
        self, config: Any, layer_id: int, quant_config: Any = None, *args: Any, **kwargs: Any
    ) -> None:
        super().__init__(config, layer_id, quant_config, *args, **kwargs)
        _replace_moe(self, config, quant_config)
        _replace_residuals(self, config, quant_config)


LAYERS = {
    "attention": Qwen4ExpAttentionDecoderLayer,
    "full_attention": Qwen4ExpAttentionDecoderLayer,
    "linear_attention": Qwen4ExpLinearDecoderLayer,
}


class Qwen4ExpModel(qwen4_exp.Qwen4ExpModel):  # type: ignore[misc]  # sglang's class
    """The draft's model, of the decoder layers above."""

    decoder_layer_types = LAYERS

    def __init__(self, config: Any, quant_config: Any = None, *args: Any, **kwargs: Any) -> None:
        super().__init__(config, quant_config, *args, **kwargs)
        _replace_residuals(self, config, quant_config)  # the mix after the last layer


class Qwen4ExpVLModel(qwen4_exp.Qwen4ExpVLModel):  # type: ignore[misc]  # sglang's class
    """The target's model, of the decoder layers above."""

    decoder_layer_types = LAYERS

    def __init__(self, config: Any, quant_config: Any = None, *args: Any, **kwargs: Any) -> None:
        super().__init__(config, quant_config, *args, **kwargs)
        _replace_residuals(self, config, quant_config)  # the mix after the last layer


@sgl_model(architecture="Qwen4ExpForConditionalGeneration", version="==1.0.0")
class Qwen4ExpForConditionalGeneration(qwen4_exp.Qwen4ExpForConditionalGeneration):  # type: ignore[misc]  # sglang's class
    """What sglang builds for the architecture Qwen4ExpForConditionalGeneration."""

    def __init__(
        self,
        config: Any,
        quant_config: Any = None,
        prefix: str = "",
        language_model_cls: type = Qwen4ExpVLModel,
    ) -> None:
        super().__init__(config, quant_config, prefix, language_model_cls)
        _log_what_is_built(self, config.text_config, quant_config)


@sgl_model(architecture="Qwen4ExpForCausalLMMTP", version="==1.0.0")
class Qwen4ExpForCausalLMMTP(qwen4_exp_mtp.Qwen4ExpForCausalLMMTP):  # type: ignore[misc]  # sglang's class
    """What sglang builds for the draft of speculative decoding, one layer of sparse attention."""

    def __init__(self, config: Any, quant_config: Any = None, prefix: str = "") -> None:
        super().__init__(config, quant_config, prefix)
        _free(self.model)  # type: ignore[has-type]  # set by sglang's constructor, which names its class itself
        self.model = Qwen4ExpModel(
            self.config, self.quant_config, prefix=add_prefix("mtp", prefix), is_nextn=True
        )
        _log_what_is_built(self, self.config, self.quant_config)


def _log_what_is_built(model: Any, config: Any, quant_config: Any) -> None:
    """Logs each part left to sglang and why, then the AKLR classes in the model built."""
    for part in PARTS:
        reasons = part.config_disable_reasons(config, quant_config)
        if reasons:
            logger.info(
                "%s has sglang's part, not %s: %s", type(model).__name__, part.__name__, "; ".join(reasons)
            )
    inside = [module for module in model.modules() if module is not model]
    ours = Counter(type(module).__name__ for module in inside if type(module).__module__.startswith("aklr."))
    built = ", ".join(f"{times} {name}" for name, times in sorted(ours.items()))
    logger.info("%s of AKLR is built with %s", type(model).__name__, built)


def _replace_moe(layer: Any, config: Any, quant_config: Any) -> None:
    """Puts AKLR's MoE in the place of the one sglang's constructor has just given the layer, built with the
    same arguments, where it supports the model.
    """
    if AklrQwen38MoEMxfp4.config_disable_reasons(config, quant_config):
        return
    built = layer.mlp
    _free(built)
    layer.mlp = AklrQwen38MoEMxfp4(
        layer_id=built.layer_id,
        config=config,
        quant_config=quant_config,
        alt_stream=built.alt_stream,
        prefix=built.experts.layer_name.removesuffix(".experts"),
        is_nextn=built.is_nextn,
        support_shared_expert_fusion=built.enable_shared_expert_fusion,
        reduce_results=built.reduce_results,
    )


def _replace_gdn(layer: Any, config: Any, quant_config: Any) -> None:
    """As _replace_moe, the gated DeltaNet of a layer of linear attention."""
    if AklrQwen38GatedDeltaNet.config_disable_reasons(config, quant_config):
        return
    built = layer.linear_attn
    _free(built)
    layer.linear_attn = AklrQwen38GatedDeltaNet(
        config,
        built.layer_id,
        quant_config,
        built.alt_stream,
        built.in_proj_qkvz.prefix.removesuffix(".in_proj_qkvz"),
    )


def _replace_residuals(module: Any, config: Any, quant_config: Any) -> None:
    """As _replace_moe, the gated residuals that are parts of a layer, or of the model itself."""
    if AklrQwen38HyperConnection.config_disable_reasons(config, quant_config):
        return
    for name, built in list(module.named_children()):
        if type(built) is GatedResidual:
            _free(built)
            combines = hasattr(built, "block_inject_weight")
            setattr(module, name, AklrQwen38HyperConnection(built.config, use_combine=combines))


def _free(built: torch.nn.Module) -> None:
    """Gives back the GPU's memory of a part that is replaced: its reference cycles would keep it."""
    for weight in built.parameters():
        weight.data = weight.data.new_empty(0)


# what sglang's ModelRegistry reads of a model file: the classes it is to register, each for the
# architecture of its name
EntryClass = [Qwen4ExpForConditionalGeneration, Qwen4ExpForCausalLMMTP]
