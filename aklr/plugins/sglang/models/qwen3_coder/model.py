# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3-MoE as AKLR builds it on AMD GPUs: the class sglang registers for the architecture, the model
inside it and its decoder layers.

They are sglang 1.0.0's (sglang/srt/models/qwen3_moe.py), each told the class of the next by the way sglang
leaves for it: model_cls, decoder_layer_type, _make_mlp. A layer's MoE is AKLR's where the class supports the
model's config, and sglang's elsewhere. The rest is sglang's.

Each class here has the name of sglang's class it is built in place of, as sglang goes by a class's name in
places: a model class is registered for the architecture of its name, and two batch overlap picks its
operations by the decoder layer's.
"""

from collections import Counter
from typing import Any

from sglang.srt.models import qwen3_moe

from aklr.core.logger import logger
from aklr.plugins.sglang.models import sgl_model
from aklr.plugins.sglang.models.qwen3_coder.moe.layer import AklrQwen3MoEFp8

# AKLR's MoEs, one for each format of the experts' weights. A model is built with the first that has no
# reason against its config, else with sglang's.
MOES = (AklrQwen3MoEFp8,)


class Qwen3MoeDecoderLayer(qwen3_moe.Qwen3MoeDecoderLayer):  # type: ignore[misc]  # sglang's class
    """sglang's decoder layer, with the first of MOES that supports the model as its MoE."""

    def _make_mlp(self, config: Any, quant_config: Any, prefix: str, alt_stream: Any) -> Any:
        moe = next((moe for moe in MOES if not moe.config_disable_reasons(config, quant_config)), None)
        if moe is None or not self.is_layer_sparse:
            return super()._make_mlp(config, quant_config, prefix, alt_stream)
        return moe(layer_id=self.layer_id, config=config, quant_config=quant_config, prefix=prefix)


class Qwen3MoeModel(qwen3_moe.Qwen3MoeModel):  # type: ignore[misc]  # sglang's class
    """sglang's model, of the decoder layers above."""

    def __init__(
        self,
        config: Any,
        quant_config: Any = None,
        prefix: str = "",
        decoder_layer_type: type = Qwen3MoeDecoderLayer,
    ) -> None:
        super().__init__(config, quant_config, prefix, decoder_layer_type)


@sgl_model(architecture="Qwen3MoeForCausalLM", version="==1.0.0")
class Qwen3MoeForCausalLM(qwen3_moe.Qwen3MoeForCausalLM):  # type: ignore[misc]  # sglang's class
    """What sglang builds for the architecture Qwen3MoeForCausalLM."""

    model_cls = Qwen3MoeModel

    def __init__(self, config: Any, quant_config: Any = None, prefix: str = "") -> None:
        super().__init__(config, quant_config, prefix)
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
EntryClass = Qwen3MoeForCausalLM
