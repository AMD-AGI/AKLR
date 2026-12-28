# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Initializer, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.muse_spark.layers.row_quant.baseline import MuseSparkRowQuantBaseline
from aklr.plugins.vllm.models.muse_spark.layers.row_quant.reference import MuseSparkRowQuantReference

BF16 = (torch.bfloat16,)

m = Axis(name="m", description="tokens this GPU holds of a token-sharded step")
d = Axis(name="d", description="pooled width: the experts' hidden size")
d_bytes = Axis(name="d_bytes", description="bytes of d fp4 codes, two a byte")
d_groups = Axis(name="d_groups", description="32-groups of d")


class MuseSparkRowQuant(Operator):
    """The pre-expert norm of a GPU's own pooled rows and their rounding to MXFP4, which a token-sharded step
    of Muse Spark runs before the GPUs gather the rows for the experts.
    """

    name = "vllm.muse_spark_row_quant@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "x = hidden_states * rsqrt(mean(hidden_states ** 2 over d) + eps) * (norm_weight + gain_center),"
            " in float32 and rounded to bf16; then x in MXFP4: per 32 columns of a row an e8m0 scale, the"
            " least power of two not under their largest magnitude / 6, and each value over it to the nearest"
            " fp4 e2m1, the even code of two as near. This is what vLLM's MuseSparkMoE._gather_mxfp4"
            " (vllm/models/muse_spark/amd/model.py) runs before its gathers: the layer's pre_expert_norm (a"
            " MuseSparkRMSNorm whose weight scales its output) and aiter's per_1x32_f4_quant_hip"
        ),
        inputs={
            "hidden_states": Tensor(shape=(m, d), dtypes=BF16, description="the pooler's output"),
            "norm_weight": Tensor(
                shape=(d,), dtypes=BF16, description="pre_expert_norm.weight, zero-centred about gain_center"
            ),
            "eps": Scalar(type=float, description="pre_expert_norm.variance_epsilon"),
            "gain_center": Scalar(
                type=float, description="pre_expert_norm.fused_gain_center: added to norm_weight"
            ),
        },
        outputs={
            "a1": Tensor(
                shape=(m, d_bytes),
                dtypes=(torch.uint8,),
                description="fp4 e2m1 codes, a byte two columns, the low nibble the first",
                mutable=True,
            ),
            "a1_scale": Tensor(
                shape=(m, d_groups),
                dtypes=(torch.uint8,),
                description="2 ** (byte - 127) for 32 columns, in their order",
                mutable=True,
            ),
        },
    )

    reference = MuseSparkRowQuantReference
    baseline = MuseSparkRowQuantBaseline
    initializer = Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for contiguous rows of whole 32-groups."""
        rows = call["hidden_states"]
        return super().supports(call) and rows.shape[1] % 32 == 0 and rows.is_contiguous()

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        tokens, width = call["hidden_states"].shape
        return {
            "a1": torch.empty((tokens, width // 2), dtype=torch.uint8, device="meta"),
            "a1_scale": torch.empty((tokens, width // 32), dtype=torch.uint8, device="meta"),
        }
