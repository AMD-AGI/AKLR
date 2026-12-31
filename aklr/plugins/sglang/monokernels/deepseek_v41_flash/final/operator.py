# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Tensor
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.final.baseline import DeepseekV41FinalBaseline
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.final.initializer import DeepseekV41FinalInitializer
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.final.reference import DeepseekV41FinalReference

BF16 = (torch.bfloat16,)
FP32 = (torch.float32,)

rows = Axis(name="rows", description="tokens of the step, a row each")
streams = Axis(name="streams", description="residual streams of a token (hc_mult): 4")
hidden = Axis(name="hidden", description="values of a stream: 5120")
stream_cols = Axis(name="stream_cols", description="the streams side by side: 20480")


class DeepseekV41Final(DistOperator):
    """What follows DeepSeek-V4.1-Flash's last layer, the target's or the draft model's."""

    name = "sglang.deepseek_v41_final@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "The end of DeepSeek-V4.1-Flash's backbone on one rank, as sglang v1.0.0 computes it: the last"
            " layer's MoE output, summed over the ranks, is added to the residual streams, and the streams"
            " weighted by pre are summed and normed (RMSNorm, eps 1e-20). The draft model's forward ends"
            " before the norm: it gives no norm_weight"
        ),
        inputs={
            "mlp_out": Tensor(
                shape=(rows, hidden),
                dtypes=BF16,
                description=(
                    "this rank's part of the output of the last layer's MoE: the ranks' sum y is still to be"
                    " added, streams'[i] = post[i] * y + sum_j comb[j][i] * streams[j]"
                ),
            ),
            "residual": Tensor(
                shape=(rows, streams, hidden),
                dtypes=BF16,
                description="the streams before that sum is added; the same on every rank",
            ),
            "post": Tensor(
                shape=(rows, streams),
                dtypes=FP32,
                description="the sum's weight in each stream; the same on every rank",
            ),
            "comb": Tensor(
                shape=(rows, streams, streams),
                dtypes=FP32,
                description="comb[j][i], stream j's weight in stream i; the same on every rank",
            ),
            "pre": Tensor(
                shape=(rows, streams),
                dtypes=FP32,
                description="each stream's weight in the sum of the streams; the same on every rank",
            ),
            "norm_weight": Tensor(
                shape=(hidden,),
                dtypes=BF16,
                description="the last norm's weight, the same on every rank; None: no norm",
                optional=True,
            ),
        },
        outputs={
            "hidden_states": Tensor(
                shape=(rows, hidden),
                dtypes=BF16,
                description="the weighted sum of the streams, normed where norm_weight is given",
                mutable=True,
            ),
            "streams": Tensor(
                shape=(rows, stream_cols),
                dtypes=BF16,
                description="the streams with the ranks' sum added, side by side",
                mutable=True,
            ),
        },
    )
    reference = DeepseekV41FinalReference
    baseline = DeepseekV41FinalBaseline
    initializer = DeepseekV41FinalInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {
            "hidden_states": torch.empty_like(call["mlp_out"], device="meta"),
            "streams": torch.empty_like(call["residual"], device="meta").flatten(1),
        }
