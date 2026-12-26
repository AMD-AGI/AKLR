# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.kernels import sgl_kernel
from aklr.plugins.sglang.kernels.attention.attn_res_hip.baseline import AttnResHipBaseline
from aklr.plugins.sglang.kernels.attention.attn_res_hip.initializer import AttnResHipInitializer
from aklr.plugins.sglang.kernels.attention.attn_res_hip.reference import AttnResHipReference

BF16 = (torch.bfloat16,)

tokens = Axis(name="tokens", description="tokens")
bank_rows = Axis(name="bank_rows", description="rows the bank has per token")
hidden_size = Axis(name="hidden_size", description="width of the residual stream")


@sgl_kernel(target="sglang.kernels.ops.attention.attn_res_hip.attn_res_hip", version="==1.0.0")
class AttnResHip(Operator):
    """sglang's attention residual of Kimi-K3 on ROCm, attn_res_hip."""

    name = "sglang.attn_res_hip@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "For each token, the prefix p and the first nvb rows of its bank mixed, then normalized."
            " p = prefix_sum, or bf16(prefix_sum + addend), which prefix_out receives. A row r of these"
            " nvb + 1 scores (r . cw) / sqrt(mean(r**2) + score_eps), and the softmax of the scores weighs"
            " the rows into mix. out = mix / sqrt(mean(mix**2) + out_eps) * ow. With write_prefix,"
            " bank[:, nvb] = p. The bank's rows from nvb on are not written yet and are not to be read."
            " Without an addend sglang passes prefix_sum as prefix_out too, and it is left as it is. What is"
            " written shares no memory with another tensor. The function's way without ow, where out = mix,"
            " is not taken"
        ),
        inputs={
            "prefix_sum": Tensor(
                shape=(tokens, hidden_size), dtypes=BF16, description="the running prefix, less the addend"
            ),
            "bank": Tensor(
                shape=(tokens, bank_rows, hidden_size),
                dtypes=BF16,
                description="each token's snapshots of the prefix",
                mutable=True,
            ),
            "cw": Tensor(shape=(hidden_size,), dtypes=(torch.float32,), description="weight of the scores"),
            "ow": Tensor(shape=(hidden_size,), dtypes=BF16, description="weight of the output's norm"),
            "out": Tensor(
                shape=(tokens, hidden_size), dtypes=BF16, description="the normalized mix", mutable=True
            ),
            "nvb": Scalar(type=int, description="rows of the bank written so far, 1 at least"),
            "score_eps": Scalar(type=float, description="added to a row's mean square"),
            "out_eps": Scalar(type=float, description="added to the mix's mean square"),
            "addend": Tensor(
                shape=(tokens, hidden_size),
                dtypes=BF16,
                description="what is still to be added to prefix_sum",
                optional=True,
            ),
            "prefix_out": Tensor(
                shape=(tokens, hidden_size),
                dtypes=BF16,
                description="receives prefix_sum + addend; written only with an addend",
                optional=True,
                mutable=True,
            ),
            "write_prefix": Scalar(
                type=bool,
                description="whether the prefix becomes row nvb of the bank",
                optional=True,
                default=False,
            ),
        },
        outputs={},
    )

    reference = AttnResHipReference
    baseline = AttnResHipBaseline
    initializer = AttnResHipInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: nvb rows in the bank, and one more to write the prefix into,
        an addend only with a prefix_out, and the tensors contiguous.
        """
        if not super().supports(call) or (call["addend"] is not None and call["prefix_out"] is None):
            return False
        tensors = [value for value in call.values() if isinstance(value, torch.Tensor)]
        rows = call["bank"].shape[1] - call["write_prefix"]
        return 1 <= call["nvb"] <= rows and all(tensor.is_contiguous() for tensor in tensors)
