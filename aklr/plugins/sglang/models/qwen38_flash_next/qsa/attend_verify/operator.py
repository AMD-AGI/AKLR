# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.attend_verify.baseline import (
    Qwen38QsaAttendVerifyBaseline,
)
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.attend_verify.initializer import (
    Qwen38QsaAttendVerifyInitializer,
)
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.attend_verify.reference import (
    Qwen38QsaAttendVerifyReference,
)

BF16 = (torch.bfloat16,)
FP8 = (torch.float8_e4m3fn,)
F32 = (torch.float32,)
I32 = (torch.int32,)

m = Axis(name="m", description="rows: the tokens of the step, those of a request one after another")
h = Axis(name="h", description="query heads")
kv = Axis(name="kv", description="KV heads: each of h / kv query heads next to one another")
d = Axis(name="d", description="head size")
slots = Axis(name="slots", description="tokens of the KV cache's pool")
requests = Axis(name="requests", description="requests of the server's table of slots")
context = Axis(name="context", description="tokens a request of that table")
topk = Axis(name="topk", description="blocks selected a row")
n = Axis(name="n", description="hidden size")
k = Axis(name="k", description="h * d")
one = Axis(name="one", description="1")


class Qwen38QsaAttendVerify(Operator):
    """The attention of a Qwen3.8-Flash-Next sparse attention layer over the blocks selected, in a step of
    speculative verify, from the rotated queries to the layer's output: gate and output projection included.
    """

    name = "sglang.qwen38_qsa_attend_verify@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "output = o_proj(attention * sigmoid(gate)), as the self_attention of sglang's"
            " Qwen4ExpAttentionDecoderLayer computes it from the blocks selected on: row r attends the tokens"
            " block * compress_ratio + 0 .. compress_ratio - 1 of its blocks (-1: none) and those of its"
            " last, incomplete block, (positions[r] + 1) // compress_ratio * compress_ratio .. positions[r],"
            " as far as they are below sequence_lengths[r], each at slot req_to_token[row_requests[r], token]"
            " of the KV cache; attention is softmax(query . key * scaling) over them applied to the values, a"
            " query head on the KV head of its group; it and its product with the gate are bf16; o_proj is"
            " Quark's FP8: its input quantized to FP8 per row, its weights FP8 with a scale per output. The"
            " rows a graph is padded with attend slot 0"
        ),
        inputs={
            "query": Tensor(shape=(m, h, d), dtypes=BF16, description="normalized and rotated"),
            "gate": Tensor(shape=(m, h, d), dtypes=BF16, description="the gate before its sigmoid"),
            "key_cache": Tensor(
                shape=(slots, kv, d), dtypes=FP8 + BF16, description="the layer's keys, FP8 without a scale"
            ),
            "value_cache": Tensor(
                shape=(slots, kv, d), dtypes=FP8 + BF16, description="its values, of the keys' dtype"
            ),
            "req_to_token": Tensor(shape=(requests, context), dtypes=I32, description="a request's slots"),
            "row_requests": Tensor(shape=(m,), dtypes=I32, description="each row's request in req_to_token"),
            "blocks": Tensor(shape=(m, topk), dtypes=I32, description="the blocks selected, then -1"),
            "positions": Tensor(shape=(m,), dtypes=I32, description="a row's token's place in its context"),
            "sequence_lengths": Tensor(
                shape=(m,), dtypes=I32, description="tokens of a row's context: positions + 1"
            ),
            "o_proj_weight": Tensor(
                shape=(n, k), dtypes=FP8, description="o_proj.weight.T, in aiter's shuffle_weight(16, 16)"
            ),
            "o_proj_weight_scale": Tensor(shape=(n, one), dtypes=F32, description="o_proj.weight_scale"),
            "scaling": Scalar(type=float, description="the attention's: d ** -0.5"),
            "compress_ratio": Scalar(type=int, description="tokens a block", values=(4,)),
        },
        outputs={
            "output": Tensor(shape=(m, n), dtypes=BF16, description="the attention's output", mutable=True)
        },
    )

    reference = Qwen38QsaAttendVerifyReference
    baseline = Qwen38QsaAttendVerifyBaseline
    initializer = Qwen38QsaAttendVerifyInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and keys and values are of one dtype, and o_proj takes the query heads together."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            call["key_cache"].dtype == call["value_cache"].dtype
            and sizes["h"] % sizes["kv"] == 0
            and sizes["k"] == sizes["h"] * sizes["d"]
            and sizes["one"] == 1
        )
