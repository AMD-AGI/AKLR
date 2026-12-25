# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.attend_prefill.baseline import (
    Qwen38QsaAttendPrefillBaseline,
)
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.attend_prefill.initializer import (
    Qwen38QsaAttendPrefillInitializer,
)
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.attend_prefill.reference import (
    Qwen38QsaAttendPrefillReference,
)

BF16 = (torch.bfloat16,)
INT32 = (torch.int32,)
FP8 = (torch.float8_e4m3fn,)
KV = BF16 + FP8

rows = Axis(name="rows", description="new tokens of the batch, its requests' one after the other")
heads = Axis(name="heads", description="query heads")
kv_heads = Axis(name="kv_heads", description="KV heads, heads / kv_heads query heads to each")
dim = Axis(name="dim", description="values of a head")
kv_rows = Axis(name="kv_rows", description="tokens k and v hold: the KV pool's, or the batch's new ones")
width = Axis(name="width", description="room in a row's list of tokens: 512 blocks of 4 and 3")
requests = Axis(name="requests", description="requests of the batch")
bounds = Axis(name="bounds", description="requests + 1")
table = Axis(name="table", description="tokens of the longest request, or more")
hidden = Axis(name="hidden", description="hidden size")
o_proj_in = Axis(name="o_proj_in", description="heads * dim")
one = Axis(name="one", description="1")


class Qwen38QsaAttendPrefill(Operator):
    """The attention of a prefill's new tokens over the tokens selected for each, in a Qwen3.8-Flash-Next
    sparse attention layer, once the new K and V are in the KV pool, to the layer's output: gate and output
    projection included.
    """

    name = "sglang.qwen38_qsa_attend_prefill@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "output = o_proj(attention * sigmoid(gate)), attention[r, h] = softmax(scaling * q[r, h] @ K.T)"
            " @ V, K and V those of row r's tokens, KV head h // (heads / kv_heads); attention and its"
            " product with the gate are bf16; o_proj is Quark's FP8: its input quantized to FP8 per row,"
            " its weights FP8 with a scale per output. Row r's tokens are the positions topk_indices[r] lists"
            " in the row's request before its first -1: blocks of 4 tokens, in any order, up to 512 and each"
            " whole, then up to 3 tokens; none in a list of -1 alone, whose attention is 0. The list decides:"
            " in the batch sglang captures its prefill graphs with, every row's is token 0 alone. Rows"
            " cu_seqlens_q[i] to cu_seqlens_q[i + 1] - 1 are the last tokens of request i, of seq_lens[i]."
            " With token_slot_table, sglang's way for a batch with a cached prefix, k and v are the KV pool,"
            " bf16 or fp8 without scales, position p of request i in row token_slot_table[i, p], a block's 4"
            " rows consecutive; without, none has a prefix and k and v are the batch's own, position p in row"
            " cu_seqlens_q[i] + p"
        ),
        inputs={
            "q": Tensor(shape=(rows, heads, dim), dtypes=BF16, description="queries"),
            "gate": Tensor(
                shape=(rows, heads, dim), dtypes=BF16, description="the attention's gate before its sigmoid"
            ),
            "k": Tensor(shape=(kv_rows, kv_heads, dim), dtypes=KV, description="keys"),
            "v": Tensor(shape=(kv_rows, kv_heads, dim), dtypes=KV, description="values"),
            "topk_indices": Tensor(shape=(rows, width), dtypes=INT32, description="a row's tokens, then -1"),
            "cu_seqlens_q": Tensor(
                shape=(bounds,), dtypes=INT32, description="the requests' first rows, then rows"
            ),
            "seq_lens": Tensor(shape=(requests,), dtypes=INT32, description="tokens of a request"),
            "o_proj_weight": Tensor(
                shape=(hidden, o_proj_in),
                dtypes=FP8,
                description="o_proj.weight.T, in aiter's shuffle_weight(16, 16)",
            ),
            "o_proj_weight_scale": Tensor(
                shape=(hidden, one), dtypes=(torch.float32,), description="o_proj.weight_scale"
            ),
            "scaling": Scalar(type=float, description="the scores' factor before the softmax"),
            "max_extend_len": Scalar(type=int, description="new tokens of the request with most"),
            "max_seq_len": Scalar(type=int, description="tokens of the longest request"),
            "total_seq_len": Scalar(type=int, description="tokens of all requests"),
            "token_slot_table": Tensor(
                shape=(requests, table), dtypes=INT32, description="tokens' rows in the pool", optional=True
            ),
        },
        outputs={
            "output": Tensor(
                shape=(rows, hidden), dtypes=BF16, description="the output projection's", mutable=True
            )
        },
    )

    reference = Qwen38QsaAttendPrefillReference
    baseline = Qwen38QsaAttendPrefillBaseline
    initializer = Qwen38QsaAttendPrefillInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: the sizes that go together, and k and v of one dtype, bf16
        where they are the batch's own.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            sizes["bounds"] == sizes["requests"] + 1
            and sizes["heads"] % sizes["kv_heads"] == 0
            and sizes["o_proj_in"] == sizes["heads"] * sizes["dim"]
            and sizes["one"] == 1
            and call["k"].dtype == call["v"].dtype
            and (call["token_slot_table"] is not None or call["k"].dtype == torch.bfloat16)
        )

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """The requests' lengths change with every batch and pick no kernel."""
        lengths = ("max_extend_len", "max_seq_len", "total_seq_len")
        return super().fingerprint(call | dict.fromkeys(lengths))
