# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.glm53.dsa.attend.baseline import Glm53DsaAttendBaseline
from aklr.plugins.sglang.models.glm53.dsa.attend.initializer import (
    Glm53DsaAttendPrefillInitializer,
    Glm53DsaAttendVerifyInitializer,
)
from aklr.plugins.sglang.models.glm53.dsa.attend.reference import Glm53DsaAttendReference
from aklr.plugins.sglang.models.glm53.dsa.layout import BLOCK, FP8

F32 = (torch.float32,)

rows = Axis(name="rows", description="tokens of the step, those of a request one after another")
heads = Axis(name="heads", description="query heads on this GPU: 8, 16 or 64 of the 64")
d_kv = Axis(name="d_kv", description="values of a query head and of a KV entry: latent, then 64 rotated")
slots = Axis(name="slots", description="entries of the KV cache")
one = Axis(name="one", description="1")
topk = Axis(name="topk", description="room in a row's list of KV entries: 2048")
latent = Axis(name="latent", description="kv_lora_rank: a KV entry's values that the attention sums")
d_v = Axis(name="d_v", description="values of a head's output")
k = Axis(name="k", description="inputs of o_proj: heads * d_v")
k_blocks = Axis(name="k_blocks", description="128-blocks of k")
n = Axis(name="n", description="hidden size")
n_blocks = Axis(name="n_blocks", description="128-blocks of n")

INPUTS: dict[str, Tensor | Scalar] = {
    "query": Tensor(
        shape=(rows, heads, d_kv),
        dtypes=(FP8,),
        description="what w_kc makes, then the rotated values; it has no scale",
    ),
    "kv_cache": Tensor(shape=(slots, one, d_kv), dtypes=(FP8,), description="the layer's; it has no scale"),
    "topk_indices": Tensor(
        shape=(rows, topk),
        dtypes=(torch.int32,),
        description="the slots a row attends, each once and in any order, then -1",
    ),
    "w_vc": Tensor(
        shape=(heads, latent, d_v),
        dtypes=(FP8,),
        description="as sglang holds it: a view of memory laid out [heads, d_v, latent]",
    ),
    "w_scale": Tensor(shape=(), dtypes=F32, description="w_vc's values over its codes"),
    "o_proj_weight": Tensor(
        shape=(n, k),
        dtypes=(FP8,),
        description="FP8 codes in 16 x 16 tiles, as aiter's shuffle_weight leaves them, and marked so",
    ),
    "o_proj_weight_scale_inv": Tensor(
        shape=(n_blocks, k_blocks), dtypes=F32, description="a 128 x 128 block's values over its codes"
    ),
}
OUTPUTS = {
    "output": Tensor(
        shape=(rows, n),
        dtypes=(torch.bfloat16,),
        description="this GPU's share, which the layer sums over the GPUs",
        mutable=True,
    )
}
ATTENTION = (
    "output = sglang's DeepseekV2AttentionMLA on gfx950 from the queries on (forward_absorb_rocm_core), with"
    " FP8 weights and an FP8 KV cache. A head's attention is softmax(query . entry * 0.0625) over the KV"
    " entries that the row lists, times the entries' first latent values; it is 0 where the row lists none. A"
    " head's output is its attention @ w_vc[head] * w_scale, and output is o_proj of all heads' outputs. The"
    " attention and the heads' outputs are rounded to bf16, then to FP8 for the product that takes them, 128"
    " values at a scale of their own"
)


class _Attend(Operator):
    requires = {"sglang": "==1.0.0"}
    reference = Glm53DsaAttendReference
    baseline = Glm53DsaAttendBaseline

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the weights are held as sglang holds them, and the sizes fit one another."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            getattr(call["o_proj_weight"], "is_shuffled", False) is True
            and call["w_vc"].transpose(1, 2).is_contiguous()
            and sizes["k"] == sizes["heads"] * sizes["d_v"]
            and sizes["k_blocks"] * BLOCK == sizes["k"]
            and sizes["n_blocks"] * BLOCK == sizes["n"]
            and sizes["one"] == 1
        )


class Glm53DsaAttendVerify(_Attend):
    """GLM-5.3's sparse attention over the KV entries selected, and its output projection, in verify and
    decode.
    """

    name = "sglang.glm53_dsa_attend_verify@1"
    definition = Definition(
        description=f"{ATTENTION}. The rows that pad a CUDA graph list slot 0 alone",
        inputs=INPUTS,
        outputs=OUTPUTS,
    )
    initializer = Glm53DsaAttendVerifyInitializer


class Glm53DsaAttendPrefill(_Attend):
    """As Glm53DsaAttendVerify, in a prefill."""

    name = "sglang.glm53_dsa_attend_prefill@1"
    definition = Definition(
        description=(
            f"{ATTENTION}. The lists of a request's neighbouring rows have most slots in common. In a warm-up"
            " every row lists slot 0 alone"
        ),
        inputs=INPUTS,
        outputs=OUTPUTS,
    )
    initializer = Glm53DsaAttendPrefillInitializer
