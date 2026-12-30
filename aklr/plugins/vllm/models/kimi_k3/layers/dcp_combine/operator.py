# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.dcp_combine.baseline import (
    KimiK3DCPCombineBaseline,
    KimiK3DCPCombineGateBaseline,
)
from aklr.plugins.vllm.models.kimi_k3.layers.dcp_combine.initializer import (
    KimiK3DCPCombineGateInitializer,
    KimiK3DCPCombineInitializer,
)
from aklr.plugins.vllm.models.kimi_k3.layers.dcp_combine.reference import (
    KimiK3DCPCombineGateReference,
    KimiK3DCPCombineReference,
)
from aklr.plugins.vllm.models.kimi_k3.layout import is_dense

m = Axis(name="m", description="rows of the step, a graph's padding with them")
heads = Axis(name="heads", description="attention heads of every rank")
width = Axis(name="width", description="a head's width: 512 for the latent, 128 for the values")
latent = Axis(name="latent", description="a head's width in the latent")
value = Axis(name="value", description="a head's width in the values")
requests = Axis(name="requests", description="requests of the step")
bounds = Axis(name="bounds", description="the requests' starts and the end of the last")
owned = Axis(name="owned", description="heads this rank keeps")
columns = Axis(name="columns", description="the values of the heads this rank keeps")


class KimiK3DCPCombine(DistOperator):
    """The attention of an MLA layer of Kimi-K3 under context parallel decode."""

    name = "vllm.kimi_k3_dcp_combine@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "For each row and each head this rank keeps: l[r] is rank r's lse there, but -inf where"
            " that is NaN or +inf, or the row has no key on rank r: it is at or past"
            " query_start_loc[requests], or its request has seq_lens 0. w = softmax of l over the"
            " ranks, all 0 where every l is -inf, and a part of weight 0 counts as 0. out = the sum"
            " over the ranks of w[r] * rank r's partials, in float32, rounded to bf16. This is vLLM's"
            " dcp_a2a_lse_reduce without the merged LSE (vllm/v1/attention/ops/dcp.py)"
        ),
        inputs={
            "partials": Tensor(
                shape=(m, heads, width),
                dtypes=(torch.bfloat16,),
                description="every head's output over this rank's keys, anything in a row without a key",
            ),
            "lse": Tensor(
                shape=(m, heads),
                dtypes=(torch.float32,),
                description=(
                    "the natural log of the sum of the exponentials of a head's scores over this rank's keys"
                ),
            ),
            "seq_lens": Tensor(
                shape=(requests,),
                dtypes=(torch.int32,),
                description="the keys this rank holds of each request",
            ),
            "query_start_loc": Tensor(
                shape=(bounds,),
                dtypes=(torch.int32,),
                description="each request's first row, then the end of the last one's",
            ),
            "out": Tensor(
                shape=(m, owned, width),
                dtypes=(torch.bfloat16,),
                description="the heads this rank keeps",
                mutable=True,
            ),
        },
        outputs={},
    )

    reference = KimiK3DCPCombineReference
    baseline = KimiK3DCPCombineBaseline
    initializer = KimiK3DCPCombineInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {}

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether the tensors are contiguous."""
        return super().supports(call) and is_dense(call, partials=2, lse=2)


class KimiK3DCPCombineGate(DistOperator):
    """The same merge with what a DSA layer of Kimi-K3.1 computes about it."""

    name = "vllm.kimi_k3_dcp_combine_gate@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "v[r] = rank r's partials @ w_uv of the head, rounded to bf16. For each row and each head"
            " this rank keeps: l[r] is rank r's lse there, but -inf where that is NaN or +inf, or the"
            " row has no key on rank r: it is at or past query_start_loc[requests], or its request has"
            " seq_lens 0. w = softmax of l over the ranks, all 0 where every l is -inf, and a part of"
            " weight 0 counts as 0. merged = the sum over the ranks of w[r] * v[r], in float32,"
            " rounded to bf16. out = merged * sigmoid(gate), rounded to bf16. This is vLLM's"
            " dcp_a2a_v_up_proj_lse_reduce (vllm/v1/attention/ops/dcp.py) from 8 rows on, then the"
            " gate of its MultiHeadLatentAttentionWrapper (vllm/model_executor/layers/mla.py)"
        ),
        inputs={
            "partials": Tensor(
                shape=(m, heads, latent),
                dtypes=(torch.bfloat16,),
                description="every head's output over this rank's keys, anything in a row without a key",
            ),
            "lse": Tensor(
                shape=(m, heads),
                dtypes=(torch.float32,),
                description=(
                    "the natural log of the sum of the exponentials of a head's scores over this rank's keys"
                ),
            ),
            "w_uv": Tensor(
                shape=(heads, latent, value),
                dtypes=(torch.bfloat16,),
                description="each head's projection to its values",
            ),
            "gate": Tensor(shape=(m, columns), dtypes=(torch.bfloat16,), description="g_proj's output"),
            "seq_lens": Tensor(
                shape=(requests,),
                dtypes=(torch.int32,),
                description="the keys this rank holds of each request",
            ),
            "query_start_loc": Tensor(
                shape=(bounds,),
                dtypes=(torch.int32,),
                description="each request's first row, then the end of the last one's",
            ),
            "out": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16,),
                description="the heads this rank keeps, side by side",
                mutable=True,
            ),
        },
        outputs={},
    )

    reference = KimiK3DCPCombineGateReference
    baseline = KimiK3DCPCombineGateBaseline
    initializer = KimiK3DCPCombineGateInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {}

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether there is a request, and the tensors are contiguous."""
        return super().supports(call) and len(call["seq_lens"]) > 0 and is_dense(call, partials=2, lse=2)
