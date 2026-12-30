# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_dcp_select.baseline import KimiK3DSADCPSelectBaseline
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_dcp_select.initializer import KimiK3DSADCPSelectInitializer
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_dcp_select.reference import KimiK3DSADCPSelectReference
from aklr.plugins.vllm.models.kimi_k3.layout import is_dense

m = Axis(name="m", description="rows of the decode step")
ranks = Axis(name="ranks", description="GPUs of the DCP group")
topk = Axis(name="topk", description="candidates of a row each rank brings, and the tokens a row keeps")
pages = Axis(name="pages", description="pages of a row's table")


class KimiK3DSADCPSelect(Operator):
    """The tokens a decode row of a DSA layer of Kimi-K3.1 attends to that this rank holds."""

    name = "vllm.kimi_k3_dsa_dcp_select@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "A row keeps the topk largest of its ranks * topk scores, ordered as floats with NaN below -inf;"
            " of those equal to the smallest kept, the first in the order of the ranks and their candidates."
            " staging[row] starts with this rank's kept candidates in their order, each as the KV row"
            " page_table[row, i // page_size] * block_stride_rows + i % page_size of its i ="
            " local_indices[row, candidate]; what follows them is not read. A candidate of i = -1 is none."
            " counts[row] is how many were kept. This is what vLLM's merge_dcp_scores does before it packs"
            " the rows (vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py)"
        ),
        inputs={
            "scores": Tensor(
                shape=(m, ranks, topk),
                dtypes=(torch.float32,),
                description="the scores of every rank's candidates, -inf where it has none",
            ),
            "local_indices": Tensor(
                shape=(m, topk),
                dtypes=(torch.int32,),
                description="this rank's candidates: positions in its part of the row's keys, -1 for none",
            ),
            "page_table": Tensor(
                shape=(m, pages),
                dtypes=(torch.int32,),
                description="the pages of the row's request on this rank",
            ),
            "rank": Scalar(type=int, description="this GPU's rank in the DCP group"),
            "page_size": Scalar(type=int, description="KV rows of a page"),
            "block_stride_rows": Scalar(
                type=int, description="KV rows from the start of a page to that of the next"
            ),
        },
        outputs={
            "staging": Tensor(
                shape=(m, topk),
                dtypes=(torch.int32,),
                description="the KV rows kept, then anything",
                mutable=True,
            ),
            "counts": Tensor(
                shape=(m,), dtypes=(torch.int32,), description="how many are kept", mutable=True
            ),
        },
    )

    reference = KimiK3DSADCPSelectReference
    baseline = KimiK3DSADCPSelectBaseline
    initializer = KimiK3DSADCPSelectInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every tensor is contiguous."""
        return super().supports(call) and is_dense(call)
