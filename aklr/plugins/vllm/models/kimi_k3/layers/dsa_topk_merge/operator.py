# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_topk_merge.baseline import (
    KimiK3DSATopkMergeBaseline,
    KimiK3DSATopkSelectBaseline,
)
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_topk_merge.initializer import (
    KimiK3DSATopkMergeInitializer,
    KimiK3DSATopkSelectInitializer,
)
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_topk_merge.reference import (
    KimiK3DSATopkMergeReference,
    KimiK3DSATopkSelectReference,
)
from aklr.plugins.vllm.models.kimi_k3.layout import is_dense

m = Axis(name="m", description="rows of a prefill chunk")
columns = Axis(name="columns", description="keys this rank holds of the chunk's requests")
topk = Axis(name="topk", description="candidates of a row each rank brings, and the tokens a row keeps")
candidates = Axis(name="candidates", description="candidates of a row over all the ranks")


class KimiK3DSATopkMerge(DistOperator):
    """The tokens each row of a prefill chunk of a DSA layer of Kimi-K3.1 attends to."""

    name = "vllm.kimi_k3_dsa_topk_merge@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "Rank r's candidate i = topk_indices[row, c] is the position i * ranks + r of the row's request,"
            " of the score logits[row, row_starts[row] + i]. It counts where i >= 0, that column is there and"
            " the score is finite. ids[row] is the same set on every rank: the topk positions of the largest"
            " scores over the ranks, of equal scores the lower position first, then -1 for those the row"
            " falls short of. This is what vLLM's _merge_dcp_topk_global computes"
            " (vllm/model_executor/layers/sparse_attn_indexer.py) where a rank holds one position in turn"
        ),
        inputs={
            "logits": Tensor(
                shape=(m, columns),
                dtypes=(torch.float32,),
                description="each row's score of every key of this rank; its rows may be any distance apart",
            ),
            "topk_indices": Tensor(
                shape=(m, topk),
                dtypes=(torch.int32,),
                description="this rank's candidates: keys of the row's request it holds, -1 for none",
            ),
            "row_starts": Tensor(
                shape=(m,),
                dtypes=(torch.int32,),
                description="the column of the first key of the row's request",
            ),
        },
        outputs={
            "ids": Tensor(
                shape=(m, topk),
                dtypes=(torch.int32,),
                description="the positions a row keeps, in any order, then -1",
                mutable=True,
            ),
        },
    )

    reference = KimiK3DSATopkMergeReference
    baseline = KimiK3DSATopkMergeBaseline
    initializer = KimiK3DSATopkMergeInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether the tensors are contiguous, logits but for the distance between its rows."""
        return (
            super().supports(call) and is_dense(call, logits=1) and call["topk_indices"].data_ptr() % 16 == 0
        )


class KimiK3DSATopkSelect(Operator):
    """The end of the same choice on one GPU, where every rank's candidates have been gathered."""

    name = "vllm.kimi_k3_dsa_topk_select@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "A key holds a candidate's score, as an integer of the same order, above the 32 bits of"
            " 0xFFFFFFFF - its position; int64's lowest is none. ids[row] is the positions of the topk"
            " largest keys of the row, -1 for none. This is vLLM's select_dcp_candidates"
            " (vllm/model_executor/kernels/attention/dsa/dcp_indexer_rocm.py)"
        ),
        inputs={
            "keys": Tensor(
                shape=(m, candidates), dtypes=(torch.int64,), description="every rank's candidates"
            ),
            "topk": Scalar(type=int, description="the tokens a row keeps"),
        },
        outputs={
            "ids": Tensor(
                shape=(m, topk),
                dtypes=(torch.int32,),
                description="the positions a row keeps, in any order, then -1",
                mutable=True,
            ),
        },
    )

    reference = KimiK3DSATopkSelectReference
    baseline = KimiK3DSATopkSelectBaseline
    initializer = KimiK3DSATopkSelectInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        shape = (len(call["keys"]), call["topk"])
        return {"ids": torch.empty(shape, dtype=torch.int32, device="meta")}

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether keys is contiguous, but for the distance between its rows."""
        return super().supports(call) and is_dense(call, keys=1)
