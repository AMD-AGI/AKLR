# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_indexer_kv.baseline import KimiK3DSAIndexerKVBaseline
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_indexer_kv.initializer import KimiK3DSAIndexerKVInitializer
from aklr.plugins.vllm.models.kimi_k3.layers.dsa_indexer_kv.reference import KimiK3DSAIndexerKVReference
from aklr.plugins.vllm.models.kimi_k3.layout import is_dense

m = Axis(name="m", description="tokens")
h = Axis(name="h", description="hidden size")
d = Axis(name="d", description="the key's width: index_head_dim")
heads = Axis(name="heads", description="the indexer's heads")


class KimiK3DSAIndexerKV(Operator):
    """The shared key and the heads' weights of a DSA layer's indexer in Kimi-K3.1, of the same rows."""

    name = "vllm.kimi_k3_dsa_indexer_kv@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "k = x @ k_weight.T and v = x @ v_weight.T, each summed in float32 and rounded once to bf16. "
            "This is what vLLM's KimiK3DSAIndexer.wk_index and wv_index compute one after the other "
            "(vllm/models/kimi_k3/amd/dsa.py)"
        ),
        inputs={
            "x": Tensor(shape=(m, h), dtypes=(torch.bfloat16,), description="the layer's normed rows"),
            "k_weight": Tensor(shape=(d, h), dtypes=(torch.bfloat16,), description="wk_index.weight"),
            "v_weight": Tensor(shape=(heads, h), dtypes=(torch.bfloat16,), description="wv_index.weight"),
        },
        outputs={
            "k": Tensor(shape=(m, d), dtypes=(torch.bfloat16,), description="each token's key", mutable=True),
            "v": Tensor(
                shape=(m, heads), dtypes=(torch.bfloat16,), description="each head's weight", mutable=True
            ),
        },
    )

    reference = KimiK3DSAIndexerKVReference
    baseline = KimiK3DSAIndexerKVBaseline
    initializer = KimiK3DSAIndexerKVInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every tensor is contiguous."""
        return super().supports(call) and is_dense(call)
