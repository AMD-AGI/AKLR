# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The forward of vLLM's VocabParallelEmbedding (vllm/model_executor/layers/vocab_parallel_embedding.py)
with an unquantized weight.

The layer's subclasses (ParallelLMHead, and the embeddings models derive from it) keep vLLM's class: vLLM
replaces a PluggableLayer by its class's name.
"""

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.vocab_parallel_embedding.baseline import (
    VocabParallelEmbeddingBaseline,
)
from aklr.plugins.vllm.pluggable_layers.vocab_parallel_embedding.initializer import (
    VocabParallelEmbeddingInitializer,
)
from aklr.plugins.vllm.pluggable_layers.vocab_parallel_embedding.reference import (
    VocabParallelEmbeddingReference,
    padded_vocab_sizes,
)

FLOATS = (torch.bfloat16, torch.float16, torch.float32)
IDS = (torch.int32, torch.int64)

t = Axis(name="t", description="tokens")
v = Axis(name="v", description="the rows of the table this rank holds: num_embeddings_per_partition")
d = Axis(name="d", description="embedding_dim")


class VocabParallelEmbedding(DistOperator):
    """The forward of vLLM's VocabParallelEmbedding whose quant_method is UnquantizedEmbeddingMethod."""

    name = "vllm.vocab_parallel_embedding@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "output = the table's row of each token id of input_: the forward of vLLM's"
            " VocabParallelEmbedding whose quant_method is UnquantizedEmbeddingMethod. vLLM pads the"
            " org_vocab_size ids of the base vocabulary to padding_size, then the added (LoRA) ids that"
            " follow them, num_embeddings in all, and gives each of the tp_size ranks its tp_size-th of"
            " each part, the base rows first. Where tp_size is 1, output = weight[input_]. Else a rank looks"
            " up the ids in its two ranges, writes 0 for the rest, and the ranks sum their outputs (vLLM's"
            " TP all-reduce, exact: a row has one holder) where reduce_results. input_ is forward's argument,"
            " the rest what the layer holds, read by forward; weight, which a quantized layer has none of,"
            " is moved last. The ranks are torch.distributed's group, which is the layer's TP group, its"
            " rank torch.distributed's: tp_size is 1 (a layer with TP disabled, which every rank holds"
            " whole) or the number of ranks. Left to vLLM: another quant_method, a weight of another dtype"
            " than params_dtype, input_ of other than 1 dim, another tp_size. use_fused_embedding is not"
            " taken in: ROCm never sets it, and vLLM's CUDA kernel it picks returns the same rows"
        ),
        inputs={
            "input_": Tensor(shape=(t,), dtypes=IDS, description="the token ids, the same on every rank"),
            "tp_size": Scalar(type=int, description="the layer's tp_size: 1, or the number of ranks"),
            "num_embeddings": Scalar(type=int, description="the layer's num_embeddings, added ids included"),
            "org_vocab_size": Scalar(type=int, description="the layer's org_vocab_size: the base ids"),
            "padding_size": Scalar(type=int, description="the layer's padding_size"),
            "reduce_results": Scalar(
                type=bool, description="the layer's reduce_results: whether the ranks' outputs are summed"
            ),
            "embedding_dim": Scalar(type=int, description="the layer's embedding_dim"),
            "params_dtype": Scalar(type=torch.dtype, description="the layer's params_dtype"),
            "quant_method": Scalar(
                type=str,
                description=(
                    "the class name of the layer's quant_method; only UnquantizedEmbeddingMethod is taken"
                ),
            ),
            "weight": Tensor(
                shape=(v, d),
                dtypes=FLOATS,
                optional=True,
                description=(
                    "the layer's weight: this rank's rows, base then added, each part padded; None for a"
                    " quantized layer, which is not taken"
                ),
            ),
        },
        outputs={
            "output": Tensor(
                shape=(t, d),
                dtypes=FLOATS,
                description="the rows of the ids, summed over the ranks",
                mutable=True,
            )
        },
    )

    reference = VocabParallelEmbeddingReference
    baseline = VocabParallelEmbeddingBaseline
    initializer = VocabParallelEmbeddingInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As DistOperator's, for an unquantized layer whose weight is of params_dtype and of the rows vLLM
        gives a rank, and tp_size 1 or the number of ranks.
        """
        if not super().supports(call):
            return False
        weight, tp_size = call["weight"], call["tp_size"]
        if call["quant_method"] != "UnquantizedEmbeddingMethod" or weight is None:
            return False
        if tp_size not in (1, cls.axis_sizes(call)["ranks"]):
            return False
        org_padded, total_padded = padded_vocab_sizes(
            call["num_embeddings"], call["org_vocab_size"], call["padding_size"]
        )
        return (
            weight.dtype == call["params_dtype"]
            and weight.shape[1] == call["embedding_dim"]
            and 0 < call["org_vocab_size"] <= call["num_embeddings"]
            and org_padded % tp_size == 0
            and total_padded == weight.shape[0] * tp_size
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """A row of embedding_dim for each id: in the weight's dtype where unquantized, which a cast of the
        layer changes and params_dtype does not follow, else in params_dtype, what each quantized method of
        vLLM 0.35.0 returns its rows in.
        """
        shape = (*call["input_"].shape, call["embedding_dim"])
        weight = call["weight"]
        unquantized = call["quant_method"] == "UnquantizedEmbeddingMethod" and weight is not None
        dtype = weight.dtype if unquantized else call["params_dtype"]
        return {"output": torch.empty(shape, dtype=dtype, device="meta")}
