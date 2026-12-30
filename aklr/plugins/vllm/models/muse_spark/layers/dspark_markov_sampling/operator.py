# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.vllm.models.muse_spark.layers.dspark_markov_sampling.baseline import (
    MuseSparkDSparkMarkovSamplingBaseline,
)
from aklr.plugins.vllm.models.muse_spark.layers.dspark_markov_sampling.initializer import (
    MuseSparkDSparkMarkovSamplingInitializer,
)
from aklr.plugins.vllm.models.muse_spark.layers.dspark_markov_sampling.reference import (
    MuseSparkDSparkMarkovSamplingReference,
)

n_reqs = Axis(name="n_reqs", description="requests drafted in the step")
n_rounds = Axis(name="n_rounds", description="draft tokens a request, a round each")
n_cols = Axis(name="n_cols", description="this rank's columns of the vocabulary")
vocab = Axis(name="vocab", description="the vocabulary: every rank's columns")
rank = Axis(name="rank", description="width of the Markov embedding")
n_slots = Axis(name="n_slots", description="request slots of the server")


class MuseSparkDSparkMarkovSampling(DistOperator):
    """The sequential sampling of Muse Spark's DSpark draft."""

    name = "vllm.muse_spark_dspark_markov_sampling@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "For round i = 0 .. n_rounds - 1 and each request r, over the whole vocabulary: bias ="
            " bf16(proj_weight @ embed_weight[t]), t being prev[r] in round 0 and the token of round i - 1"
            " after it; biased = bf16(base + bias), base the ranks' logits[r, i] side by side, rank k's from"
            " column k * n_cols on; x = bf16(soft_cap * tanh(biased * multiplier * (1 / soft_cap))), in"
            " float32 before the rounding. tokens[r, i] is the lowest token of the largest score: x /"
            " temperature[s] + noise for a request of slot s = slots[r] >= 0 with a temperature other than 0,"
            " x for any other. A request with a slot stores cache[s, i] = x; the other rows of cache stay as"
            " they are. The noise is vLLM's Gumbel noise of a draft: murmur3 over seeds[s] with i in its high"
            " word, the position positions[r, i] - 1 + 2 ** 30 and the token, as a uniform u in (0, 1), then"
            " -log(-log1p(-u)) in float32. This is vLLM's MuseSparkFusedMarkov.sample"
            " (vllm/models/muse_spark/amd/ops/fused_markov_sampling.py) from the base logits on, with a"
            " replicated cache, float32 noise and a draft vocabulary that is the target's, together with the"
            " gather of the base logits over the ranks in compute_draft_logits. Every rank returns the same"
            " tokens and writes the same cache"
        ),
        inputs={
            "logits": Tensor(
                shape=(n_reqs, n_rounds, n_cols),
                dtypes=(torch.bfloat16,),
                description="the draft head's base logits on this rank's columns",
            ),
            "embed_weight": Tensor(
                shape=(vocab, rank), dtypes=(torch.bfloat16,), description="markov_w1's weight, a row a token"
            ),
            "proj_weight": Tensor(
                shape=(vocab, rank),
                dtypes=(torch.bfloat16,),
                description="markov_w2's weight, whole on every rank",
            ),
            "prev": Tensor(
                shape=(n_reqs,),
                dtypes=(torch.int32,),
                description="each request's token before the first round",
            ),
            "slots": Tensor(
                shape=(n_reqs,),
                dtypes=(torch.int64,),
                description="each request's own slot, -1 for a padding request",
            ),
            "positions": Tensor(
                shape=(n_reqs, n_rounds),
                dtypes=(torch.int64,),
                description="the position of each draft token",
            ),
            "temperature": Tensor(
                shape=(n_slots,), dtypes=(torch.float32,), description="each slot's temperature"
            ),
            "seeds": Tensor(shape=(n_slots,), dtypes=(torch.int64,), description="each slot's sampling seed"),
            "cache": Tensor(
                shape=(n_slots, n_rounds, vocab),
                dtypes=(torch.bfloat16,),
                description="the logits kept to verify the draft tokens with, before temperature",
                mutable=True,
            ),
            "multiplier": Scalar(type=float, description="the draft's output_multiplier"),
            "soft_cap": Scalar(type=float, description="the draft's output_soft_cap_temp"),
        },
        outputs={
            "tokens": Tensor(
                shape=(n_reqs, n_rounds),
                dtypes=(torch.int64,),
                description="each request's draft tokens",
                mutable=True,
            ),
        },
    )
    reference = MuseSparkDSparkMarkovSamplingReference
    baseline = MuseSparkDSparkMarkovSamplingBaseline
    initializer = MuseSparkDSparkMarkovSamplingInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As DistOperator's, and the ranks' columns are the vocabulary and each request can have a slot."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return sizes["n_cols"] * sizes["ranks"] == sizes["vocab"] and sizes["n_reqs"] <= sizes["n_slots"]
