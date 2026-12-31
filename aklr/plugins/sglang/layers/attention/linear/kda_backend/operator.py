# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Tensor
from aklr.plugins.sglang.layers.attention.linear.kda_backend.baseline import KdaConvolvePrefillBaseline
from aklr.plugins.sglang.layers.attention.linear.kda_backend.initializer import KdaConvolvePrefillInitializer
from aklr.plugins.sglang.layers.attention.linear.kda_backend.reference import KdaConvolvePrefillReference

BF16 = (torch.bfloat16,)
FP32 = (torch.float32,)
INT32 = (torch.int32,)

tokens = Axis(name="tokens", description="tokens of the prefill, a row each, one sequence after another")
conv_dim = Axis(name="conv_dim", description="channels: q's, k's and v's, d_proj each")
d_proj = Axis(name="d_proj", description="channels of each of q, k and v on this rank")
slots = Axis(name="slots", description="sequences whose states the pool holds")
history = Axis(name="history", description="inputs a state holds: taps - 1")
taps = Axis(name="taps", description="taps of a channel's convolution")
seqs = Axis(name="seqs", description="sequences of the prefill")
bounds = Axis(name="bounds", description="seqs + 1")


def _plane(name: str) -> Tensor:
    return Tensor(shape=(tokens, d_proj), dtypes=BF16, description=f"{name}'s channels", mutable=True)


class KdaConvolvePrefill(Operator):
    """The causal convolution of a KDA layer's q, k and v in a prefill, and the state it leaves."""

    name = "sglang.kda_convolve_prefill@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "_convolve_prefill of sglang's KDAAttnBackend where q, k and v are as wide and have no bias. A"
            " token's value of a channel is silu(sum of its last taps inputs * conv_weights, the oldest"
            " first), computed in fp32, in bf16. Before a sequence's first token are the inputs its slot of"
            " conv_states holds, or zeros where extend_prefix_lens is 0; the slot is left with the last"
            " history inputs. The rows of a sequence whose slot is -1, sglang's padding, are not defined, and"
            " no state is written"
        ),
        inputs={
            "mixed_qkv": Tensor(shape=(tokens, conv_dim), dtypes=BF16, description="q's, k's, v's inputs"),
            "conv_states": Tensor(
                shape=(slots, conv_dim, history),
                dtypes=BF16,
                mutable=True,
                description="the last inputs of each sequence in the pool, the oldest first",
            ),
            "cache_indices": Tensor(shape=(seqs,), dtypes=INT32, description="each sequence's slot"),
            "conv_weights": Tensor(shape=(conv_dim, taps), dtypes=FP32, description="the oldest's tap first"),
            "query_start_loc": Tensor(
                shape=(bounds,), dtypes=INT32, description="where each sequence's rows start, then tokens"
            ),
            "extend_prefix_lens": Tensor(
                shape=(seqs,), dtypes=INT32, description="the tokens each sequence had before the prefill"
            ),
        },
        outputs={name: _plane(name) for name in ("q", "k", "v")},
    )

    reference = KdaConvolvePrefillReference
    baseline = KdaConvolvePrefillBaseline
    initializer = KdaConvolvePrefillInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the axes are as they say, and a token's channels, and a state's, lie side by
        side, as sglang has them.
        """
        if not super().supports(call):
            return False
        n = cls.axis_sizes(call)
        return (
            n["tokens"] > 0
            and n["conv_dim"] % 3 == 0
            and n["history"] == n["taps"] - 1
            and n["bounds"] == n["seqs"] + 1
            and call["mixed_qkv"].stride(1) == 1
            and call["conv_states"].stride(1) == 1
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows, channels = call["mixed_qkv"].shape
        return {
            name: torch.empty(rows, channels // 3, dtype=torch.bfloat16, device="meta")
            for name in cls.definition.outputs
        }
