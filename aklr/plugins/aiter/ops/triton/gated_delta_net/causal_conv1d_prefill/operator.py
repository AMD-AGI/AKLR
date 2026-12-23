# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.triton.gated_delta_net.causal_conv1d_prefill.baseline import (
    CausalConv1dSplitQkvBaseline,
)
from aklr.plugins.aiter.ops.triton.gated_delta_net.causal_conv1d_prefill.initializer import (
    CausalConv1dSplitQkvInitializer,
)
from aklr.plugins.aiter.ops.triton.gated_delta_net.causal_conv1d_prefill.reference import (
    CausalConv1dSplitQkvReference,
)

FLOATS = (torch.bfloat16, torch.float16, torch.float32, torch.float64)
INTS = (torch.int32, torch.int64)
SIGNED = (*INTS, torch.int16, torch.int8)

dim = Axis(name="dim", description="channels, packed q | k | v: 2 * k_dim + v_dim")
n_tokens = Axis(name="n_tokens", description="tokens of every sequence, back to back")
width = Axis(name="width", description="taps of the convolution")
n_lines = Axis(name="n_lines", description="lines of the convolution state")
state_columns = Axis(name="state_columns", description="inputs a state line has room for: width - 1 or more")
n_offsets = Axis(name="n_offsets", description="sequences + 1")
n_indices = Axis(name="n_indices", description="values of cache_indices, at least the sequences")
n_flags = Axis(name="n_flags", description="values of has_initial_state, at least the sequences")
k_columns = Axis(name="k_columns", description="channels of q, and of k: k_dim")
v_columns = Axis(name="v_columns", description="channels of v: v_dim")


class _CausalConv1dSplitQkvDefinition(Definition):
    """Reads bias and has_initial_state of [n, 1] or [1, n], and cache_indices of [n, 1], as of [n]. Each is a
    view; the scalars stay as given.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        for name, axes in (("bias", (0, 1)), ("cache_indices", (1,)), ("has_initial_state", (0, 1))):
            tensor = call[name]
            if isinstance(tensor, torch.Tensor) and tensor.dim() == 2:
                unit = next((axis for axis in axes if tensor.shape[axis] == 1), None)
                if unit is not None:
                    call[name] = tensor.squeeze(unit)
        return call


@aiter_op(
    target="causal_conv1d_split_qkv",
    op_version=1,
    version=">=0.1.30,<0.1.32",
    path="aiter/ops/triton/gated_delta_net/causal_conv1d_prefill.py",
)
class CausalConv1dSplitQkv(Operator):
    """aiter's causal depthwise convolution of a prefill, its output split into q, k and v."""

    name = "aiter.causal_conv1d_split_qkv@1"
    requires = {"aiter": ">=0.1.30,<0.1.32"}
    # An input after bias that aiter requires is optional here: a torch custom op takes no required input
    # after an optional one. supports refuses it left out.
    definition = _CausalConv1dSplitQkvDefinition(
        description=(
            "y[c, t] = activation(sum_j weight[c, j] * window[c, t + j] + bias[c]) per sequence and channel,"
            " window being the sequence's state, or zeros, then its inputs; q, k and v are y's channels in"
            " order, a row a token. The state line of each sequence is left with the last width - 1 inputs of"
            " its window, oldest first. A sequence that is empty, or whose cache index is pad_slot_id, is"
            " skipped. A kernel gets the tensors as the caller passed them: bias and has_initial_state maybe"
            " of [n, 1] or [1, n], cache_indices of [n, 1]"
        ),
        inputs={
            "x": Tensor(shape=(dim, n_tokens), dtypes=FLOATS, description="inputs, a column a token"),
            "weight": Tensor(
                shape=(dim, width),
                dtypes=FLOATS,
                description="taps of each channel, the oldest input's first",
            ),
            "bias": Tensor(shape=(dim,), dtypes=FLOATS, description="added per channel", optional=True),
            "conv_states": Tensor(
                shape=(n_lines, dim, state_columns),
                dtypes=FLOATS,
                description="the state lines; the first width - 1 columns are read and written",
                optional=True,
                mutable=True,
            ),
            "query_start_loc": Tensor(
                shape=(n_offsets,),
                dtypes=INTS,
                description="sequence s is tokens query_start_loc[s]:query_start_loc[s + 1]",
                optional=True,
            ),
            "k_dim": Scalar(type=int, description="channels of q, and of k", optional=True),
            "v_dim": Scalar(type=int, description="channels of v", optional=True),
            "cache_indices": Tensor(
                shape=(n_indices,),
                dtypes=SIGNED,
                description="each sequence's state line; None is line s for sequence s",
                optional=True,
            ),
            "has_initial_state": Tensor(
                shape=(n_flags,),
                dtypes=(torch.bool, torch.uint8, *SIGNED, *FLOATS),
                description="nonzero for a sequence that starts from its state line; None is from zeros",
                optional=True,
            ),
            "activation": Scalar(
                type=str,
                description="silu, or swish, its other name; anything else applies none",
                optional=True,
                default="silu",
            ),
            "pad_slot_id": Scalar(
                type=int,
                description="the cache index of a sequence to skip; None skips none",
                optional=True,
                default=-1,
            ),
            "block_m": Scalar(
                type=int, description="tokens of a tile of aiter's kernel", optional=True, default=64
            ),
            "block_n": Scalar(
                type=int, description="channels of a tile of aiter's kernel", optional=True, default=32
            ),
            "num_warps": Scalar(type=int, description="warps of aiter's kernel", optional=True, default=4),
            # an object of the caller's; int because torch.compile takes only types of torch's schemas
            "metadata": Scalar(
                type=int,
                description="where aiter keeps its own schedule of query_start_loc; a workload that writes it"
                " None is for calls without one only",
                optional=True,
                default=None,
            ),
            "preserve_input_dtype": Scalar(
                type=bool,
                description="return x's dtype, not conv_states'",
                optional=True,
                default=False,
            ),
        },
        outputs={
            "q": Tensor(shape=(n_tokens, k_columns), dtypes=FLOATS, description="queries", mutable=True),
            "k": Tensor(shape=(n_tokens, k_columns), dtypes=FLOATS, description="keys", mutable=True),
            "v": Tensor(shape=(n_tokens, v_columns), dtypes=FLOATS, description="values", mutable=True),
        },
    )

    reference = CausalConv1dSplitQkvReference
    baseline = CausalConv1dSplitQkvBaseline
    initializer = CausalConv1dSplitQkvInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        # metadata is a new object each step and may not be hashable; a workload tells only whether it is None
        return super().fingerprint(call | {"metadata": call["metadata"] is not None})

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: the inputs aiter requires are given, and the convolution has 2
        to 4 taps.
        """
        required = ("conv_states", "query_start_loc", "k_dim", "v_dim")
        return (
            super().supports(call)
            and all(call[name] is not None for name in required)
            and call["weight"].shape[1] in (2, 3, 4)
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        dtype = call["x" if call["preserve_input_dtype"] else "conv_states"].dtype
        columns = {"q": call["k_dim"], "k": call["k_dim"], "v": call["v_dim"]}
        tokens = call["x"].shape[1]
        return {name: torch.empty(tokens, size, dtype=dtype, device="meta") for name, size in columns.items()}
