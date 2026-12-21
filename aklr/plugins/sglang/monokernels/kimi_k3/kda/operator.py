# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3 KDA layer's attention on one rank in a target-verify step, from the stream entering the layer
to o_proj's input: one operator for the model's KDA layers that have an MoE, whichever rows of the bank they
read.
"""

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.monokernels.kimi_k3.kda.baseline import KimiK3KdaBaseline
from aklr.plugins.sglang.monokernels.kimi_k3.kda.initializer import KimiK3KdaInitializer
from aklr.plugins.sglang.monokernels.kimi_k3.kda.reference import KimiK3KdaReference

BF16 = (torch.bfloat16,)
FP32 = (torch.float32,)
INT32 = (torch.int32,)

rows = Axis(name="rows", description="tokens of the step, a row each: requests * steps, a request's in order")
d_model = Axis(name="d_model", description="values of the stream's row: 7168")
bank_rows = Axis(name="bank_rows", description="rows of the bank a token has, one a block of 12 layers: 8")
one = Axis(name="one", description="1, as sglang shapes the tensor")
in_proj_rows = Axis(
    name="in_proj_rows",
    description="rows of the merged in-projection on this rank: 4 * d_proj + d_head + heads, padded to 8s",
)
d_proj = Axis(name="d_proj", description="values of this rank's heads: heads * d_head, 1536 of 12288")
d_head = Axis(name="d_head", description="values of a head's q, k, v and gate: 128")
heads = Axis(name="heads", description="heads on this rank: 12 of 96")
conv_dim = Axis(name="conv_dim", description="channels of the convolution: q, k and v, 3 * d_proj")
conv_taps = Axis(name="conv_taps", description="inputs a convolution output is of: 4")
conv_hist = Axis(name="conv_hist", description="inputs the convolution keeps of the past: conv_taps - 1")
slots = Axis(name="slots", description="slots of the KDA state pool, one a running request and a spare")
requests = Axis(name="requests", description="requests of the step")
lines = Axis(name="lines", description="lines of the verify steps' scratch, one a request and a spare")
steps = Axis(name="steps", description="tokens of a request in the step: the token and its drafts, 8")
ring_len = Axis(name="ring_len", description="rows of a slot's ReplaySSM ring: 16")


def _every(what: str) -> str:
    return f"{what}; the same on every rank"


def _own(what: str) -> str:
    return f"{what}; this rank's shard"


def _norm(axis: Axis, of: str) -> Tensor:
    return Tensor(shape=(axis,), dtypes=BF16, description=_every(f"{of}'s weight"))


def _ring(shape: tuple[Axis, ...], dtypes: tuple[torch.dtype, ...], what: str) -> Tensor:
    return Tensor(
        shape=shape,
        dtypes=dtypes,
        mutable=True,
        description=_own(
            f"each slot's ReplaySSM ring of {what}: rows 0 to steps - 1 of each request's slot are written,"
            " a row a token, which sglang's commit replays into the memory; the rest is left"
        ),
    )


# the inputs in the order of the function, the tensors sglang's own, as it holds them
INPUTS: dict[str, Tensor | Scalar] = {
    "prefix": Tensor(
        shape=(rows, d_model),
        dtypes=BF16,
        description=_every("the stream entering the layer: the layer before's output, whole"),
    ),
    "bank": Tensor(
        shape=(rows, bank_rows, d_model),
        dtypes=BF16,
        description=_every(
            "each token's bank: the embedding, then the stream at the start of each block of layers,"
            " n_blocks rows so far; the rows past are unset; not written"
        ),
    ),
    "n_blocks": Scalar(type=int, values=tuple(range(1, 9)), description="rows of the bank that are set"),
    "res_proj_weight": Tensor(
        shape=(one, d_model),
        dtypes=BF16,
        description=_every("the projection that scores a row of the attention-side read"),
    ),
    "res_norm_weight": _norm(d_model, "the RMSNorm before that projection"),
    "in_norm_weight": _norm(d_model, "input_layernorm"),
    "in_proj_weight": Tensor(
        shape=(in_proj_rows, d_model),
        dtypes=BF16,
        description=_own(
            "the in-projection as sglang merges it on gfx950: the rows of q, k, v and the output gate"
            " (d_proj each), of the forget gate's f_a (d_head) and of b (heads), then rows of zeros"
        ),
    ),
    "fb_weight": Tensor(
        shape=(d_proj, d_head), dtypes=BF16, description=_own("the forget gate's up-projection, f_b")
    ),
    "conv_weight": Tensor(
        shape=(conv_dim, conv_taps),
        dtypes=FP32,
        description=_own("the convolution's taps of each channel, the oldest input's first"),
    ),
    "conv_state": Tensor(
        shape=(slots, conv_hist, conv_dim),
        dtypes=BF16,
        description=_own(
            "each slot's committed convolution state: the in-projection's q, k, v of the last conv_hist"
            " tokens before the step's, the oldest first; not written"
        ),
    ),
    "cache_indices": Tensor(
        shape=(requests,),
        dtypes=INT32,
        description=(
            "each request's slot of the state pools; negative for a padded row of a captured graph: nothing"
            " of the request's state is read or written, and its rows of core are not defined"
        ),
    ),
    "conv_window": Tensor(
        shape=(lines, steps, conv_hist, conv_dim),
        dtypes=BF16,
        mutable=True,
        description=_own(
            "the verify steps' convolution states: each request's line is written, at step t the state"
            " after the request's token t, which sglang's commit copies to conv_state; the rest is left"
        ),
    ),
    "window_indices": Tensor(
        shape=(requests,),
        dtypes=INT32,
        description="each request's line of conv_window; negative: no line is written for the request",
    ),
    "a_log": Tensor(
        shape=(one, one, heads, one),
        dtypes=FP32,
        description=_own("the log of each head's rate in the forget gate"),
    ),
    "dt_bias": Tensor(shape=(d_proj,), dtypes=FP32, description=_own("the forget gate's bias")),
    "ssm_state": Tensor(
        shape=(slots, heads, d_head, d_head),
        dtypes=FP32,
        description=_own(
            "each slot's committed memory, [head, value, key], before the step's tokens; not written"
        ),
    ),
    "ring_k": _ring((slots, heads, ring_len, d_head), BF16, "keys, before their l2 norm"),
    "ring_v": _ring((slots, heads, ring_len, d_head), BF16, "values"),
    "ring_g": _ring((slots, heads, ring_len, d_head), FP32, "forget gates, the log of the decay"),
    "ring_beta": _ring((slots, heads, ring_len), FP32, "betas"),
    "o_norm_weight": _norm(d_head, "the gated RMSNorm after the delta rule (o_norm)"),
}

# the axes sglang sizes by its server and not by the call's kind: the pools' slots and lines, a ring's rows
SERVER_AXES = ("slots", "lines", "ring_len")
# the state pools, the inputs of such an axis: a kernel reads a slot of one at its address, whatever its size
POOLS = {
    name: arg
    for name, arg in INPUTS.items()
    if isinstance(arg, Tensor) and any(axis.name in SERVER_AXES for axis in arg.shape)
}


def _pool_key(pool: torch.Tensor, arg: Tensor, steps: int) -> tuple[Any, ...]:
    """What of a state pool a fingerprint is of: its dtype and device, its sizes that are not the server's,
    whether a ring holds a request's steps, and whether a slot of it is contiguous.
    """
    sizes = [(axis.name, size) for axis, size in zip(arg.shape, pool.shape, strict=True)]
    return (
        pool.dtype,
        pool.device,
        tuple(size for name, size in sizes if name not in SERVER_AXES),
        all(size >= steps for name, size in sizes if name == "ring_len"),
        pool[:1].is_contiguous(),
    )


def _packed(name: str, tensor: torch.Tensor) -> bool:
    """Whether the tensor is contiguous where it is read by its address: a pool's slot, the bank's row of a
    token, any other tensor whole.
    """
    by = 1 if name in POOLS else 2 if name == "bank" else 0
    return tensor[(slice(1),) * by].is_contiguous()


CORE = Tensor(
    shape=(rows, d_proj),
    dtypes=BF16,
    mutable=True,
    description=_own("the attention's output before o_proj, this rank's heads'"),
)

DESCRIPTION = (
    "The attention of one of Kimi-K3's KDA layers on one rank of a TP group, in a target-verify step of"
    " a chain of draft tokens with the ReplaySSM ring, from the stream prefix entering the layer to"
    " o_proj's input core. The attention-side attention-residual read: of bank's first n_blocks rows and"
    " prefix, a row r scored (r . (res_norm_weight * res_proj_weight)) * rsqrt(mean(r^2) + eps), the"
    " rows mixed by the softmax of their scores, and x = RMSNorm(mix) * in_norm_weight in bf16. The"
    " in-projection x @ in_proj_weight^T in bf16 gives, side by side, q|k|v (3 * d_proj), the output"
    " gate (d_proj), f_a (d_head) and b (heads), a head's d_head values together; a = f_a @ fb_weight^T"
    " in bf16. For each request, its steps tokens in order: the inputs of the convolution are its slot's"
    " conv_state, then the tokens' q|k|v; conv_window's line of the request holds, at step t, the last"
    " conv_hist of them up to token t; a token's convolved q|k|v = silu(sum of the last conv_taps inputs"
    " up to it * conv_weight) in bf16. g = -5 sigmoid(exp(a_log) * (a + dt_bias)) and beta = sigmoid(b)"
    " in fp32; rows 0 to steps - 1 of the slot's rings take the tokens' convolved k and v, g and beta."
    " With q and k l2-normalized over a head (eps 1e-6) and q scaled by d_head^-0.5, the delta rule runs"
    " from the slot's memory S = ssm_state [head, value, key] over the tokens: S = S * exp(g) along key;"
    " S = S + ((v - S k) * beta) k^T; o = S q, in bf16. core = RMSNorm(o) over a head * o_norm_weight *"
    " sigmoid(output gate), in bf16. Every RMSNorm's eps is 1e-5. conv_state and ssm_state, the"
    " committed state, are not written: sglang commits after the step, from conv_window and the rings."
    " bank is not written either: sglang writes its rows itself."
)


class KimiK3Kda(Operator):
    """A Kimi-K3 KDA layer's attention on one rank in a target-verify step, up to o_proj's input."""

    name = "sglang.kimi_k3_kda@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(description=DESCRIPTION, inputs=INPUTS, outputs={"core": CORE})
    reference = KimiK3KdaReference
    baseline = KimiK3KdaBaseline
    initializer = KimiK3KdaInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """As Operator's, a state pool (POOLS) of its definition's dims by _pool_key."""
        pools = {
            name: call[name]
            for name, arg in POOLS.items()
            if isinstance(call[name], torch.Tensor) and call[name].dim() == len(arg.shape)
        }
        steps = pools["conv_window"].shape[1] if "conv_window" in pools else 0
        keys = {name: _pool_key(pool, POOLS[name], steps) for name, pool in pools.items()}
        return super().fingerprint(call | keys)

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the rows are the requests' steps, the projections, the convolution and the
        pools are of the heads' sizes, a ring holds a request's steps, and each tensor is contiguous where it
        is read by its address: a slot of a state pool, a token's row of the bank, any other whole.
        """
        if not super().supports(call):
            return False
        n = cls.axis_sizes(call)
        return (
            n["one"] == 1
            and n["rows"] == n["requests"] * n["steps"]
            and n["d_proj"] == n["heads"] * n["d_head"]
            and n["conv_dim"] == 3 * n["d_proj"]
            and n["conv_hist"] == n["conv_taps"] - 1
            and n["in_proj_rows"] >= 4 * n["d_proj"] + n["d_head"] + n["heads"]
            and n["ring_len"] >= n["steps"]
            and call["n_blocks"] <= n["bank_rows"]
            and all(_packed(name, call[name]) for name, arg in INPUTS.items() if isinstance(arg, Tensor))
        )
