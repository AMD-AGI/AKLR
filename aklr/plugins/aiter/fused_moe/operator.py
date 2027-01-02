# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
import os
from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.fused_moe.baseline import FusedMoEBaseline
from aklr.plugins.aiter.fused_moe.initializer import FusedMoEInitializer
from aklr.plugins.aiter.fused_moe.reference import SWIGLU_BF16_ROWS, Activation, FusedMoEReference

PER_1X32 = 3

n_tokens = Axis(name="n_tokens", description="token rows")
model_dim = Axis(name="model_dim", description="hidden size")
n_experts = Axis(name="n_experts", description="local experts")
global_experts = Axis(name="global_experts", description="experts across all ranks")
topk = Axis(name="topk", description="routes per token")
gate_up_rows = Axis(name="gate_up_rows", description="twice the intermediate size, once for ReLU²")
model_bytes = Axis(name="model_bytes", description="packed pairs per gate or up row")
inter_bytes = Axis(name="inter_bytes", description="packed pairs per down row")
scale_batches = Axis(
    name="scale_batches", description="one for a matrix spanning the local experts, else them"
)
gate_scale_rows = Axis(name="gate_scale_rows", description="gate and up scale rows per batch")
down_scale_rows = Axis(name="down_scale_rows", description="down scale rows per batch")
model_blocks = Axis(name="model_blocks", description="padded groups of 32 hidden columns")
inter_blocks = Axis(name="inter_blocks", description="padded groups of 32 intermediate columns")
counter = Axis(name="counter", description="entries in the local token counter")

_BF16 = (torch.bfloat16,)
_HALF = (torch.bfloat16, torch.float16)
_FP4 = (torch.float4_e2m1fn_x2,)
_E8M0 = (torch.float8_e8m0fnu, torch.uint8)
_I32 = (torch.int32,)
_HIDDEN = (n_tokens, model_dim)
_UNUSED = (
    "a1_scale",
    "a2_scale",
    "bias1",
    "bias2",
    "ep_source_token_map",
    "quant_dtype_a2",
    "w1_global_scale",
    "w2_global_scale",
)
# The activation dtypes on whose paths aiter writes an FP16 output right, by activation.
_FP16_OUTPUT = {
    Activation.SILU: (torch.float4_e2m1fn_x2, torch.float8_e4m3fn),
    Activation.SWIGLU: (torch.float4_e2m1fn_x2,),
}
# aiter keeps a route's top-k slot in an int32's top byte; past 128 slots only its SwiGLU port is right.
_SLOTS = 128


class _MoEDefinition(Definition):
    """Represent flat scale matrices as one batch for matching, without copying their bytes."""

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        for name in ("w1_scale", "w2_scale"):
            scale = call[name]
            if isinstance(scale, torch.Tensor) and scale.ndim == 2:
                call[name] = scale.unsqueeze(0)
        if call["swiglu_limit"] == 0:
            call["swiglu_limit"] = None
        if call["dtype"] == torch.bfloat16:
            call["dtype"] = None
        if _has_activation_choice(call):  # the environment's where the call does not say
            call["quant_dtype_a"] = _activation_dtype(call)
        return call


def _has_activation_choice(call: dict[str, Any]) -> bool:
    """Whether the server's settings choose the dtype of the activations."""
    return bool(call["activation"] == Activation.SITUV2 or call["gate_mode"] == "interleave")


def _activation_dtype(call: dict[str, Any]) -> torch.dtype | None:
    """The dtype aiter quantizes the call's activations to."""
    from aiter.fused_moe import resolve_activation_dtype

    if call["quant_dtype_a"] is not None:
        return call["quant_dtype_a"]  # type: ignore[no-any-return]  # a call's values have no type
    x, w1 = call["hidden_states"], call["w1"]
    return resolve_activation_dtype(  # type: ignore[no-any-return]  # aiter is not installed for lint
        PER_1X32,
        w1.dtype,
        activation=call["activation"],
        gate_mode=call["gate_mode"],
        M=x.shape[0],
        hidden_dtype=x.dtype,
        gate_up_interleave=getattr(w1, "gate_up_interleave", None),
    )


def _zero(description: str) -> Scalar:
    return Scalar(type=int, description=description, values=(0,), optional=True, default=0)


def _scatter(description: str) -> Scalar:
    return Scalar(type=int, description=description, optional=True, default=0)


def _scales_match(scale: torch.Tensor, experts: int, rows: int, fan_in: int) -> bool:
    cols = (fan_in + 255) // 256 * 8
    return scale.shape in ((experts, rows, cols), (1, experts * rows, cols))


def _overlaps(output: torch.Tensor | None, hidden: torch.Tensor) -> bool:
    """aiter zeroes the output before it reads the input, so it declines one sharing a byte with it."""
    if output is None:
        return False
    start, end = output.data_ptr(), output.data_ptr() + output.nbytes
    return start < hidden.data_ptr() + hidden.nbytes and hidden.data_ptr() < end


def _weights_first(call: dict[str, Any]) -> bool:
    """aiter weighs the routes before the activation only on its CK path, which clamps nothing, needs a
    multiple of 256 intermediate columns and faults once aiter splits K.
    """
    from aiter.fused_moe import get_ksplit, get_padded_M

    tokens, width = call["hidden_states"].shape
    experts, routes = call["w1"].shape[0], call["topk_ids"].shape[1]
    inter = call["w2"].shape[2] * 2
    return (
        call["activation"] == Activation.SILU
        and call["gate_mode"] == "separated"
        and call["swiglu_limit"] in (None, math.inf)
        and inter % 256 == 0
        and get_ksplit(get_padded_M(tokens), routes, experts, inter, width) <= 1
    )


def _shape_matches(call: dict[str, Any]) -> bool:
    tokens, width = call["hidden_states"].shape
    experts, rows, packed = call["w1"].shape
    inter = call["w2"].shape[2] * 2
    routes = call["topk_ids"].shape[1]
    mask = call["expert_mask"]
    local = call["num_local_tokens"]
    projections = 1 if call["activation"] == Activation.RELU2 else 2
    return (
        tokens >= 1
        and experts >= 1
        and 1 <= routes <= (experts if mask is None else mask.numel())
        and width >= 128
        and rows >= 256
        and width % 128 == rows % 256 == 0
        and packed * 2 == width
        and rows == projections * inter
        and _scales_match(call["w1_scale"], experts, rows, width)
        and _scales_match(call["w2_scale"], experts, width, inter)
        and (local is None or (local.numel() >= 1 and call["gate_mode"] == "interleave"))
    )


def _activation_matches(call: dict[str, Any]) -> bool:
    activation, mode = call["activation"], call["gate_mode"]
    limit = call["swiglu_limit"]
    if activation == Activation.SITUV2 and (
        limit is not None or call["beta"] is None or call["linear_beta"] is None
    ):
        return False
    if call["quant_dtype_a"] is not None and not _has_activation_choice(call):
        return False
    if activation not in (Activation.SITUV2, Activation.RELU2) and not (limit is None or limit > 0):
        return False

    x, w1 = call["hidden_states"], call["w1"]
    quantized = _activation_dtype(call)
    if call["doweight_stage1"] and not _weights_first(call):
        return False
    if call["dtype"] is not None and quantized not in _FP16_OUTPUT.get(activation, ()):
        return False
    # aiter runs a BF16 SwiGLU off a multiple of 256 on a port that keeps every slot but takes no mask.
    port = activation == Activation.SWIGLU and quantized == torch.bfloat16 and call["w2"].shape[2] % 128 != 0
    if call["topk_ids"].shape[1] > _SLOTS and not port:
        return False
    if port and call["expert_mask"] is not None:
        return False
    # aiter reads one is_shuffled mark as both, except on the paths of ReLU², doweight and the port.
    if not all(getattr(call[name], "is_shuffled", False) for name in ("w1", "w2")) and (
        activation == Activation.RELU2 or call["doweight_stage1"] or port
    ):
        return False
    if activation == Activation.SITUV2:
        if mode == "interleave":
            return quantized == torch.float8_e4m3fn
        return quantized == torch.float4_e2m1fn_x2 and call["expert_mask"] is None
    if x.shape[1] % 256:
        return False
    if activation == Activation.RELU2:
        return mode == "separated"
    if mode == "interleave":
        # not bf16: a kernel in fp8 is less exact. A w1 marked False has its gate rows before its up rows.
        return quantized == torch.float8_e4m3fn and getattr(w1, "gate_up_interleave", None) is not False
    return activation == Activation.SILU or (
        (quantized == torch.float4_e2m1fn_x2) == (x.shape[0] >= SWIGLU_BF16_ROWS)
    )


@aiter_op(target="fused_moe", op_version=2, version=">=0.1.30", path="aiter/fused_moe.py")
class FusedMoE(Operator):
    """Route BF16 tokens through shuffled MXFP4 experts and weight their down projections."""

    name = "aiter.fused_moe@2"
    requires = {"aiter": ">=0.1.30"}
    definition = _MoEDefinition(
        description="Expert projections with SiLU, clamped SwiGLU, SiTUv2 or ReLU² and a weighted top-k sum.",
        inputs={
            "hidden_states": Tensor(shape=_HIDDEN, dtypes=_BF16, description="input tokens"),
            "w1": Tensor(
                shape=(n_experts, gate_up_rows, model_bytes), dtypes=_FP4, description="gate and up"
            ),
            "w2": Tensor(shape=(n_experts, model_dim, inter_bytes), dtypes=_FP4, description="down"),
            "topk_weight": Tensor(
                shape=(n_tokens, topk), dtypes=(torch.float32,), description="route weights"
            ),
            "topk_ids": Tensor(shape=(n_tokens, topk), dtypes=_I32, description="global expert ids"),
            "expert_mask": Tensor(
                shape=(global_experts,), dtypes=_I32, description="local experts", optional=True
            ),
            "activation": Scalar(
                type=int,
                values=tuple(Activation),
                description="activation",
                optional=True,
                default=Activation.SILU.value,  # an int: a workload's JSON holds an enum by its name
            ),
            "quant_type": Scalar(
                type=int, values=(PER_1X32,), description="weight quantization", optional=True, default=0
            ),
            "doweight_stage1": Scalar(
                type=bool, description="weight before activation", optional=True, default=False
            ),
            "w1_scale": Tensor(
                shape=(scale_batches, gate_scale_rows, model_blocks),
                dtypes=_E8M0,
                description="gate and up scales",
                optional=True,
            ),
            "w2_scale": Tensor(
                shape=(scale_batches, down_scale_rows, inter_blocks),
                dtypes=_E8M0,
                description="down scales",
                optional=True,
            ),
            "a1_scale": Tensor(
                shape=_HIDDEN, dtypes=(torch.float32,), description="input scales", optional=True
            ),
            "a2_scale": Tensor(
                shape=_HIDDEN, dtypes=(torch.float32,), description="intermediate scales", optional=True
            ),
            "block_size_M": Scalar(
                type=int, description="sort tile, -1 for aiter's", optional=True, default=-1
            ),
            "num_local_tokens": Tensor(
                shape=(counter,), dtypes=_I32, description="valid token count", optional=True
            ),
            "moe_sorting_dispatch_policy": Scalar(
                type=int, description="sort policy", optional=True, default=0
            ),
            "dtype": Scalar(type=torch.dtype, values=_HALF, description="output dtype", optional=True),
            "hidden_pad": _zero("hidden padding"),
            "intermediate_pad": _zero("intermediate padding"),
            "bias1": Tensor(
                shape=(n_experts, gate_up_rows), dtypes=_BF16, description="gate and up bias", optional=True
            ),
            "bias2": Tensor(
                shape=(n_experts, model_dim), dtypes=_BF16, description="down bias", optional=True
            ),
            "splitk": Scalar(type=int, description="requested K split", optional=True, default=0),
            "swiglu_limit": Scalar(type=float, description="clamp before activation", optional=True),
            "beta": Scalar(type=float, description="SiTUv2 gate saturation", optional=True),
            "linear_beta": Scalar(type=float, description="SiTUv2 up saturation", optional=True),
            "gate_mode": Scalar(
                type=str,
                values=("separated", "interleave"),
                description="gate and up row order",
                optional=True,
                default="separated",
            ),
            "ep_arena_handle": _scatter("scatter arena"),
            "ep_combine_input_offset": _scatter("combine offset"),
            "ep_slot_stride_bytes": _scatter("scatter stride"),
            "ep_max_tokens_per_rank": _scatter("scatter capacity"),
            "ep_world_size": _scatter("scatter group size"),
            "ep_combine_quant": _scatter("combine quantization"),
            "ep_source_token_map": Tensor(
                shape=(n_tokens,), dtypes=_I32, description="scatter destinations", optional=True
            ),
            "output": Tensor(
                shape=_HIDDEN, dtypes=_HALF, description="destination", optional=True, mutable=True
            ),
            "quant_type_a": Scalar(
                type=int,
                values=(PER_1X32,),
                description="activation quantization, as quant_type",
                optional=True,
            ),
            "quant_dtype_a": Scalar(type=torch.dtype, description="stage one dtype override", optional=True),
            "quant_dtype_a2": Scalar(type=torch.dtype, description="stage two dtype override", optional=True),
            "herd_topk": _zero("HERD candidates"),
            "herd_routed_scaling_factor": Scalar(
                type=float, description="HERD scale", optional=True, default=1.0
            ),
            "deterministic": Scalar(
                type=bool, values=(False,), description="fixed reduction order", optional=True, default=False
            ),
            "w1_global_scale": Tensor(
                shape=(n_experts, counter),
                dtypes=(torch.float32,),
                description="NVFP4 gate and up scales",
                optional=True,
            ),
            "w2_global_scale": Tensor(
                shape=(n_experts,), dtypes=(torch.float32,), description="NVFP4 down scales", optional=True
            ),
        },
        outputs={"output": Tensor(shape=_HIDDEN, dtypes=_HALF, description="weighted sum", mutable=True)},
    )
    reference = FusedMoEReference
    baseline = FusedMoEBaseline
    initializer = FusedMoEInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call) or any(call[name] is not None for name in _UNUSED):
            return False
        if call["w1_scale"] is None or call["w2_scale"] is None:
            return False
        output = call["output"]
        if output is not None and output.dtype != (call["dtype"] or call["hidden_states"].dtype):
            return False
        if _overlaps(output, call["hidden_states"]):
            return False
        return (
            any(getattr(call[name], "is_shuffled", False) for name in ("w1", "w2"))
            and all(
                t.is_contiguous()
                and not t.is_neg()
                and t.data_ptr() % 16 == 0
                and t.device == call["hidden_states"].device
                for t in call.values()
                if isinstance(t, torch.Tensor)
            )
            and _shape_matches(call)
            and _activation_matches(call)
        )

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        negative = any(t.is_neg() for t in call.values() if isinstance(t, torch.Tensor))
        return (
            *super().fingerprint(call),
            negative,
            os.getenv("AITER_SITUV2_A8W4"),
            os.getenv("AITER_SITUV2_A4W4"),
            os.getenv("AITER_BF16_FP8_MOE_BOUND"),
            _overlaps(call["output"], call["hidden_states"]),
        )
