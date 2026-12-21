# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import os
from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.fused_moe.baseline import FusedMoEBaseline
from aklr.plugins.aiter.fused_moe.initializer import FusedMoEInitializer
from aklr.plugins.aiter.fused_moe.layout import PER_1X32, SILU, SITUV2, SWIGLU, SWIGLU_BF16_ROWS, flat_scales
from aklr.plugins.aiter.fused_moe.reference import FusedMoEReference

n_tokens = Axis(name="n_tokens", description="token rows")
model_dim = Axis(name="model_dim", description="hidden size")
n_experts = Axis(name="n_experts", description="local experts")
global_experts = Axis(name="global_experts", description="experts across all ranks")
topk = Axis(name="topk", description="routes per token")
gate_up_rows = Axis(name="gate_up_rows", description="twice the intermediate size")
model_bytes = Axis(name="model_bytes", description="packed pairs per gate or up row")
inter_bytes = Axis(name="inter_bytes", description="packed pairs per down row")
scale_batches = Axis(name="scale_batches", description="one for flat scales, otherwise the local experts")
gate_scale_rows = Axis(name="gate_scale_rows", description="gate and up scale rows per batch")
down_scale_rows = Axis(name="down_scale_rows", description="down scale rows per batch")
model_blocks = Axis(name="model_blocks", description="padded groups of 32 hidden columns")
inter_blocks = Axis(name="inter_blocks", description="padded groups of 32 intermediate columns")
counter = Axis(name="counter", description="entries in the local token counter")

_BF16 = (torch.bfloat16,)
_FP4 = (torch.float4_e2m1fn_x2,)
_E8M0 = (torch.float8_e8m0fnu,)
_I32 = (torch.int32,)
_HIDDEN = (n_tokens, model_dim)
_UNUSED = (
    "a1_scale",
    "a2_scale",
    "bias1",
    "bias2",
    "ep_source_token_map",
    "quant_type_a",
    "quant_dtype_a",
    "quant_dtype_a2",
    "w1_global_scale",
    "w2_global_scale",
)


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
        return call


def _zero(description: str) -> Scalar:
    return Scalar(type=int, description=description, values=(0,), optional=True, default=0)


def _shape_matches(call: dict[str, Any]) -> bool:
    tokens, width = call["hidden_states"].shape
    experts, rows, packed = call["w1"].shape
    routes = call["topk_ids"].shape[1]
    mask = call["expert_mask"]
    total = experts if mask is None else mask.numel()
    local = call["num_local_tokens"]
    flat = flat_scales(call["activation"], call["gate_mode"])
    batches = 1 if flat else experts
    group = experts if flat else 1
    return (
        1 <= tokens <= 65536
        and 1 <= experts <= total <= 1024
        and 1 <= routes <= min(32, total)
        and 128 <= width <= 16384
        and 256 <= rows <= 32768
        and width % 128 == rows % 256 == 0
        and packed * 2 == width
        and call["w2"].shape[2] * 4 == rows
        and call["w1_scale"].shape == (batches, group * rows, (width + 255) // 256 * 8)
        and call["w2_scale"].shape == (batches, group * width, (rows + 511) // 512 * 8)
        and (local is None or (local.numel() == 1 and mask is not None and call["gate_mode"] == "interleave"))
    )


def _activation_matches(call: dict[str, Any]) -> bool:
    activation, mode = call["activation"], call["gate_mode"]
    limit = call["swiglu_limit"]
    if activation == SITUV2:
        if limit is not None or call["beta"] is None or call["linear_beta"] is None:
            return False
    elif call["beta"] is not None or call["linear_beta"] is not None:
        return False
    if activation == SILU:
        if mode == "interleave":
            return limit is not None and limit >= 7
        return limit is None and call["hidden_states"].shape[1] % 256 == call["w1"].shape[1] % 512 == 0

    from aiter.fused_moe import resolve_activation_dtype

    x, w1 = call["hidden_states"], call["w1"]
    quantized = resolve_activation_dtype(
        PER_1X32,
        w1.dtype,
        activation=activation,
        gate_mode=mode,
        M=x.shape[0],
        hidden_dtype=x.dtype,
        gate_up_interleave=getattr(w1, "gate_up_interleave", None),
    )
    if activation == SITUV2:
        if mode == "interleave":
            return quantized == torch.float8_e4m3fn
        return quantized == torch.float4_e2m1fn_x2 and call["expert_mask"] is None
    return (
        mode == "separated"
        and limit is not None
        and limit >= 7
        and x.shape[1] % 512 == 0
        and (quantized == torch.float4_e2m1fn_x2) == (x.shape[0] >= SWIGLU_BF16_ROWS)
    )


@aiter_op(target="fused_moe", op_version=2, version=">=0.1.30", path="aiter/fused_moe.py")
class FusedMoE(Operator):
    """Route BF16 tokens through shuffled MXFP4 experts and weight their down projections."""

    name = "aiter.fused_moe@2"
    requires = {"aiter": ">=0.1.30"}
    definition = _MoEDefinition(
        description="Two expert projections with SiLU, clamped SwiGLU or SiTUv2 and a weighted top-k sum.",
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
                type=int, values=(SILU, SWIGLU, SITUV2), description="activation", optional=True, default=SILU
            ),
            "quant_type": Scalar(
                type=int, values=(PER_1X32,), description="weight quantization", optional=True, default=0
            ),
            "doweight_stage1": Scalar(
                type=bool,
                values=(False,),
                description="weight before activation",
                optional=True,
                default=False,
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
                type=int, values=(-1,), description="automatic tile", optional=True, default=-1
            ),
            "num_local_tokens": Tensor(
                shape=(counter,), dtypes=_I32, description="valid token count", optional=True
            ),
            "moe_sorting_dispatch_policy": Scalar(
                type=int, description="sort policy", optional=True, default=0
            ),
            "dtype": Scalar(type=torch.dtype, values=_BF16, description="output dtype", optional=True),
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
            "ep_arena_handle": _zero("scatter arena"),
            "ep_combine_input_offset": _zero("combine offset"),
            "ep_slot_stride_bytes": _zero("scatter stride"),
            "ep_max_tokens_per_rank": _zero("scatter capacity"),
            "ep_world_size": _zero("scatter group size"),
            "ep_combine_quant": _zero("combine quantization"),
            "ep_source_token_map": Tensor(
                shape=(n_tokens,), dtypes=_I32, description="scatter destinations", optional=True
            ),
            "output": Tensor(
                shape=_HIDDEN, dtypes=_BF16, description="destination", optional=True, mutable=True
            ),
            "quant_type_a": Scalar(type=int, description="activation quantization override", optional=True),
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
        outputs={"output": Tensor(shape=_HIDDEN, dtypes=_BF16, description="weighted sum", mutable=True)},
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
        return (
            all(getattr(call[name], "is_shuffled", False) for name in ("w1", "w2"))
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
        )
