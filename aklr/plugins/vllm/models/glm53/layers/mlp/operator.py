# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Tensor
from aklr.plugins.vllm.models.glm53.layers.mlp.baseline import Glm53MLPFp8Baseline
from aklr.plugins.vllm.models.glm53.layers.mlp.initializer import Glm53MLPFp8Initializer
from aklr.plugins.vllm.models.glm53.layers.mlp.reference import BLOCK, Glm53MLPFp8Reference

BF16 = (torch.bfloat16,)
F32 = (torch.float32,)
# vLLM's fp8 on the GPU: e4m3fnuz on gfx942, to which it turns the checkpoint's e4m3fn, e4m3fn on gfx950
FP8 = (torch.float8_e4m3fnuz, torch.float8_e4m3fn)

m = Axis(name="m", description="tokens")
k = Axis(name="k", description="hidden size")
g = Axis(name="g", description="rows of gate_up_proj's weight on this GPU: its gate rows, then its up rows")
i = Axis(name="i", description="the intermediate size on this GPU")
g_blocks = Axis(name="g_blocks", description="128-blocks of g")
k_blocks = Axis(name="k_blocks", description="128-blocks of k")
i_blocks = Axis(name="i_blocks", description="128-blocks of i")


class Glm53MLPFp8(Operator):
    """The dense MLP of a GLM-5.3 decoder layer on one GPU of a tensor-parallel server: the forward of vLLM's
    DeepseekV2MLP, built with reduce_results=False, which the next layer's norm sums over the GPUs.
    """

    name = "vllm.glm53_mlp_fp8@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "output = down_proj(silu(gate) * up) where gate, up = gate_up_proj(x): the forward of vLLM's"
            " DeepseekV2MLP as a GLM-5.3 server builds it for a dense layer, with fp8 weights and a float32"
            " scale per 128 x 128 block, on gfx942 or gfx950 with aiter's linears (VLLM_ROCM_USE_AITER)."
            " Each linear runs Fp8LinearMethod's block path: its input is quantized to the weights' fp8"
            " dtype per 128 columns of a row, as aiter's per-1x128 quantization does, at a scale of their"
            " largest magnitude over that dtype's largest value (240 for e4m3fnuz, 448 for e4m3fn), to the"
            " nearest code; it is multiplied by the weight's values times their block's scale, accumulated"
            " in float32 and rounded to bf16. gate_up_proj's output"
            " is rounded to bf16, silu(gate) * up too; gate is its first i columns, up its last. output is"
            " this GPU's share, not summed over the GPUs. x is forward's argument, the rest what the layer"
            " holds as vLLM keeps it after loading (on gfx942 the checkpoint's e4m3fn turned to e4m3fnuz"
            " and the scales doubled; a weight's rows may be laid out 256 bytes apart more than k, as"
            " VLLM_ROCM_FP8_PADDING has it)"
        ),
        inputs={
            "x": Tensor(shape=(m, k), dtypes=BF16, description="forward's argument, a row a token"),
            "gate_up_weight": Tensor(
                shape=(g, k),
                dtypes=FP8,
                description="gate_up_proj.weight: this GPU's gate rows, then its up rows",
            ),
            "gate_up_weight_scale_inv": Tensor(
                shape=(g_blocks, k_blocks),
                dtypes=F32,
                description="gate_up_proj.weight_scale_inv: a block's values over its codes",
            ),
            "down_weight": Tensor(
                shape=(k, i), dtypes=FP8, description="down_proj.weight: this GPU's columns"
            ),
            "down_weight_scale_inv": Tensor(
                shape=(k_blocks, i_blocks),
                dtypes=F32,
                description="down_proj.weight_scale_inv: a block's values over its codes",
            ),
        },
        outputs={
            "output": Tensor(
                shape=(m, k), dtypes=BF16, description="this GPU's share of the MLP's output", mutable=True
            ),
        },
    )

    reference = Glm53MLPFp8Reference
    baseline = Glm53MLPFp8Baseline
    initializer = Glm53MLPFp8Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the two weights are of one fp8 dtype, the sizes are those of gate and up and
        whole in 128-blocks, a weight's columns are each next to the one before, and x is contiguous, as
        vLLM quantizes it with aiter only then.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            call["gate_up_weight"].dtype == call["down_weight"].dtype
            and sizes["g"] == 2 * sizes["i"]
            and all(sizes[f"{name}_blocks"] * BLOCK == sizes[name] for name in ("g", "k", "i"))
            and call["gate_up_weight"].stride(-1) == 1
            and call["down_weight"].stride(-1) == 1
            and call["x"].is_contiguous()
        )
