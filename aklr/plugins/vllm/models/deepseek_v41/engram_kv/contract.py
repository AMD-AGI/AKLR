# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The two Engram layers' ``wkv`` outputs of a DeepSeek-V4.1-Flash step, whole on every rank of the TP group, from
each rank's staged embedding rows and its column shard of each layer's ``wkv`` (vLLM 0.35.0's ROCm Engram,
``models/deepseek_v41/amd/engram.py``).

vLLM runs each layer's projection at that layer: the TP all-gather of the staged rows along the hash columns
(``Engram.embed``), then the rank's shard of the MXFP8 GEMM (``rocm_mxfp8_block32_gemm_quant``), whose output is the
rank's slice of each key and of the value. Neither reads the residual stream, so both layers' run here at once, and
every rank ends with the whole output of each, which vLLM's unsharded gate (``Engram._post_wkv``) reads without
another exchange.

It has ``ranks="tp_size"``: every rank of torch.distributed's default group calls it once a step, rank p with its own
rows (its shard of the hash columns) and its own shards of the two projections."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    tolerance,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.deepseek_v41.engram_kv.baseline import EngramKvBaseline
from aklr.plugins.vllm.models.deepseek_v41.engram_kv.reference import EngramKvReference

__all__ = ["CONTRACTS", "DEEPSEEK_V41_ENGRAM_KV"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_U8 = DTypeSpec(any_of=(DType.UINT8,))
# an E8M0 code of a 32 x 32 block scale, around 2^0 as the checkpoint's are
_E8M0 = IntRangeDistribution(lo=120, hi=127)


def _rows(layer):
    return TensorSpec(
        description=f"This rank's staged embedding rows of Engram layer {layer}: its hash columns of each token.",
        shape=("n_tokens", "local_heads", "head_dim"),
        dtype=_BF16,
        distribution=FiniteDistribution(),
    )


def _wkv(layer):
    return {
        f"wkv{layer}": TensorSpec(
            description=f"This rank's shard of Engram layer {layer}'s wkv: its slice of each key, then of the value.",
            shape=("n_cols", "in_dim"),
            dtype=_FP8,
            distribution=LecunNormalDistribution(fan_in="in_dim"),
            lifetime="weight",
        ),
        f"wkv{layer}_scale": TensorSpec(
            description=f"The E8M0 scale code of each 32 x 32 block of wkv{layer}.",
            shape=("col_blocks", "in_blocks"),
            dtype=_U8,
            distribution=_E8M0,
            lifetime="weight",
        ),
    }


DEEPSEEK_V41_ENGRAM_KV = OpContract(
    contract_id="deepseek_v41_engram_kv@1.0",
    description=(
        "Both Engram layers' wkv outputs of a step, every rank's columns side by side. Layer i's input x_i "
        "[n_tokens, in_dim] is every rank's rows_i, each flattened over its hash columns, side by side in rank order "
        "(vLLM's all-gather along the hash columns). Each 32 columns of a token's x_i are MXFP8-quantized as vLLM's "
        "activation quant: amax = max(max |x|, 2^-126) in float32, the code s = clamp(ceil(log2(amax / 448)) + 127, "
        "0, 254), the values x * 2^(127 - s) rounded to e4m3, worth that times 2^(s - 127). Rank p's wkv_i "
        "[n_cols, in_dim] (e4m3, each 32 x 32 block times 2^(code - 127)) holds w = n_cols / 5 columns of each of "
        "the five groups of the output (the four keys, then the value; each group tp_size * w wide): its row g * w + "
        "j is the output's column g * tp_size * w + p * w + j. kv[i, t, c] is the sum over in_dim of the dequantized "
        "products of token t's quantized x_i and that column's row, in float32, rounded to bf16; the same on every "
        "rank."
    ),
    op_type="engram_kv",
    axes={
        "n_tokens": axis("Tokens of the step, every rank's alike.", 1, 64, is_var=True),
        "local_heads": axis("Hash columns of a rank's shard of an Engram table.", 1, 64),
        "head_dim": axis("An embedding row's width.", 32, 1024, multiple_of=32),
        "in_dim": axis("wkv's input width: every rank's hash columns of a token.", 32, 2**16, multiple_of=32),
        "n_cols": axis(
            "A rank's wkv output columns: its slice of each key and of the value.",
            160,
            2**16,
            multiple_of=160,
        ),
        "kv_cols": axis("wkv's whole output: the four keys and the value.", 160, 2**18, multiple_of=160),
        "col_blocks": derived_axis("32-blocks of a rank's wkv rows.", "n_cols // 32"),
        "in_blocks": derived_axis("32-blocks of wkv's input.", "in_dim // 32"),
    },
    attrs={"tp_size": attr("Ranks of the TP group.", 4, default=4, param_name="tp_size")},
    constraints=(
        "in_dim == local_heads * head_dim * tp_size",
        "kv_cols == n_cols * tp_size",
    ),
    inputs={
        "rows0": _rows(0),
        "rows1": _rows(1),
        **_wkv(0),
        **_wkv(1),
    },
    outputs={
        "kv": TensorSpec(
            description="Each layer's wkv output of each token, whole: [layer, token, the keys then the value].",
            shape=(2, "n_tokens", "kv_cols"),
            dtype=_BF16,
            error_bounds=tolerance(DType.BFLOAT16),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=EngramKvReference(),
    baseline=EngramKvBaseline(),
)

CONTRACTS = (DEEPSEEK_V41_ENGRAM_KV,)
