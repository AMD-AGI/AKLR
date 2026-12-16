# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The head of DeepSeek-V4.1's DSpark draft (vLLM's ``DSparkDeepseekV4Model.forward`` after its layers): the post the
last layer owes, settled on the mHC streams, then the streams collapsed into one hidden state by the last layer's
pre-mix. vLLM runs the post as ``mhc_post_torch`` (six launches: casts, a batched float32 GEMM, a product, a sum,
a cast) and the collapse as ``hc_collapse_triton``; the op is both in one launch."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, SqnrBound
from aklr.core.contract.spec import DTypeSpec, LayoutVariant, LayoutVariantsSpec, TensorSpec, axis
from aklr.plugins.vllm.models.deepseek_v41.hc_head.baseline import HcHeadBaseline
from aklr.plugins.vllm.models.deepseek_v41.hc_head.reference import HC, HcHeadReference

__all__ = ["CONTRACTS", "DEEPSEEK_V41_HC_HEAD"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))


def _tensor(description, shape, dtype):
    return TensorSpec(description=description, shape=shape, dtype=dtype, distribution=FiniteDistribution())


DEEPSEEK_V41_HC_HEAD = OpContract(
    contract_id="deepseek_v41_hc_head@1.0",
    description=(
        f"With the {HC} mHC streams of a row: each stream j = bf16(sum over i of comb[i, j] * residual[i] + post[j] * "
        "x), every product and sum in float32 (vLLM's mhc_post_torch); out = bf16(sum over j of pre[j] * stream j), "
        "accumulated in float32 from 0 in stream order (vLLM's hc_collapse_triton)."
    ),
    op_type="hc_head",
    axes={
        "n_tokens": axis("Rows: the draft's positions of a step.", 1, 4096, is_var=True),
        "width": axis("Hidden width.", 16, 8192, multiple_of=16),
    },
    inputs={
        "x": _tensor(
            "The last layer's output: the branch its owed post adds to every stream.",
            ("n_tokens", "width"),
            _BF16,
        ),
        "residual": _tensor("The streams the last layer read.", ("n_tokens", HC, "width"), _BF16),
        "post": _tensor(
            "The owed post's weight of the branch, a value a stream.", ("n_tokens", HC, 1), _FP32
        ),
        "comb": _tensor(
            "The owed post's mix of the streams: comb[i, j] takes stream i into j.",
            ("n_tokens", HC, HC),
            _FP32,
        ),
        "pre": _tensor(
            "The last layer's pre-mix: the collapse's weight of each stream.", ("n_tokens", HC), _FP32
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The head's hidden state, before the final norm.",
            shape=("n_tokens", "width"),
            dtype=_BF16,
            # a stream's float32 sum in another order rounds to the other bf16 neighbour now and then; where the
            # streams cancel in the collapse that step is large against the head's own value. vLLM's own post and
            # collapse are some 90 dB from the reference
            error_bounds=SqnrBound(min_sqnr_db=60.0),
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=HcHeadReference(),
    baseline=HcHeadBaseline(),
)

CONTRACTS = (DEEPSEEK_V41_HC_HEAD,)
