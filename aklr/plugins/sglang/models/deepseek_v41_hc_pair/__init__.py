# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's mHC boundary on SGLang's HIP path with the call that reduces its partials, in one op: the boundary
and its coefficients (the FFN boundary's, before the router), or the boundary and the norm of its collapse that
hosts them (the attention boundary's), with and without the previous sublayer's pending post."""

from aklr.plugins.sglang.models.deepseek_v41_hc_pair.api import (
    deepseek_v41_hc_pair_post_rmsnorm,
    deepseek_v41_hc_pair_post_rmsnorm_fp8_grid,
    deepseek_v41_hc_pair_post_rmsnorm_mxfp8,
    deepseek_v41_hc_pair_post_sinkhorn,
    deepseek_v41_hc_pair_rmsnorm,
    deepseek_v41_hc_pair_rmsnorm_fp8_grid,
    deepseek_v41_hc_pair_rmsnorm_mxfp8,
    deepseek_v41_hc_pair_sinkhorn,
)

__all__ = [
    "deepseek_v41_hc_pair_post_rmsnorm",
    "deepseek_v41_hc_pair_post_rmsnorm_fp8_grid",
    "deepseek_v41_hc_pair_post_rmsnorm_mxfp8",
    "deepseek_v41_hc_pair_post_sinkhorn",
    "deepseek_v41_hc_pair_rmsnorm",
    "deepseek_v41_hc_pair_rmsnorm_fp8_grid",
    "deepseek_v41_hc_pair_rmsnorm_mxfp8",
    "deepseek_v41_hc_pair_sinkhorn",
]
