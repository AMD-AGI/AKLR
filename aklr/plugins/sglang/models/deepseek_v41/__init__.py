# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's ops on SGLang's own forward: the DSpark steps' attention metadata (and a 5-row draft
graph's head), the committed KV into the draft stages, the mHC boundary and wo_a, served with or without
--enable-amd-monokernel. The monokernel's layer ops, which its spec alone calls, are in
``monokernels.deepseek_v41_flash``."""

from aklr.plugins.sglang.models.deepseek_v41.api import (
    deepseek_v41_draft_block_metadata,
    deepseek_v41_draft_commit,
    deepseek_v41_draft_head,
    deepseek_v41_draft_inject,
    deepseek_v41_hc_boundary,
    deepseek_v41_hc_boundary_post,
    deepseek_v41_hc_sinkhorn,
    deepseek_v41_verify_metadata,
    deepseek_v41_wo_a_mxfp8,
)

__all__ = [
    "deepseek_v41_draft_block_metadata",
    "deepseek_v41_draft_commit",
    "deepseek_v41_draft_head",
    "deepseek_v41_draft_inject",
    "deepseek_v41_hc_boundary",
    "deepseek_v41_hc_boundary_post",
    "deepseek_v41_hc_sinkhorn",
    "deepseek_v41_verify_metadata",
    "deepseek_v41_wo_a_mxfp8",
]
