# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark draft's base logits of DeepSeek-V4.1-Flash from an FP8 copy of the LM head: the draft steps' rows
gathered, normed and multiplied by the copy in one launch."""

from aklr.plugins.vllm.models.deepseek_v41.draft_head.api import deepseek_v41_draft_head

__all__ = ["deepseek_v41_draft_head"]
