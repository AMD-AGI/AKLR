# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8's (sglang's qwen4_exp) QSA attention prologue: QK norm, (M-)RoPE and, on the decode graphs' paths, the
K/V pool write in one launch; and its PLE layer's prefill short convolution, SiLU and residual add."""

from aklr.plugins.sglang.models.qwen4_exp.api import ple_short_conv, qsa_prologue, qsa_prologue_kv_store

__all__ = ["ple_short_conv", "qsa_prologue", "qsa_prologue_kv_store"]
