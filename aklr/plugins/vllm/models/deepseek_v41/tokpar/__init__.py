# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A DeepSeek-V4.1-Flash target step of 12 to 48 rows with its residual stream token parallel over the TP ranks from
the first layer to the last: each layer's launches (vLLM's mono decode's K1 and K2 run token parallel) on each rank's
own rows, and the step's hidden state and DSpark captures gathered from their owners at its end."""

from aklr.plugins.vllm.models.deepseek_v41.tokpar.api import (
    deepseek_v41_row_gather,
    deepseek_v41_tokpar_back,
    deepseek_v41_tokpar_front,
    deepseek_v41_tokpar_layer,
)

__all__ = [
    "deepseek_v41_row_gather",
    "deepseek_v41_tokpar_back",
    "deepseek_v41_tokpar_front",
    "deepseek_v41_tokpar_layer",
]
