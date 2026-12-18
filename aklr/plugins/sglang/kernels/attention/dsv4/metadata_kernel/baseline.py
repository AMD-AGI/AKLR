# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline


class InitCompressionMetadataBaseline(Baseline):
    """sglang's init_compression_metadata."""

    def run(self, **inputs: Any) -> tuple[torch.Tensor, ...]:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.attention.dsv4.metadata_kernel import init_compression_metadata

        return init_compression_metadata(**inputs)
