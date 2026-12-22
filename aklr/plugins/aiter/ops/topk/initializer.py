# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class TopKPerRowDecodeInitializer(Initializer):
    """Generate strided or packed score rows and one causal end per request."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {k: v.size for k, v in workload.axes.items() if isinstance(v, FixedValue)}
        inputs = {k: v.value for k, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        shape = (sizes["logit_rows"], sizes["width"])
        if workload.inputs["row_starts"] == TensorValue(dtype=None):
            limit = sizes["width"]
            strides = (inputs["stride0"], inputs["stride1"])
            inputs["logits"] = torch.empty_strided(shape, strides, dtype=torch.float32).normal_(
                generator=generator
            )
            inputs["row_starts"] = None
        else:
            rows = sizes["packed_rows"]
            inputs["logits"] = torch.randn(shape, dtype=torch.float32, generator=generator)
            span = inputs["logits"].numel() // max(1, rows)
            limit = min(inputs["plane_width"], span)
            inputs["row_starts"] = torch.arange(rows, dtype=torch.int32) * span
        inputs["seqLens"] = torch.randint(
            min(inputs["next_n"], limit), limit + 1, (sizes["batch"],), dtype=torch.int32, generator=generator
        )
        output = (sizes["rows"], sizes["topk"])
        inputs["indices"] = torch.full(output, -2, dtype=torch.int32)
        inputs["values"] = (
            None
            if workload.inputs["values"] == TensorValue(dtype=None)
            else torch.zeros(output, dtype=torch.float32)
        )
        return [inputs]
