# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class Fp8PagedMqaLogitsInitializer(Initializer):
    """Full page tables, each request as long as its table, the logits buffer and max_model_len allow, and a
    separate weight per row and head.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {k: v.size for k, v in workload.axes.items() if isinstance(v, FixedValue)}
        inputs = {k: v.value for k, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        inputs.update(
            {k: None for k, v in workload.inputs.items() if isinstance(v, TensorValue) and v.dtype is None}
        )
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        batch, queries, heads = sizes["batch"], sizes["next_n"], sizes["n_heads"]
        pages, length, rows = sizes["n_pages"], sizes["max_seq_len"], sizes["rows"]
        inputs["q_fp8"] = torch.randn(batch, queries, heads, sizes["head_dim"], generator=generator).to(
            torch.float8_e4m3fn
        )
        # Bytes below 0x40 keep both the FP8 codes and their packed FP32 scales finite.
        inputs["kv_cache"] = torch.randint(
            64,
            (pages, sizes["page_size"], sizes["kv_heads"], sizes["key_bytes"]),
            generator=generator,
            dtype=torch.uint8,
        )
        inputs["weights"] = torch.randn(rows, heads, generator=generator)
        inputs["out_logits"] = torch.full((rows, length), -torch.inf, dtype=torch.float32)
        capacity = sizes["max_blocks"] * sizes["page_size"]
        context = max(0, min(capacity, length, inputs["max_model_len"]))
        inputs["context_lens"] = torch.full((batch,), context, dtype=torch.int32)
        inputs["kv_indices"] = torch.randint(
            max(1, pages * sizes["kv_heads"]),
            (batch, sizes["max_blocks"]),
            generator=generator,
            dtype=torch.int32,
        )
        return [inputs]
