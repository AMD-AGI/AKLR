# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Tensor, TensorValue, Workload


def _packed_nope(shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    rows = math.prod(shape[:-1])
    distinct = max(1, min(rows, 251))
    codes = torch.randn(distinct, 448, generator=generator).to(torch.float8_e4m3fn).view(torch.uint8)
    raw = torch.zeros(rows, 512, dtype=torch.uint8)
    # Repeat the payload without allocating a full-size floating-point copy of the pool.
    whole = rows - rows % distinct
    raw[:whole, :448].unflatten(0, (-1, distinct)).copy_(codes)
    raw[whole:, :448] = codes[: rows - whole]
    raw[:, 448:462] = torch.randint(124, 128, (rows, 14), generator=generator, dtype=torch.uint8)
    return raw.view(shape).view(torch.float8_e4m3fn)


def _offsets(tokens: int, total: int, generator: torch.Generator) -> torch.Tensor:
    shares = torch.randn(tokens, generator=generator).clamp(-2, 2).exp().cumsum(0)
    ends = (shares / shares[-1:] * total).floor().to(torch.int32).clamp_max(total)
    if tokens:
        ends[-1] = total
    return torch.cat((ends.new_zeros(1), ends))


class MlaSparsePrefillV4Initializer(Initializer):
    """Packed queries and KV rows with independent E8M0 scales and two ragged CSR lists."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {k: v.size for k, v in workload.axes.items() if isinstance(v, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        inputs: dict[str, Any] = {}
        for name, arg in self.definition.inputs.items():
            value = workload.inputs[name]
            if isinstance(value, ScalarValue):
                inputs[name] = value.value
            elif isinstance(value, TensorValue) and isinstance(arg, Tensor):
                shape = tuple(sizes[axis.name] for axis in arg.shape)
                if value.dtype is None:
                    inputs[name] = None
                elif value.dtype == torch.float8_e4m3fn:
                    inputs[name] = _packed_nope(shape, generator)
                elif name.startswith("kv_indices_"):
                    pool = name.removeprefix("kv_indices_")
                    inputs[name] = torch.randint(
                        max(1, sizes[f"{pool}_rows"]), shape, dtype=torch.int32, generator=generator
                    )
                elif name.startswith("kv_indptr_"):
                    pool = name.removeprefix("kv_indptr_")
                    inputs[name] = _offsets(sizes["n_tokens"], sizes[f"{pool}_nnz"], generator)
                else:
                    inputs[name] = torch.randn(shape, generator=generator).to(value.dtype)
        return [inputs]
