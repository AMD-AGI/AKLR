# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, ExpertMaskDistribution


@pytest.mark.parametrize(
    "shape,dtype,torch_dtype,local_experts",
    [
        ((257,), DType.INT32, torch.int32, 32),  # one column past the last block
        ((384,), DType.INT32, torch.int32, 48),
        ((2, 3, 100), DType.INT64, torch.int64, 25),
        ((4, 8), DType.BOOL, torch.bool, 2),
        ((5, 16), DType.UINT8, torch.uint8, 4),
        ((10,), DType.INT8, torch.int8, 7),  # one block, three columns past it
        ((32,), DType.INT32, torch.int32, 32),
    ],
)
def test_the_block_is_one_drawn_rank_and_the_draw_takes_only_it(shape, dtype, torch_dtype, local_experts):
    distribution = ExpertMaskDistribution(local_experts=local_experts)
    for seed in range(8):
        generator = torch.Generator().manual_seed(seed)
        mask = distribution.sample(shape, dtype, generator)
        control = torch.Generator().manual_seed(seed)
        start = int(torch.randint(shape[-1] // local_experts, (), generator=control)) * local_experts
        expected = torch.zeros(shape, dtype=torch_dtype)
        expected[..., start : start + local_experts] = 1
        assert mask.dtype == torch_dtype and mask.is_contiguous()
        assert torch.equal(mask, expected)
        assert torch.equal(generator.get_state(), control.get_state())


def test_a_draw_reads_no_drawn_value_on_the_host():
    """A meta tensor holds no values, so a draw that read the drawn rank would raise."""
    with torch.device("meta"):
        mask = ExpertMaskDistribution(local_experts=32).sample((2, 257), DType.INT32, None)
    assert mask.device.type == "meta"
    assert mask.shape == (2, 257) and mask.dtype == torch.int32 and mask.stride() == (257, 1)
