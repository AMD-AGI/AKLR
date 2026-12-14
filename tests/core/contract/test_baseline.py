# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.baseline import OpBaseline


class _Doubling(OpBaseline):
    def baseline(self, *, x):
        return {"y": x * 2}


def test_a_bound_call_runs_the_baseline_on_the_current_inputs() -> None:
    x = torch.tensor([1.0, 2.0])
    bound = _Doubling().bind(x=x)
    assert torch.equal(bound()["y"], torch.tensor([2.0, 4.0]))
    x.add_(1)
    assert torch.equal(bound()["y"], torch.tensor([4.0, 6.0]))
