# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import EqualCriterion


class ArgmaxReference(Reference):
    """The lowest index of a row's greatest value, which is NaN where the row has one."""

    criteria = {"tokens": {torch.int64: EqualCriterion()}}  # an index: there is one right answer

    def run(self, logits: torch.Tensor) -> torch.Tensor:
        vocab = logits.shape[1]
        greatest = logits.amax(dim=1, keepdim=True)
        is_greatest = torch.where(greatest.isnan(), logits.isnan(), logits == greatest)
        indices = torch.arange(vocab, device=logits.device)
        return torch.where(is_greatest, indices, vocab).amin(dim=1)
