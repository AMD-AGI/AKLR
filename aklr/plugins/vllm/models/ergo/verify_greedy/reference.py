# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Each verify row's best on a span of the vocabulary, from its math."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["ErgoVerifyBestReference"]


class ErgoVerifyBestReference(OpReference):
    def reference(self, *, logits, first_token, **_):
        """best: torch.argmax's first largest logit of each row, its value and token."""
        first = logits.argmax(dim=-1, keepdim=True)
        best = torch.empty((logits.shape[0], 2, 2), dtype=torch.float32, device=logits.device)
        best[:, 0, 0] = logits.gather(1, first)[:, 0]
        best[:, 0, 1] = (first_token + first[:, 0]).float()
        best[:, 1, 0] = -torch.inf
        best[:, 1, 1] = 0.0
        return {"best": best}

    def check(self, outputs, expected, schema):
        """Bit for bit, the never-winning (-inf, 0) included, which a tolerance's difference of
        two infinities cannot compare."""
        produced, wanted = outputs["best"], expected["best"]
        wrong = int((~((produced == wanted).flatten(1).all(dim=1))).sum())
        return {"best": f"{wrong} of {wanted.shape[0]} rows' bests differ"} if wrong else {}
