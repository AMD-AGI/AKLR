# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch: each row's topk largest keys (int64 order), each decoded to its token id, the
low word's complement (0xFFFFFFFF - low, in 32-bit two's complement), the sentinel key INT64_MIN to -1. A row's ids
are a set: the check compares each row's ids sorted, exactly."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["SENTINEL", "KimiK3VllmDsaTopkSelectReference", "decoded_ids"]

SENTINEL = -(2**63)  # a candidate a rank does not have


def decoded_ids(keys):
    """int32 token ids of int64 ``keys``: 0xFFFFFFFF - (key & 0xFFFFFFFF), wrapped to 32 bits; SENTINEL -1."""
    ids = (0xFFFFFFFF - (keys & 0xFFFFFFFF)).to(torch.int32)
    return torch.where(keys != SENTINEL, ids, torch.full_like(ids, -1))


class KimiK3VllmDsaTopkSelectReference(OpReference):
    def reference(self, *, gathered, topk=2048, **_):
        values = gathered.topk(topk, dim=-1, sorted=True).values
        return {"ids": decoded_ids(values)}

    def check(self, outputs, expected, schema):
        got = outputs["ids"].sort(dim=-1).values
        want = expected["ids"].sort(dim=-1).values
        if got.shape != want.shape:
            return {"ids": f"shape {tuple(got.shape)}, expected {tuple(want.shape)}"}
        wrong = (got != want).any(dim=-1)
        if bool(wrong.any()):
            rows = wrong.nonzero().flatten()
            return {
                "ids": f"{rows.numel()} of {got.shape[0]} rows select another set, first row {int(rows[0])}"
            }
        return {}
