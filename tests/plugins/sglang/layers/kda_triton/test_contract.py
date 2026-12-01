# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Points the contracts of Kimi-K3's KDA prefill on sglang's Triton backend take."""

import pytest

from aklr.plugins.sglang.layers.kda_triton.contract import (
    KIMI_K3_SGL_KDA_PREFILL,
    KIMI_K3_SGL_KDA_PREFILL_TRACK,
)
from tests.plugins.sglang import cases


@pytest.mark.parametrize(
    "contract", [KIMI_K3_SGL_KDA_PREFILL, KIMI_K3_SGL_KDA_PREFILL_TRACK], ids=lambda c: c.contract_id
)
def test_a_prefill_may_name_more_sequences_than_slots(contract):
    """Padding sequences take slot -1, any number of them: a call of more sequences than the pool has slots is inside
    the contract (validation's draws keep n_seqs <= n_slots, for their slots are distinct)."""
    (point,) = (p for p in cases.SMALL_POINTS if p.contract_id == contract.contract_id)
    padded = point.model_copy(update={"axes": {**point.axes, "n_seqs": 3, "n_offsets": 4, "n_slots": 1}})
    assert contract.domain.contains(padded)
