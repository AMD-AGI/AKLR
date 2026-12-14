# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Points the contracts of Kimi-K3's KDA prefill on sglang's Triton backend take; the gated verify's check."""

import pytest

from aklr.core.contract.reference import OpReference
from aklr.plugins.sglang.layers.kda_triton.contract import (
    KIMI_K3_SGL_KDA_PREFILL,
    KIMI_K3_SGL_KDA_PREFILL_TRACK,
    KIMI_K3_SGL_KDA_VERIFY_GATED,
)
from tests.op_case import OpCase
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


def test_the_gated_verify_checks_the_ring_gates_it_does_not_write_word_for_word():
    """ring_g's bound holds over the rows the call writes; every other entry of the pool must stay as it was. A pool
    entry no token writes, moved by 2**-10, stays under the bound over the whole pool (its other entries dilute the
    noise) and fails the check; a written row's rounding noise within the bound passes it."""
    case = OpCase.of(KIMI_K3_SGL_KDA_VERIFY_GATED.contract_id)
    reference, schema = KIMI_K3_SGL_KDA_VERIFY_GATED.reference, case.schema()
    expected = reference.reference(**case.inputs())
    written = expected["ring_g_written"]
    assert written.any() and not written.all()

    def outputs():
        return {name: expected[name].clone() for name, spec in schema.tensors().items() if spec.error_bounds}

    assert reference.check(outputs(), expected, schema) == {}
    noisy = outputs()
    noisy["ring_g"][written] *= 1 + 2**-20
    assert reference.check(noisy, expected, schema) == {}
    moved = outputs()
    moved["ring_g"][tuple((~written).nonzero()[0])] += 2**-10
    assert OpReference.check(reference, moved, expected, schema) == {}
    assert list(reference.check(moved, expected, schema)) == ["ring_g"]
