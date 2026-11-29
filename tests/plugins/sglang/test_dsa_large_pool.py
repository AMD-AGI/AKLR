# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA sparse MLA contracts' KV pool size: a pool past 2**31 bytes (GLM-5.2-MXFP4 at TP8 holds 3,799,552 slots of
576 bytes) is the decode's, up to the 4 GiB its FlyDSL kernels' unsigned 32-bit buffer offsets reach, and its schemas
measure each Point on such a pool too; the prefill's and the verify's kernels are not measured there yet, so their
pools stay under 2 GiB."""

import pytest

from aklr.core.contract.spec import PointSpec
from aklr.plugins.sglang.layers.dsa_backend.contract import DSA_SPARSE_MLA_DECODE, DSA_SPARSE_MLA_PREFILL
from aklr.plugins.sglang.layers.sparse_mla.contract import SPARSE_MLA_VERIFY

TP8_SLOTS = 3_799_552
DTYPES = {"q": "float8_e4m3fn", "kv_cache": "float8_e4m3fn", "topk_indices": "int32", "output": "bfloat16"}


def point(contract, n_slots, **attrs):
    axes = {"n_tokens": 16, "n_heads": 8, "kv_dim": 576, "topk": 2048, "n_slots": n_slots}
    return PointSpec(
        contract_id=contract.contract_id,
        axes=axes,
        dtypes=DTYPES,
        attrs=attrs,
        layout_variant_name="row_major",
    )


@pytest.mark.parametrize("native", ["triton", "tilelang"])
def test_a_pool_past_2_gib_is_in_the_decode_contract(native):
    assert DSA_SPARSE_MLA_DECODE.domain.contains(point(DSA_SPARSE_MLA_DECODE, TP8_SLOTS, native=native))


def test_a_pool_past_4_gib_is_not_in_the_decode_contract():
    largest = (2**32 - 1) // 576
    assert DSA_SPARSE_MLA_DECODE.domain.contains(point(DSA_SPARSE_MLA_DECODE, largest, native="triton"))
    assert not DSA_SPARSE_MLA_DECODE.domain.contains(
        point(DSA_SPARSE_MLA_DECODE, largest + 1, native="triton")
    )


@pytest.mark.parametrize("contract", [DSA_SPARSE_MLA_PREFILL, SPARSE_MLA_VERIFY], ids=["prefill", "verify"])
def test_the_prefill_and_verify_keep_their_pools_under_2_gib(contract):
    assert contract.domain.contains(point(contract, (2**31 - 2) // 576, native="triton"))
    assert not contract.domain.contains(point(contract, TP8_SLOTS, native="triton"))
