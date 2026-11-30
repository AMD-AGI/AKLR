# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA sparse MLA contracts' KV pool size: a pool past 2**31 bytes (GLM-5.2-MXFP4 at TP8 holds 3,799,552 slots of
576 bytes) is the decode's and the prefill's, up to the 4 GiB the decode's FlyDSL kernels' unsigned 32-bit buffer
offsets reach, and their schemas measure each Point on such a pool too; the verify's kernels are not measured there
yet, so its pools stay under 2 GiB."""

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


@pytest.mark.parametrize(
    "contract", [DSA_SPARSE_MLA_DECODE, DSA_SPARSE_MLA_PREFILL], ids=["decode", "prefill"]
)
@pytest.mark.parametrize("native", ["triton", "tilelang"])
def test_a_pool_past_2_gib_is_in_the_decode_and_prefill_contracts(contract, native):
    assert contract.domain.contains(point(contract, TP8_SLOTS, native=native))


@pytest.mark.parametrize(
    "contract", [DSA_SPARSE_MLA_DECODE, DSA_SPARSE_MLA_PREFILL], ids=["decode", "prefill"]
)
def test_a_pool_past_4_gib_is_not_in_the_decode_and_prefill_contracts(contract):
    largest = (2**32 - 1) // 576
    assert contract.domain.contains(point(contract, largest, native="triton"))
    assert not contract.domain.contains(point(contract, largest + 1, native="triton"))


def test_the_verify_keeps_its_pools_under_2_gib():
    assert SPARSE_MLA_VERIFY.domain.contains(point(SPARSE_MLA_VERIFY, (2**31 - 2) // 576, native="triton"))
    assert not SPARSE_MLA_VERIFY.domain.contains(point(SPARSE_MLA_VERIFY, TP8_SLOTS, native="triton"))
