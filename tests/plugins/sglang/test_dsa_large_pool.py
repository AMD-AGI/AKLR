# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA sparse MLA contracts' KV pool size: a pool past 2**31 bytes (GLM-5.2-MXFP4 at TP8 holds 3,799,552 slots of
576 bytes) is the decode's and the prefill's, up to the 4 GiB the decode's FlyDSL kernels' unsigned 32-bit buffer
offsets reach, and their schemas measure each Point on such a pool too; the verify's kernels of rows with a RoPE part
are not measured there yet, so those pools stay under 2 GiB, while its rows without one (GLM-5.3-Flash at TP4 holds
21,358,848 slots of 512 bytes, 10.9 GB) come in pools of any size."""

import pytest

from aklr.core.contract.spec import PointSpec
from aklr.plugins.sglang.layers.dsa_backend.contract import DSA_SPARSE_MLA_DECODE, DSA_SPARSE_MLA_PREFILL
from aklr.plugins.sglang.layers.sparse_mla.contract import SPARSE_MLA_VERIFY

TP8_SLOTS = 3_799_552
DTYPES = {"q": "float8_e4m3fn", "kv_cache": "float8_e4m3fn", "topk_indices": "int32", "output": "bfloat16"}


def point(contract, n_slots, **attrs):
    if contract is SPARSE_MLA_VERIFY:
        attrs = {"rope_dim": 64, **attrs}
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


FLASH_SLOTS = 21_358_848


def flash_point(n_slots=FLASH_SLOTS, **changes):
    """GLM-5.3-Flash's speculative steps at TP4: 16 heads, rows of 512 values with no RoPE part, the indexer's
    top 2048 and KPool's 3 tail entries."""
    axes = {"n_tokens": 96, "n_heads": 16, "kv_dim": 512, "topk": 2051, "n_slots": n_slots}
    attrs = {"native": "tilelang", "rope_dim": 0}
    return PointSpec(
        contract_id=SPARSE_MLA_VERIFY.contract_id,
        axes={**axes, **{k: v for k, v in changes.items() if k in axes}},
        dtypes=DTYPES,
        attrs={**attrs, **{k: v for k, v in changes.items() if k in attrs}},
        layout_variant_name="row_major",
    )


def test_the_verify_takes_rows_without_a_rope_part_in_a_pool_of_any_size():
    point = flash_point()
    assert SPARSE_MLA_VERIFY.domain.contains(point)
    # the whole row is the latent: the output's width
    assert SPARSE_MLA_VERIFY.domain.symbols(point)["kv_lora_rank"] == 512
    assert SPARSE_MLA_VERIFY.name_at(point) == "sparse_mla_verify_rope_dim0_n_heads16_kv_dim512_topk2051"


@pytest.mark.parametrize(
    "changes",
    [{"rope_dim": 64}, {"kv_dim": 576}, {"native": "triton"}],
    ids=["a_448_latent", "a_576_latent", "against_triton"],
)
def test_the_verify_without_a_rope_part_is_the_128_multiple_latent_tilelang_runs(changes):
    """A latent is a multiple of 128 values, and only tilelang_sparse_fwd was read with no RoPE part."""
    assert not SPARSE_MLA_VERIFY.domain.contains(flash_point(n_slots=65536, **changes))
