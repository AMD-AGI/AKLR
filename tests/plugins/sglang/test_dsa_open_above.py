# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5's sparse MLA decode opens its token count above 256 up to 512: a CUDA-graph batch in (256, 512] is served
by the kernel measured at 512 (and 256). The ops whose schemas hold exact Points in that range (mla_qkv_a_norm and
the indexer's two, #402) stay exact, as does prefill sparse MLA: opening them would re-key those Points."""

import pytest

from aklr.core.contract.fastkey import FastKeyCodec
from aklr.core.contract.registry import ContractRegistry

EXACT = (
    "mla_qkv_a_norm@1.0",
    "dsa_indexer_prepare@1.0",
    "dsa_indexer_key_prepare@1.0",
    "dsa_sparse_mla_prefill@1.0",
)


def matched(contract_id, n_tokens):
    codec = FastKeyCodec.from_contract(ContractRegistry.default().get(contract_id))
    i = codec.key_names.index("n_tokens")
    key = [0] * len(codec.key_names)
    key[i] = n_tokens
    return codec.match_key(tuple(key))[i]


@pytest.mark.parametrize(
    "n_tokens, served_at", [(48, 48), (256, 256), (272, 512), (384, 512), (512, 512), (1024, 1024)]
)
def test_a_sparse_mla_decode_batch_above_256_matches_512(n_tokens, served_at):
    assert matched("dsa_sparse_mla_decode@1.0", n_tokens) == served_at


@pytest.mark.parametrize("contract_id", EXACT)
@pytest.mark.parametrize("n_tokens", [272, 416, 512, 4096])
def test_ops_with_exact_points_above_256_stay_exact(contract_id, n_tokens):
    assert matched(contract_id, n_tokens) == n_tokens
