# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""dsa_kpool_indexer_prepare@1.0: GLM-5.3-Flash's K-pool indexer is a scenario of it."""

import pytest

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.plugins.sglang.layers.dsa_indexer.contract import DSA_KPOOL_INDEXER_PREPARE
from tests.op_case import OpCase
from tests.plugins.sglang.cases import SMALL_POINTS

(SMALL,) = (p for p in SMALL_POINTS if p.contract_id == "dsa_kpool_indexer_prepare@1.0")
# GLM-5.3-Flash: hidden 4096, q_lora_rank 1536, 32 indexer heads of 128
FLASH = {"model_dim": 4096, "q_lora_rank": 1536, "n_heads": 32}


def flash(axes=None, dtypes=None):
    return SMALL.model_copy(update={"axes": FLASH | (axes or {}), "dtypes": SMALL.dtypes | (dtypes or {})})


@pytest.mark.parametrize("n_tokens", [6, 288, 576, 8192], ids=["a_request", "c48", "widest_graph", "prefill"])
def test_takes_glm_5_3_flash_s_k_pool_indexer(n_tokens):
    assert DSA_KPOOL_INDEXER_PREPARE.domain.contains(flash(axes={"n_tokens": n_tokens}))


@pytest.mark.parametrize(
    "dtypes",
    [{"wq_b": "float8_e4m3fn"}, {"weights_proj": "float32"}, {"x": "float16"}],
    ids=["fp8_wq_b", "fp32_weights_proj", "fp16_hidden_states"],
)
def test_leaves_other_checkpoints(dtypes):
    assert not DSA_KPOOL_INDEXER_PREPARE.domain.contains(flash(axes={"n_tokens": 6}, dtypes=dtypes))


def test_dispatch_can_key_its_calls():
    # a tensor named as a name of the generated key function would stop every call
    assert callable(
        FastKeyFnGenerator(FastKeyCodec.from_contract(DSA_KPOOL_INDEXER_PREPARE), None).generate()
    )


def test_a_kernel_gets_the_layer_s_weights_and_writes_the_four_results():
    assert list(OpCase.of("dsa_kpool_indexer_prepare@1.0").schema().kernel_call_keys) == [
        "x",
        "q_lora",
        "wq_b",
        "wk",
        "compress_gate",
        "weights_proj",
        "k_norm_weight",
        "k_norm_bias",
        "k_norm_eps",
        "q_fp8",
        "head_weights",
        "index_key",
        "gate_score",
    ]
