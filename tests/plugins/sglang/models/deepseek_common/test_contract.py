# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest

from tests.op_case import OpCase
from tests.plugins.sglang.cases import SMALL_POINTS


@pytest.mark.parametrize("contract_id", ["mla_qkv_a_norm@1.0", "mla_qkv_a_norm_fp8@1.0"])
def test_a_qkv_latent_without_a_rope_key_is_in_the_domain(contract_id):
    """GLM-5.3-Flash's MLA has no RoPE part (qk_rope_head_dim 0): its qkv latent is q's latent
    then the KV latent, and k_rope has no columns."""
    point = next(p for p in SMALL_POINTS if p.contract_id == contract_id)
    axes = point.axes | {"latent_dim": point.axes["q_lora_rank"] + point.axes["kv_lora_rank"]}
    case = OpCase(point.model_copy(update={"axes": axes}))
    assert case.inputs()["w_qkv_a"].shape[0] == axes["latent_dim"]
