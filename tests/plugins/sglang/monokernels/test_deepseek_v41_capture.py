# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The six-row draft capture must stay enabled when its plain layer is updated."""

from pathlib import Path

from aklr.core.contract.registry import ContractRegistry
from aklr.plugins.sglang.monokernels.deepseek_v41_flash import spec


def test_sharded_capture_hash_matches_plain_layer():
    directory = Path(spec.__file__).parent / "impls" / "flydsl"
    name = "deepseek_v41_flash_layer_compressed_shuffled_16x16_n_heads16_n_routed384_inter_dim640_shared_dim576_swa_width128"
    (path,) = (directory / name).glob("*.json")
    schema = ContractRegistry.default().parse_schema(path.read_bytes(), str(path))
    assert schema.kernel.content_hash == spec.SHARDED_CAPTURE_HASH, (
        "Verify that the updated plain layer still replicates all draft inputs before updating SHARDED_CAPTURE_HASH"
    )
