# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's KDA prefill on vLLM: what validation draws for its snapshot workloads."""

import json

from aklr.core.contract.locate import committed_schema_paths, op_dir
from tests.op_case import OpCase


def test_a_drawn_snapshot_point_is_inside_its_sequence():
    """What validation draws for a committed snapshot workload of several sequences is in the contract: every
    sequence at least n_tokens // n_seqs long, each snapshot point short of that."""
    contract = OpCase.of("kimi_k3_kda_prefill_checkpoint@1.0").contract
    several = 0
    for path in committed_schema_paths(op_dir(contract.op_package)):
        data = json.loads(path.read_text())
        if data["contract_id"] != contract.contract_id:
            continue
        for workload in data["workloads"]:
            if workload["axes"]["n_seqs"] == 1:
                continue
            several += 1
            case = OpCase(contract.point_from_json(data, workload["axes"]))
            for i in range(8):
                inputs = case.inputs(f"numeric/{i}")
                lengths = inputs["cu_seqlens"].diff()
                assert int(lengths.min()) >= workload["axes"]["n_tokens"] // workload["axes"]["n_seqs"]
                assert bool((inputs["checkpoint_chunks"].long() * 64 < lengths).all())
    assert several
