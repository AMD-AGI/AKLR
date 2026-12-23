# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fixtures the tests of benchmarks/rl_e2e share."""

import json

import pytest

from tests.benchmarks.rl_e2e.track_b_runs import (
    GEMM_KERNEL,
    GEMM_SCHEMA,
)


@pytest.fixture
def checkout(tmp_path):
    """An AKLR checkout with the GEMM schema the recipe registers, its four workloads qualified."""
    path = tmp_path / "aklr_checkout" / GEMM_SCHEMA
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "contract_id": "gemm@1.0", "name": "gemm_n2048_k4096", "kernel": GEMM_KERNEL,
        "axes": {"m": {"type": "var"}, "n": {"type": "const", "value": 2048}, "k": {"type": "const", "value": 4096}},
        "workloads": [{"axes": {"m": m}, "accuracy": "passed", "speedup": s} for m, s in ((1, 1.57), (2, 1.56), (4, 1.54), (8, 1.15))],
    }))  # fmt: skip
    (tmp_path / "aklr_checkout" / "aklr" / "__init__.py").write_text(
        ""
    )  # an importable checkout, as the sweep's arm wants
    return str(tmp_path / "aklr_checkout")
