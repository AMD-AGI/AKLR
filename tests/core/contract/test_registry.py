# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from contextvars import Context

import pytest

from aklr.core.contract.registry import ContractRegistry


def test_scoped_default_restores_the_previous_registry_even_on_error():
    full = ContractRegistry.default()
    outer = ContractRegistry([full.get("gemm@1.0")])
    inner = ContractRegistry([])

    with outer.as_default():
        assert ContractRegistry.default() is outer
        assert Context().run(ContractRegistry.default) is full
        with pytest.raises(RuntimeError, match="workload failed"), inner.as_default():
            assert ContractRegistry.default() is inner
            raise RuntimeError("workload failed")
        assert ContractRegistry.default() is outer

    assert ContractRegistry.default() is full
