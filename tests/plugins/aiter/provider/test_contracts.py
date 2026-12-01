# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tests of the registered op contracts: registration."""

from aklr.core.contract.registry import ContractRegistry
from tests.op_case import OpCase


class TestOpRegistration:
    """Every registered contract has an ``OpCase``."""

    def test_every_contract_has_an_op_case(self) -> None:
        """``OpCase.all()``'s distinct contract ids are exactly
        ``ContractRegistry.default()``'s, in order."""
        assert list(dict.fromkeys(case.contract_id for case in OpCase.all())) == [
            c.contract_id for c in ContractRegistry.default().contracts()
        ]
