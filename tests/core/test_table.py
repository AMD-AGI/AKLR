# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""read_table: which of an operator's kernels the runtime can use here. What needs no GPU to be tested; the
rest is in test_runtime.py, by the kernel a call is given.
"""

import logging

import pytest
import torch

from aklr.core.platform import versions
from aklr.core.runtime import table
from tests.fake_op.kernels import (
    asm_kernel_file,
    here,
    hip_kernel_file,
    results_file,
    this_machine,
    workload,
    write,
)


@pytest.mark.parametrize("file", [hip_kernel_file, asm_kernel_file])
def test_a_kernel_that_cannot_be_built_here_is_not_used(operator, monkeypatch, caplog, hip_version, file):
    kernel = file([workload(4)])
    write(operator, "000000a1", kernel, results_file(operator, "000000a1", kernel, speedups=[2.0]))
    monkeypatch.setattr(table, "arch", lambda device: here())
    monkeypatch.setattr(table, "machine", lambda device: this_machine())
    monkeypatch.setattr(logging.getLogger("aklr"), "propagate", True)  # to caplog
    caplog.set_level(logging.INFO, logger="aklr")
    device = torch.device("cuda", 0)
    monkeypatch.setattr(versions, "can_build", lambda language: True)
    assert [row.kernel.id for row in table.read_table(operator, device)] == ["000000a1"]
    monkeypatch.setattr(versions, "can_build", lambda language: language != kernel["language"])
    assert table.read_table(operator, device) == ()
    assert f"the tools that build {kernel['language']} kernels are not here" in caplog.text
