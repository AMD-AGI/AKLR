# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""report.py: the pages are public, and name no place a run was made at. How a run is shown is in test_run_daily.py."""

import pytest
from rl_e2e import report


@pytest.mark.parametrize(
    ("said", "shown"),
    [
        ("/shared_nfs/team/rl/out", "<shared>"),
        ("weights in /mnt/nvme0/scratch/hub", "weights in <node-local>"),
        ("engine at 192.0.2.17:20000", "engine at <ip>:20000"),
        ("daily_mi355x-whitelist-123_20261222", "daily_mi355x-whitelist_20261222"),
        ("mi355x-8gpu", "mi355x-8gpu"),
    ],
)
def test_a_path_an_address_and_a_nodes_number_are_taken_out(said, shown):
    assert report.sanitize({"reasons": [said]}) == {"reasons": [shown]}
