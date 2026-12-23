# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""report.py: the page is public, and names no place a run was made at."""

from rl_e2e import report


def test_paths_addresses_and_node_numbers_are_taken_out():
    said = ["/shared_nfs/team/rl/out", "weights in /mnt/nvme0/scratch/hub", "engine at 192.0.2.17:20000",
            "track_b_mi355x-whitelist-123_20261222", "mi355x-8gpu"]  # fmt: skip
    assert report.sanitize(said) == ["<shared>", "weights in <node-local>", "engine at <ip>:20000",
                                     "track_b_mi355x-whitelist_20261222", "mi355x-8gpu"]  # fmt: skip
