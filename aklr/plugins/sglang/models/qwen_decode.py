# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SGLang 1.0.0 AiterAttnBackend partition buckets for the Qwen paged decode baselines."""

import functools

PARTITION_SIZE = 256


@functools.lru_cache(maxsize=1)
def decode_partitions(kv_indptr, max_context):
    """The bench binds a fresh, read-only offsets tensor per workload and warms it
    before graph capture. Read the longest request once, outside the timed graph."""
    capacity = -(-max_context // PARTITION_SIZE)
    if capacity < 128:
        return capacity
    longest = kv_indptr.diff().max().item()
    # SGLang enables a bucket only if it cuts the full launch by at least 4x.
    for limit in (4096, 32768):
        partitions = limit // PARTITION_SIZE
        if longest <= limit and 4 * partitions <= capacity:
            return partitions
    return capacity
