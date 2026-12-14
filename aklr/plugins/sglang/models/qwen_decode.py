# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SGLang 1.0.0 AiterAttnBackend partition buckets for the Qwen paged decode baselines."""

import functools
from abc import abstractmethod

from aklr.core.contract.baseline import OpBaseline

PARTITION_SIZE = 256


def decode_partitions(kv_indptr, max_context):
    """The partitions sglang launches on a max_context-token server for the batch kv_indptr
    offsets, read off their longest request as sglang reads it off its host lengths."""
    capacity = -(-max_context // PARTITION_SIZE)
    if capacity < 128:
        return capacity
    return bucket_partitions(kv_indptr.diff().max().item(), capacity)


def bucket_partitions(longest, capacity):
    """The partitions sglang launches for a batch whose longest request is longest tokens, on a
    server of capacity partitions, 128 or more."""
    # SGLang enables a bucket only if it cuts the full launch by at least 4x.
    for limit in (4096, 32768):
        partitions = limit // PARTITION_SIZE
        if longest <= limit and 4 * partitions <= capacity:
            return partitions
    return capacity


class PagedDecodeBaseline(OpBaseline):
    """A Qwen paged decode, whose partitions sglang picks on the host before it launches:
    ``baseline`` picks them from each call's offsets, ``bind`` once, outside the timing."""

    def baseline(self, **call):
        return self.decode(self.partitions(**call), **call)

    def bind(self, **call):
        return functools.partial(self.decode, self.partitions(**call), **call)

    @abstractmethod
    def partitions(self, **call):
        """decode_partitions of the call."""

    @abstractmethod
    def decode(self, partitions, **call):
        """The baseline's outputs on the call, launched over partitions."""
