# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's speculative verification on vocabulary-sharded target logits (``GPUModelRunner.sample``): its route
(``api``) and the op (``vocab_sharded_rejection_sample``)."""

from aklr.plugins.vllm.layers.vocab_sharded_rejection import api
from aklr.plugins.vllm.layers.vocab_sharded_rejection.api import vocab_sharded_rejection_sample

__all__ = ["api", "vocab_sharded_rejection_sample"]
