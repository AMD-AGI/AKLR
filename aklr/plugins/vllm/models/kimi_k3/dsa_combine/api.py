# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA decode combine's api. Its kernel waits inside itself on every other rank of the DCP group, so every rank
must call it at the same point with the same rows and take the dispatcher's verdict alike: the caller (the DSA
layers' ``gated_core``, ``kimi_k3/dsa_attention.py``) agrees it over the TP group, sets the group up through the
serving kernel's ``runtime.setup`` before that kernel's first call, and watches its FAILED word after every step
(``aklr.plugins.vllm.ranks``)."""

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.kimi_k3.dsa_combine.contract import KIMI_K3_DSA_DCP_COMBINE_VUP_GATE

__all__ = ["kimi_k3_dsa_dcp_combine_vup_gate"]


@api(KIMI_K3_DSA_DCP_COMBINE_VUP_GATE)
def kimi_k3_dsa_dcp_combine_vup_gate(
    part, lse, w_uv, gate, seq_lens, query_start_loc, tp_size=8, base_e=True, out=None
): ...
