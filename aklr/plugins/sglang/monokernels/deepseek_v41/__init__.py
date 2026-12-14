# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash monokernels (RFC #43949): the spec in ``spec.py`` and the DSpark draft's in ``draft.py``,
and the ops they call (``contract.py``, ``api.py``, their kernels in ``impls``): a decoder layer as one launch or as
K1 and K2, the index sources' K2i, the owed mHC post fused into its reader, and the committed KV into the draft
stages. The SGLang glue around them, with the sampled draft's Markov block, is ``speculative.dsv41_glue``; the
Engram rows' gather and the verify step's head are in ``models.deepseek_v41``.

Adapted from vLLM's DeepSeek-V4.1 mono decode, whose shared stages come from
ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6 (MIT License, Copyright (C)
2026, Advanced Micro Devices, Inc.); each kernel source names its origin.
"""

# DeepSeek-V4.1-Flash's shapes, routing and activation, which the kernels build in
HF_CONFIG = dict(
    hidden_size=5120,
    moe_intermediate_size=2304,
    n_routed_experts=384,
    num_experts_per_tok=6,
    n_shared_experts=1,
    routed_scaling_factor=1.5,
    scoring_func="sqrtsoftplus",
    norm_topk_prob=True,
    topk_method="noaux_tc",
    hidden_act="silu",
    swiglu_limit=10.0,
    hc_mult=4,
    hc_sinkhorn_iters=20,
    hc_eps=1e-6,
    rms_norm_eps=1e-20,
    hc_pre_from_prev_sublayer=True,
    head_dim=512,
    q_lora_rank=1280,
    qk_rope_head_dim=64,
    sliding_window=128,
    index_topk=512,
    index_n_heads=32,
    index_head_dim=128,
)
