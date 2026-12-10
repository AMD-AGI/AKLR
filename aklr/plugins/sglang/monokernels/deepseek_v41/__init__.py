# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash (MXFP4 experts) on gfx950: the spec in ``spec.py`` and the draft's in ``draft.py``,
the ops in this package (the layers' K1, K2 and the index sources' K2i; the owed mHC post fused into its reader;
the committed KV into the draft stages), the Engram rows' gather (``engram_rows``) and the sampled draft's Markov
block (``draft_sampler``, ``gfx950/markov``). The SGLang glue around them is ``speculative.dsv41_glue``.

The launches are sgl-amd-mono's DeepSeek-V4.1 mono decode (Apache-2.0), adapted from vLLM's, whose shared
stages come from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6 (MIT License, Copyright (C) 2026,
Advanced Micro Devices, Inc.); each source names its origin.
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
# a candidate source's (``candidate_source_layer_id``) top blocks, which K2i scores
CANDIDATES = dict(candidate_topk_blocks=2048, candidate_block_size=8)
