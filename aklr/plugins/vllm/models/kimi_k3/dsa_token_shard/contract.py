# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA attention of a prefill under decode context parallelism (DCP) on vLLM 0.35.0, sharded by token:
the stretch of ``MLAAttention.forward_impl`` from the absorbed query of this rank's heads to the up-projected output of
those heads (vLLM: the DCP group's query gather, each rank's sparse MLA over its share of the KV rows, W_UV on every
head's partial, the merge by LSE over the ranks).

vLLM moves every rank's query heads of every row to every rank (the DCP gather, a row's 96 heads x 576 values), has
each rank attend over the KV rows it holds, and merges the eight partials. Sharded by token instead, each rank
attends one eighth of the rows with every head over all of their KV rows: the query heads of its rows come to it (an
eighth of the gather's bytes), the KV rows of the step's requests go to every rank (656 bytes a token), and the
up-projected heads go back to the ranks that own them (128 values a head, not 512). The top-k positions are the
indexer's, merged over the group before the stretch, the same on every rank.

It has ``ranks="dcp_size"``: every rank of the DCP group (Kimi-K3.1's TP group) calls it once, with the same rows."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    CausalTopkDistribution,
    DrawnIntRangeDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    SqnrBound,
    StridedRows,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.models.kimi_k3.dsa_token_shard.baseline import KimiK3VllmDsaTokenShardAttnBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_token_shard.reference import (
    KV_LORA_RANK,
    QK_ROPE_HEAD_DIM,
    SCALE_GROUP,
    V_HEAD_DIM,
    KimiK3VllmDsaTokenShardAttnReference,
)

__all__ = [
    "CONTRACTS",
    "KIMI_K3_VLLM_DSA_TOKEN_SHARD_ATTN",
    "MAX_CONTEXT",
    "MAX_REQS",
    "MAX_TOKENS",
]

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
# the most tokens the step's requests hold in all: a rank receives each other rank's share of their KV rows, and
# keeps all of them for the step (656 bytes a token: 86 MB at this count)
MAX_CONTEXT = 1 << 17
# the most rows and requests a step has (the Q region's rows, the workspace's padding)
MAX_TOKENS, MAX_REQS = 10240, 64
# the bench's block geometry: blocks of 1024 local tokens (Kimi-K3.1-Pro's attention block under vLLM 0.35.0), 8192
# KV rows apart
_BENCH_BLOCK_SIZE, _BENCH_BLOCK_STRIDE = 1024, 8192
# the bench's requests: each as long as its row of the block table reaches, at most MAX_CONTEXT tokens in all; the
# rows at least this deep in them, so that every row names topk positions
_BENCH_LENGTH = f"min(table_width * dcp_size * {_BENCH_BLOCK_SIZE}, {MAX_CONTEXT} // n_reqs)"
_BENCH_PREFIX = 2048


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_VLLM_DSA_TOKEN_SHARD_ATTN = OpContract(
    contract_id="kimi_k3_vllm_dsa_token_shard_attn@1.0",
    description=(
        "Every rank r of the DCP group calls the op once, with the same rows (a prefill's, n_tokens of them), its "
        "own query heads q (heads r * n_local_heads on of the group's n_heads), its own KV pool and block table, "
        "and the rows' shared top-k positions, requests and the requests' lengths. Position p of a request is held "
        "by rank (p // cp_interleave) % dcp_size as its local token j = (p // (dcp_size * cp_interleave)) * "
        "cp_interleave + p % cp_interleave, at KV row block_table[req, j // block_size] * block_stride + j % "
        "block_size of that rank's pool. A KV row's key is its latent, the fp8 value times its group's scale (one a "
        "128 values) rounded to bf16, then its rope part; its value is the latent. For row t and head h of the "
        "group (q[t, h] the query of rank h // n_local_heads), the scores are q[t, h] . key * sm_scale over the KV "
        "rows of t's top-k positions (-1 for none), in float32; a[t, h] the softmax-weighted sum of their values; "
        "out[t, h] on the rank that owns h: a[t, h] times w_uv[h] (512 x 128), rounded to bf16. A row with no "
        "position has out 0. As vLLM's step: the requests hold at most MAX_CONTEXT tokens in all; seq_lens[req] "
        "covers every position its rows name; a request's row of the block table holds a block for every local token "
        "below its length, each inside the pool (block_table[req, b] * block_stride + block_size <= n_rows)."
    ),
    op_type="dsa_token_shard",
    axes={
        # at least a row a rank; at most vLLM's max_num_batched_tokens of the daily recipe, the Q region's size
        "n_tokens": axis(
            "Rows of the prefill, the same on every rank.", 8, MAX_TOKENS, is_var=True, any_size=True
        ),
        "n_local_heads": axis("Query heads a rank holds.", 1, 128),
        "n_heads": axis("Query heads of the group.", 8, 1024),
        "topk": axis("Top-k positions a row names.", 16, 4096, multiple_of=16),
        # the KV workspace holds MAX_CONTEXT tokens and a 64-token page of padding a request
        "n_reqs": axis(
            "Requests of the rows: rows of the block table.", 1, MAX_REQS, is_var=True, any_size=True
        ),
        "table_width": axis(
            "Blocks a request's row of the block table holds.", 1, 1 << 20, is_var=True, any_size=True
        ),
        "n_rows": axis("Rows of this rank's KV pool.", 1, (1 << 31) - 1, is_var=True, any_size=True),
    },
    attrs={
        "dcp_size": attr("Ranks of the DCP group.", 8, 1, default=8, param_name="dcp_size", abbrev="dcp"),
        "cp_interleave": attr(
            "Consecutive positions a rank holds before the next rank's (vLLM's cp_kv_cache_interleave_size).",
            1,
            default=1,
            param_name="cp_interleave",
            abbrev="il",
        ),
    },
    constraints=("n_heads == n_local_heads * dcp_size",),
    inputs={
        "q": TensorSpec(
            description="This rank's query heads of every row: the absorbed latent part (512), then the rope part.",
            shape=("n_tokens", "n_local_heads", KV_LORA_RANK + QK_ROPE_HEAD_DIM),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "kv_latent": TensorSpec(
            description="This rank's KV rows' latent, fp8 e4m3 (an fp8_ds_mla record's first 512 bytes).",
            shape=("n_rows", KV_LORA_RANK),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=_FINITE,
        ),
        "kv_scale": TensorSpec(
            description="This rank's KV rows' latent scales, one a 128 values (the record's next 16 bytes).",
            shape=("n_rows", KV_LORA_RANK // SCALE_GROUP),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=LogUniformDistribution(log2_lo=-8, log2_hi=0),
        ),
        "kv_rope": TensorSpec(
            description="This rank's KV rows' rope part (the record's last 128 bytes).",
            shape=("n_rows", QK_ROPE_HEAD_DIM),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "topk_indices": TensorSpec(
            description="Each row's top-k positions of its request (the indexer's, merged over the group), -1 for "
            "none; the same on every rank.",
            shape=("n_tokens", "topk"),
            dtype=_INT32,
            distribution=CausalTopkDistribution(hi=f"{_BENCH_LENGTH} - 1", prefix=_BENCH_PREFIX),
            shared=True,
        ),
        "req_id": TensorSpec(
            description="Each row's request: its row of the block table; the same on every rank.",
            shape=("n_tokens",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_reqs - 1"),
            shared=True,
        ),
        "seq_lens": TensorSpec(
            description="Each request's length (its positions over the group); the same on every rank.",
            shape=("n_reqs",),
            dtype=_INT32,
            distribution=DrawnIntRangeDistribution(
                lo=1, hi=MAX_CONTEXT, draw_lo=_BENCH_LENGTH, draw_hi=_BENCH_LENGTH
            ),
            shared=True,
        ),
        "block_table": TensorSpec(
            description="Each request's KV blocks on this rank, in local token order.",
            shape=("n_reqs", "table_width"),
            dtype=_INT32,
            distribution=DrawnIntRangeDistribution(
                lo=0,
                hi="n_rows - 1",
                draw_lo=0,
                draw_hi=f"(n_rows - {_BENCH_BLOCK_SIZE}) // {_BENCH_BLOCK_STRIDE}",
            ),
        ),
        "w_uv": TensorSpec(
            description="Every head's up-projection of the latent (vLLM's W_UV of the group, heads in rank order).",
            shape=("n_heads", KV_LORA_RANK, V_HEAD_DIM),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=LecunNormalDistribution(fan_in=str(KV_LORA_RANK)),
            lifetime="weight",
            shared=True,
        ),
        "block_size": ScalarSpec(
            description="Local tokens a KV block holds (vLLM's attention block size).",
            dtype=DType.INT32,
            interval=(1, 1 << 20),
            default=_BENCH_BLOCK_SIZE,
        ),
        "block_stride": ScalarSpec(
            description="KV rows from one block to the next (vLLM's block_stride_rows): block_size or more.",
            dtype=DType.INT32,
            interval=(1, (1 << 31) - 1),
            default=_BENCH_BLOCK_STRIDE,
        ),
        "sm_scale": ScalarSpec(
            description="Multiplies every score.",
            dtype=DType.FLOAT32,
            # its product with log2(e) stays a finite float32
            interval=(2.0**-24, 2.0**24),
            default=0.07216878235340118,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="This rank's heads of every row, up-projected: the input of o_proj.",
            shape=("n_tokens", "n_local_heads", V_HEAD_DIM),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            # against vLLM's stretch (eight bf16 partials, each up-projected and rounded, merged by LSE): one softmax
            # over every KV row, rounded once, is about 49 dB from it on N(0, 1) queries (each about 51-53 dB from
            # the float32 math)
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # vLLM's: the pool's parts are views of its 656-byte records
            "strided_rows": LayoutVariant(
                layouts={name: StridedRows() for name in ("kv_latent", "kv_scale", "kv_rope")},
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="dcp_size",
    reference=KimiK3VllmDsaTokenShardAttnReference(),
    baseline=KimiK3VllmDsaTokenShardAttnBaseline(),
)

CONTRACTS = (KIMI_K3_VLLM_DSA_TOKEN_SHARD_ATTN,)
