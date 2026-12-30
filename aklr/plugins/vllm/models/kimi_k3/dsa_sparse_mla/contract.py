# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA sparse MLA under decode context parallelism (DCP) on vLLM 0.35.0, in a step with prefills: every
row of the step (the prefill chunk's and the decode rows') attends with every query head (the DCP group's query
gather) over this rank's share of its top-k KV rows. vLLM runs it in ``ROCMAiterMLASparseImpl.forward_mqa``
(``v1/attention/backends/mla/rocm_aiter_mla_sparse.py``) as two launches: ``triton_filter_and_convert_dcp_index``
takes each row's top-k positions (the indexer's global ones) to this rank's KV rows, -1 for the positions another rank
holds, and aiter's sparse MLA (``rocm_aiter_ops.triton_sparse_mla_fwd``) reads all topk entries of every row, the -1
ones masked. A rank holds about 1 / dcp_size of a row's positions, so aiter's kernel computes about dcp_size times
the scores the row needs. The op is that stretch: its output and its natural-log LSE, which vLLM's DCP combine merges
over the ranks.

vLLM's KV cache row is one fp8_ds_mla record of 656 bytes: the latent's 512 fp8 e4m3 values, its four float32 scales
(one a 128 values), the rope part's 64 bf16 values. The op takes the record's three parts as three views of the pool's
rows (kv_latent, kv_scale, kv_rope), any distance apart: vLLM's are views of the one record buffer."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    CausalTopkDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LogUniformDistribution,
    SqnrBound,
    StridedRows,
    ToleranceBound,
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
from aklr.plugins.vllm.models.kimi_k3.dsa_sparse_mla.baseline import KimiK3VllmDsaSparseMlaBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_sparse_mla.reference import (
    KV_LORA_RANK,
    QK_ROPE_HEAD_DIM,
    SCALE_GROUP,
    KimiK3VllmDsaSparseMlaReference,
)

__all__ = ["CONTRACTS", "KIMI_K3_VLLM_DSA_SPARSE_MLA", "PREFIX_POSITIONS"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()
# The top-k positions are drawn as the rows of a prefill chunk deep enough in its request that every row names topk
# positions (vLLM pads a row of a short context with -1: the op holds those as positions it does not read)
PREFIX_POSITIONS = 2048
# The most rows a call has: with q's rows up to twice a row apart (the bench's strided rows), q and out each span
# fewer than 2**31 elements (96 heads: 16384 * 2 * 55296 is 1.8e9). vLLM's steps have at most max_num_batched_tokens
# rows: 10240 in Kimi-K3.1-Pro's recipe
_MAX_TOKENS = 1 << 14
# The latent's scales drawn about as vLLM's fp8_ds_mla writer leaves them for a normalized latent, 2**-8 to 1; vLLM
# writes powers of two, exp2(ceil(log2(max(amax / 448, 1e-4)))), which the contract's [2**-14, 2**7] holds
_SCALES = LogUniformDistribution(log2_lo=-8, log2_hi=0)


# The block geometry the bench draws the block table for (a scalar is no symbol of a distribution): blocks of 1024
# local tokens (Kimi-K3.1-Pro's attention block under vLLM 0.35.0), 8192 KV rows apart (other layers' pages between
# them, as vLLM packs a block row); its workloads pass these block_size and block_stride
_BENCH_BLOCK_SIZE, _BENCH_BLOCK_STRIDE = 1024, 8192


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_VLLM_DSA_SPARSE_MLA = OpContract(
    contract_id="kimi_k3_vllm_dsa_sparse_mla@1.0",
    description=(
        "Row t's top-k positions topk_indices[t] (a request's token positions, -1 for none) name the KV rows rank "
        "dcp_rank holds of them: position p is the rank's when (p // cp_interleave) % dcp_size == dcp_rank, as its "
        "local token j = (p // (dcp_size * cp_interleave)) * cp_interleave + p % cp_interleave, read where "
        "j // block_size < table_width as KV row block_table[req_id[t], j // block_size] * block_stride + j % "
        "block_size. A KV row's key is its latent, kv_latent's fp8 value times its group's kv_scale (one a 128 "
        "values) rounded to bf16, then its rope part kv_rope; its value is the latent. Head h of row t scores each "
        "KV row read as q[t, h] . key * sm_scale (float32); out[t, h] is the softmax-weighted sum of their values, "
        "rounded to bf16, and lse[t, h] the natural log of the sum of exp(score). A row that reads no KV row has "
        "out 0 and lse -inf. Every block_table entry b of a read position satisfies b * block_stride + block_size "
        "<= n_rows. Every kv_scale is a power of two in [2^-14, 2^7]: the value scale folds into the softmax "
        "weights before they are rounded to bf16, which equals the scale times the bf16 weight (an fp8_ds_mla "
        "latent's amax of 448 * 2^7 is far past any served row's). q and out each span fewer than 2^31 elements."
    ),
    op_type="dsa_sparse_mla",
    axes={
        "n_tokens": axis(
            "Rows of the step: the prefill chunk's and the decode rows', one query each.",
            1,
            _MAX_TOKENS,
            is_var=True,
            any_size=True,
        ),
        "n_heads": axis(
            "Query heads of a row: every rank's after the DCP group's query gather.", 16, 128, multiple_of=16
        ),
        "topk": axis("Top-k positions a row names.", 16, 4096, multiple_of=16),
        "n_reqs": axis("Requests of the step: rows of the block table.", 1, 4096, is_var=True, any_size=True),
        "table_width": axis(
            "Blocks a request's row of the block table holds.", 1, 1 << 20, is_var=True, any_size=True
        ),
        "n_rows": axis("Rows of this rank's KV pool.", 1, (1 << 31) - 1, is_var=True, any_size=True),
    },
    attrs={
        "dcp_size": attr("Ranks of the DCP group.", 8, default=8, param_name="dcp_size", abbrev="dcp"),
        "cp_interleave": attr(
            "Consecutive positions a rank holds before the next rank's (vLLM's cp_kv_cache_interleave_size).",
            1,
            default=1,
            param_name="cp_interleave",
            abbrev="il",
        ),
    },
    constraints=(
        # the top-k rows are a chunk PREFIX_POSITIONS deep: each row names topk distinct positions
        f"topk <= {PREFIX_POSITIONS}",
        f"n_rows >= {_BENCH_BLOCK_SIZE}",
    ),
    inputs={
        "q": TensorSpec(
            description="Each row's query per head: the absorbed latent part (512), then the rope part (64).",
            shape=("n_tokens", "n_heads", KV_LORA_RANK + QK_ROPE_HEAD_DIM),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "kv_latent": TensorSpec(
            description="Each KV row's latent, fp8 e4m3 (an fp8_ds_mla record's first 512 bytes).",
            shape=("n_rows", KV_LORA_RANK),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=_FINITE,
        ),
        "kv_scale": TensorSpec(
            description="Each KV row's latent scales, one a 128 values (the record's next 16 bytes).",
            shape=("n_rows", KV_LORA_RANK // SCALE_GROUP),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=_SCALES,
        ),
        "kv_rope": TensorSpec(
            description="Each KV row's rope part (the record's last 128 bytes).",
            shape=("n_rows", QK_ROPE_HEAD_DIM),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "topk_indices": TensorSpec(
            description="Each row's top-k token positions of its request (the indexer's, merged over the DCP "
            "group), -1 for none.",
            shape=("n_tokens", "topk"),
            dtype=_INT32,
            distribution=CausalTopkDistribution(
                hi=f"n_tokens + {PREFIX_POSITIONS} - 1", prefix=PREFIX_POSITIONS
            ),
        ),
        "req_id": TensorSpec(
            description="Each row's request: its row of the block table.",
            shape=("n_tokens",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_reqs - 1"),
        ),
        "block_table": TensorSpec(
            description="Each request's KV blocks on this rank, in token order.",
            shape=("n_reqs", "table_width"),
            dtype=_INT32,
            distribution=IntRangeDistribution(
                lo=0, hi=f"(n_rows - {_BENCH_BLOCK_SIZE}) // {_BENCH_BLOCK_STRIDE}"
            ),
        ),
        "dcp_rank": ScalarSpec(
            description="This rank in the DCP group.", dtype=DType.INT32, interval=(0, 7), default=0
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
            description="Each head's output in the latent's basis: the softmax-weighted sum of the read rows' "
            "latents.",
            shape=("n_tokens", "n_heads", KV_LORA_RANK),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            # the weights rounded to bf16 before they weigh the values, as aiter's kernel does: about 50 dB
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        ),
        "lse": TensorSpec(
            description="Natural log-sum-exp of each head's scores; -inf for a row that reads no KV row.",
            shape=("n_tokens", "n_heads"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            error_bounds=ToleranceBound(absolute_tolerance=1e-3, relative_tolerance=1e-3),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # vLLM's: the pool's parts are views of its records, and the gathered query may keep padded heads'
            # storage
            "strided_rows": LayoutVariant(
                layouts={name: StridedRows() for name in ("q", "kv_latent", "kv_scale", "kv_rope")},
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=KimiK3VllmDsaSparseMlaReference(),
    baseline=KimiK3VllmDsaSparseMlaBaseline(),
)

CONTRACTS = (KIMI_K3_VLLM_DSA_SPARSE_MLA,)
