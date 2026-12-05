# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA decode under decode context parallelism (DCP) from the indexer's local top-k to the layer's
attention output (``models/kimi_k3/amd/dsa.py`` and ``mla_attention.py``): every rank of the DCP group holds its own
share of each row's KV and its local top-k candidates of it; the row's global top-k is taken over every rank's
candidates (``akr_dsa.gather_merge``), each rank attends over its own KV rows of it for all of the group's heads
(``akr_dsa.sparse_mla_decode``), and the rank that owns a head combines the ranks' partial outputs of it by their
LSEs after the W_UV up-projection, times the layer's output gate (``akr_dsa.combine``). vLLM's Kimi-K3.1 image runs
the three as three launches, the first on the layer's auxiliary stream: amd_kernels'
``dcp8_topk_gather_merge_top2048`` (AKLR's ``kimi_k3_dcp_topk_merge`` where its route takes the step),
``fp8_sparse_mla_decode`` and ``dcp8_lse_combine_vup``. This op is the three in one call, on the stream of the
last.

The KV cache is vLLM's fp8_ds_mla records (512 e4m3 codes, four float32 scales, 64 bf16 rope values: 656 bytes),
any distance apart. No AKLR distribution draws such a record, so the op takes its three parts as three tensors of
their own types, each a row a record (``strided_rows``): a caller with the records views their bytes."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    CuSeqlensDistribution,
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
from aklr.plugins.vllm.models.kimi_k3.dcp_topk_merge.contract import KIMI_K3_DCP_TOPK_MERGE
from aklr.plugins.vllm.models.kimi_k3.dsa_back.baseline import KimiK3DsaBackBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_back.reference import (
    HEADS,
    KV_LORA_RANK,
    LOCAL_HEADS,
    ROPE_DIM,
    TILE,
    V_HEAD_DIM,
    KimiK3DsaBackReference,
)

__all__ = ["CONTRACTS", "KIMI_K3_DSA_BACK"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FINITE = FiniteDistribution()
# the candidates' scores and indices are the merge's, drawn as its contract draws them
_MERGE = KIMI_K3_DCP_TOPK_MERGE.inputs
# bench draws its block stride from the workload, 64 KV rows (the merge's): the pages are drawn so that every
# candidate's KV row at that stride lies in the cache
_BLOCK_STRIDE = 64
# amd_kernels states its two kernels against their float references: the sparse MLA's partial rows at a cosine
# above 0.9999 and its LSE within 1e-2 (the query in fp8 with an fp8 residual, P in fp16), the combine's output at
# a cosine above 0.9999 given the partials (the up-projection's four fp32 partial sums, a reciprocal for the
# division). A cosine of 0.9999 is 37 dB and an LSE off by 1e-2 a weight off by 1 in 100, 40 dB: the two together
# leave the output above 34 dB, which this bound holds with 4 dB to spare. The reference's check also holds each
# row by itself.
_OUT = SqnrBound(min_sqnr_db=30.0)


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_DSA_BACK = OpContract(
    contract_id="kimi_k3_dsa_back@1.0",
    description=(
        "Every rank r of the DCP group calls the op once, with its own inputs. Rank r's KV rows of a row are "
        "kimi_k3_dcp_topk_merge's of its scores, local_idx, block_table and block_stride among every rank's: its "
        "live candidates of the row's global top-k, in position order, each the KV row block_table[row, j // "
        "page_size] * block_stride + j % page_size of its local index j. A KV row n is the key [kv_latent[n] * "
        f"kv_scale[n] (each scale its {TILE} columns) | kv_rope[n]] and the value kv_latent[n] * kv_scale[n]. Per "
        f"head h of the {HEADS}, in float32: s_j = sm_scale * q[row, h] . key_j over rank r's KV rows j of the "
        "row, lse_r = log(sum_j exp(s_j)) and x_r = bf16(sum_j softmax(s)_j * value_j); x_r = 0 and lse_r = -inf "
        "for a row with no KV row there. lse_r counts as -inf for a row past query_start_loc[n_seqs] and for a row "
        "of a request i (query_start_loc[i] <= row < query_start_loc[i + 1]) whose seq_lens[i] is 0, on rank r's "
        f"own two tables, and where it is NaN or +inf. Rank d's out[row, i] is of head h = {LOCAL_HEADS} * d + i: "
        "v_r = bf16(x_r @ W_UV[h]) with rank d's w_uv_t[h] (W_UV[h] transposed), w_r = exp(lse_r - max_r lse_r) / "
        "sum_r of the same (0 on every rank where every lse_r is -inf; a rank of weight 0 adds nothing), and "
        "out[row, i] = bf16(bf16(sum_r w_r * v_r) * sigmoid(gate[row, i])), the sum in rank order."
    ),
    op_type="dsa_back",
    axes={
        "n_rows": axis("Decode rows of the step, the same on every rank.", 1, 256, is_var=True),
        "topk": axis(
            "Candidates a rank holds per row, and the row's global top-k.", 16, 4096, multiple_of=16
        ),
        "n_pages": axis("Pages of a row's block table.", 1, 65536, is_var=True, any_size=True),
        # the kernel reaches its records through the candidates' KV rows: any cache that holds them serves
        "n_records": axis("KV rows of the cache.", 1, 2**31 - 1, is_var=True, any_size=True),
        "n_seqs": axis("Requests of the step.", 1, 256, is_var=True),
        "n_starts": axis("Entries of query_start_loc: the requests plus one.", 2, 257, is_var=True),
    },
    constraints=("n_seqs <= n_rows", "n_starts == n_seqs + 1", "n_records >= page_size"),
    attrs={
        "dcp_size": attr("Ranks of the DCP group.", 8, 1, default=8, param_name="dcp_size", abbrev="dcp"),
        # vLLM's packed block row of a DSA layer: 1152 tokens under the served recipe (kimi_k3_dcp_topk_merge)
        "page_size": attr(
            "Tokens of a KV page (vLLM's attention block size).",
            1152,
            64,
            default=1152,
            param_name="page_size",
            abbrev="page",
        ),
    },
    inputs={
        "scores": _MERGE["scores"],
        "local_idx": _MERGE["local_idx"],
        "block_table": TensorSpec(
            description="Each row's physical KV page of each of its pages (vLLM's block table of the row's request).",
            shape=("n_rows", "n_pages"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi=f"(n_records - page_size) // {_BLOCK_STRIDE}"),
        ),
        "q": TensorSpec(
            description=(
                f"Each row's query of every head of the group, {KV_LORA_RANK} latent then {ROPE_DIM} rope columns "
                "(the query gather's output)."
            ),
            shape=("n_rows", HEADS, KV_LORA_RANK + ROPE_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "kv_latent": TensorSpec(
            description=(
                "Each KV row's latent as e4m3 codes (a record's first bytes); every KV row the block tables give a "
                "candidate lies in the cache."
            ),
            shape=("n_records", 1, KV_LORA_RANK),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=_FINITE,
        ),
        "kv_scale": TensorSpec(
            description=(
                f"Each KV row's scale of each {TILE} latent columns: a power of two of at most 2**7 (vLLM's writer: "
                "2**ceil(log2(max(amax, 1e-4) / 448)))."
            ),
            shape=("n_records", 1, KV_LORA_RANK // TILE),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            # one, a power of two
            distribution=LogUniformDistribution(log2_lo=0, log2_hi=0),
        ),
        "kv_rope": TensorSpec(
            description="Each KV row's rope part (a record's last bytes).",
            shape=("n_records", 1, ROPE_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "w_uv_t": TensorSpec(
            description=(
                "W_UV of every head of the group, transposed: [head, value column, latent column], as every rank "
                f"holds it. A rank's call reads its own {LOCAL_HEADS} heads'."
            ),
            shape=(HEADS, V_HEAD_DIM, KV_LORA_RANK),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in=KV_LORA_RANK),
            lifetime="weight",
        ),
        "gate": TensorSpec(
            description="The layer's output gate of each row before its sigmoid (g_proj's output).",
            shape=("n_rows", LOCAL_HEADS * V_HEAD_DIM),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "seq_lens": TensorSpec(
            description="Each request's tokens in this rank's share of the KV: 0 where the rank holds none of it.",
            shape=("n_seqs",),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_pages * page_size"),
        ),
        "query_start_loc": TensorSpec(
            description="Each request's first row, then the rows of all of them: rows from there on are padding.",
            shape=("n_starts",),
            dtype=_INT32,
            distribution=CuSeqlensDistribution(min_seqlen=1, total="n_rows"),
        ),
        "block_stride": ScalarSpec(
            description="KV rows from one physical page to the next (vLLM's block_stride_rows).",
            dtype=DType.INT32,
            interval=(1, 2**31 - 1),
            default=_BLOCK_STRIDE,
        ),
        "sm_scale": ScalarSpec(
            description="The scores' scale (the attention's 1 / sqrt(query columns)).",
            dtype=DType.FLOAT32,
            interval=(2.0**-20, 1.0),
            default=(KV_LORA_RANK + ROPE_DIM) ** -0.5,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="This rank's heads of the layer's attention output, gated.",
            shape=("n_rows", LOCAL_HEADS, V_HEAD_DIM),
            dtype=_BF16,
            error_bounds=_OUT,
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # vLLM's: the query a row of the gather's wider buffer, the cache's three parts each a record apart
            "strided_rows": LayoutVariant(
                layouts={
                    "q": StridedRows(),
                    "kv_latent": StridedRows(),
                    "kv_scale": StridedRows(),
                    "kv_rope": StridedRows(),
                },
                detect_facts=_storage_facts("strided_rows"),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="dcp_size",
    reference=KimiK3DsaBackReference(),
    baseline=KimiK3DsaBackBaseline(),
)

CONTRACTS = (KIMI_K3_DSA_BACK,)
