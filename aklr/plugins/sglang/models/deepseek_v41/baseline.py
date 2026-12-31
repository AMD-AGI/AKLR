# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import DistOpBaseline, OpBaseline
from aklr.plugins.sglang.models.deepseek_v41.reference import DRAFT_KV, DRAFT_STAGES

__all__ = [
    "DraftBlockMetadataBaseline",
    "DraftCommitBaseline",
    "DraftHeadBaseline",
    "DraftInjectBaseline",
    "HcBoundaryBaseline",
    "HcSinkhornBaseline",
    "VerifyMetadataBaseline",
    "WoAMxfp8Baseline",
]


class HcBoundaryBaseline(OpBaseline):
    def baseline(self, *, residual, pre_prev, hc_fn, x=None, post=None, comb=None, **_):
        """What sglang 0.5.23 runs on HIP: _hc_boundary_partials as sglang calls it, which picks its regime by the
        row count: the Triton kernel, one 64-column slice per program (the wide 32-row tile where it applies), and
        from 1024 rows the gfx950 prefill kernel where it takes the call."""
        import torch
        from sglang.kernels.ops.layernorm.mhc_boundary_hip import _hc_boundary_partials

        residual_out = torch.empty_like(residual) if x is not None else None
        y = torch.empty_like(residual[:, 0])
        part_mix, part_sq = _hc_boundary_partials(
            x,
            residual,
            post,
            comb,
            pre_prev,
            hc_fn,
            residual_out,
            y,
            hc_mult=residual.shape[1],
        )
        out = {"y": y, "part_mix": part_mix, "part_sq": part_sq}
        if x is not None:
            out["residual_out"] = residual_out
        return out


class HcSinkhornBaseline(OpBaseline):
    def baseline(
        self, *, part_mix, part_sq, hc_scale, hc_base, rms_eps=1e-6, hc_eps=1e-6, k, sinkhorn_iters=20, **_
    ):
        """What sglang 0.5.23 runs on HIP alone: hc_mix_reduce_sinkhorn_vec, a row a program."""
        import torch
        from sglang.kernels.ops.layernorm.mhc_boundary_hip import hc_mix_reduce_sinkhorn_vec

        n_slices, m, mix = part_mix.shape
        hc = 4
        out = {
            "pre": torch.empty((m, hc), dtype=torch.float32, device=part_mix.device),
            "post": torch.empty((m, hc), dtype=torch.float32, device=part_mix.device),
            "comb": torch.empty((m, hc, hc), dtype=torch.float32, device=part_mix.device),
        }
        hc_mix_reduce_sinkhorn_vec(
            part_mix,
            part_sq,
            hc_scale,
            hc_base,
            out["pre"],
            out["post"],
            out["comb"],
            k=k,
            rms_eps=rms_eps,
            mix=mix,
            hc_mult=hc,
            num_slices=n_slices,
            sinkhorn_iters=sinkhorn_iters,
            hc_eps=hc_eps,
        )
        return out


class WoAMxfp8Baseline(OpBaseline):
    def baseline(self, *, o, wo_a, quantized=None, scales=None, storage="row_major"):
        """What sglang 0.5.23's wo_a_fp8_grid_matmul runs on gfx950 for an MXFP8 wo_b: its fork of
        aiter's batched GEMM with the quantization in the epilogue, split eight ways along K up to 64
        rows."""
        from sglang.kernels.ops.gemm.gfx95_batched_gemm_bf16_fp8_grid import batched_gemm_bf16_fp8_grid

        q, s = batched_gemm_bf16_fp8_grid(o, wo_a, fp8_grid=False, emit_fp8=True)
        return {"quantized": q, "scales": s}


# --- DSpark step metadata -------------------------------------------------------------------------------------

_HIP = "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix"
_VALUE_FIELDS = (
    "seq_lens_casual",
    "positions_casual",
    "swa_topk_lengths",
    "c4_topk_lengths_raw",
    "c4_topk_lengths_clamp1",
    "c128_topk_lengths_raw",
    "c128_topk_lengths_clamp1",
    "c1_topk_lengths_clamp1",
    "c2_topk_lengths_clamp1",
    "c4_sparse_topk_lengths",
    "c4_sparse_topk_lengths_raw",
    "c1_sparse_topk_lengths",
    "c2_sparse_topk_lengths",
)
_SLOT_FIELDS = ("c4_out_loc", "c128_out_loc", "c1_out_loc", "c2_out_loc")
_SPARSE_FIELDS = (
    "c4_sparse_page_indices",
    "c1_sparse_page_indices",
    "c2_sparse_page_indices",
    "c1_sparse_raw_indices",
    "c2_sparse_raw_indices",
)


def _backend(req_to_token, full_to_swa, rows_per_request, **fields):
    """sglang's DeepseekV4HipRadixBackend for DeepSeek-V4.1-Flash as its graphs build the step's metadata: pages of
    256, low ratios 1 and 2 (index-K pages of 64), no c4 or c128 compressor, its pool's paged SWA."""
    import importlib
    import types

    import torch
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    hip = importlib.import_module(_HIP)
    pool = types.SimpleNamespace(
        full_to_swa_index_mapping=full_to_swa,
        request_window=None,
        swa_req_ring_size=None,
        swa_valid_from=None,
        get_index_k_page_size=lambda compress_ratio=4: 64,
    )
    pool.translate_loc_from_full_to_swa = types.MethodType(
        DeepSeekV4TokenToKVPool.translate_loc_from_full_to_swa, pool
    )
    backend = object.__new__(hip.DeepseekV4HipRadixBackend)
    backend.__dict__.update(
        token_to_kv_pool=pool,
        req_to_token=req_to_token,
        MAX_SEQ_LEN_FOR_CAPTURE=req_to_token.shape[1],
        target_verify_num_draft_tokens=rows_per_request,
        cuda_int32_kwargs={"device": req_to_token.device, "dtype": torch.int32},
        page_size=256,
        low_ratios=(1, 2),
        has_c4=False,
        has_c128=False,
        dsa_topk_backend=types.SimpleNamespace(should_use_topk_v2=lambda: False),
        **fields,
    )
    return hip, backend


class VerifyMetadataBaseline(OpBaseline):
    def baseline(
        self, *, seq_lens, req_pool_indices, out_cache_loc, req_to_token, full_to_swa, sparse_indices,
        rows_per_request=6, **_,
    ):  # fmt: skip
        """What sglang 1.0.0's verify graph runs: make_forward_metadata_from_raw_verify on the graph's raw metadata,
        then (init_forward_metadata_in_graph) translate_loc_from_full_to_swa of the step's KV slots and
        token_req_indices of its rows. Its tensors by SGLang's names, not packed: the op's row_values, row_slots and
        sparse_indices are their stacks, which SGLang never makes, so the baseline times no stack."""
        import types

        import torch

        hip, backend = _backend(
            req_to_token,
            full_to_swa,
            rows_per_request,
            need_compress=True,
            index_topk=sparse_indices.shape[-1],
        )
        raw = hip.DSV4RawVerifyMetadata(
            req_pool_indices=req_pool_indices, seq_lens=seq_lens, out_cache_loc=out_cache_loc
        )
        meta = backend.make_forward_metadata_from_raw_verify(raw)
        core, rows = meta.core_attn_metadata, out_cache_loc.shape[0]
        swa_slots = backend.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc.long()).to(
            torch.int32
        )
        mode = types.SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: True)
        batch = types.SimpleNamespace(
            req_pool_indices=req_pool_indices,
            forward_mode=mode,
            ragged_verify_layout=None,
            spec_info=types.SimpleNamespace(draft_token_num=rows_per_request),
        )
        return {
            **{n: getattr(core, n) for n in (*_VALUE_FIELDS, *_SLOT_FIELDS, *_SPARSE_FIELDS)},
            "swa_slots": swa_slots,
            "token_req_indices": hip.token_req_indices(batch),
            "swa_page_indices": core.swa_page_indices,
            "page_table": core.page_table,
            "page_table_c1": meta.c1_indexer_metadata.page_table.view(rows, -1, 4),
            "page_table_c2": meta.c2_indexer_metadata.page_table.view(rows, -1, 2),
            "c128_page_indices": core.c128_page_indices,
        }


class DraftBlockMetadataBaseline(OpBaseline):
    def baseline(
        self, *, seq_lens, req_pool_indices, out_cache_loc, req_to_token, full_to_swa, rows_per_request=5, **_
    ):
        """What sglang 1.0.0's DSpark draft graph runs: init_forward_metadata_dspark_draft_block at the capture's
        maximum, then (init_forward_metadata_in_graph) translate_loc_from_full_to_swa of the block's KV slots. Its
        tensors by SGLang's names, not packed: the op's row_values is their stack, which SGLang never makes."""
        import torch

        _, backend = _backend(
            req_to_token, full_to_swa, rows_per_request, is_dspark_draft=True, is_dsv41=True, index_topk=512
        )
        meta = backend.init_forward_metadata_dspark_draft_block(
            max_seq_len=backend.MAX_SEQ_LEN_FOR_CAPTURE,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            out_cache_loc=out_cache_loc,
            block_size=rows_per_request,
        )
        core = meta.core_attn_metadata
        swa_slots = backend.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc.long()).to(
            torch.int32
        )
        return {
            **{n: getattr(core, n) for n in _VALUE_FIELDS[:3]},
            "swa_slots": swa_slots,
            "swa_page_indices": core.swa_page_indices,
            "page_table": core.page_table,
        }


_DRAFT_META_KERNEL = None


def _draft_meta_kernel():
    """The committed Triton kernel of deepseek_v41_draft_block_metadata@1.0, built once."""
    global _DRAFT_META_KERNEL
    if _DRAFT_META_KERNEL is None:
        from pathlib import Path

        from aklr.core.contract.registry import ContractRegistry
        from aklr.core.runtime.builder import BuilderRegistry

        impl_dir = Path(__file__).parent / "impls" / "triton" / "deepseek_v41_draft_block_metadata"
        (schema_path,) = sorted(impl_dir.glob("*.json"))
        schema = ContractRegistry.default().parse_schema(schema_path.read_bytes(), str(schema_path))
        _DRAFT_META_KERNEL = BuilderRegistry.get_instance().build(schema)
    return _DRAFT_META_KERNEL


class DraftHeadBaseline(OpBaseline):
    def baseline(
        self,
        *,
        seq_lens,
        req_pool_indices,
        out_cache_loc,
        req_to_token,
        full_to_swa,
        input_ids,
        embedding,
        rows_per_request=5,
        **_,
    ):
        """The three stock launches at the head of DeepSeek-V4.1-Flash's DSpark draft graph:
        (1) deepseek_v41_draft_block_metadata's Triton launch into [4, n_tokens] row_values, swa_page_indices and
        page_table; (2) DSparkV4Model.forward's torch.index_select on the broadcast embedding table; (3) the
        monokernel's _aligned_all torch._foreach_copy_ of unaligned metadata tensors."""
        import torch

        n_tokens = out_cache_loc.shape[0]
        n_pages = (req_to_token.shape[1] + 255) // 256
        swa_cols = ((128 + rows_per_request + 63) // 64) * 64
        dev = out_cache_loc.device

        rv = torch.empty((4, n_tokens), dtype=torch.int32, device=dev)
        swa_page_indices = torch.empty((n_tokens, swa_cols), dtype=torch.int32, device=dev)
        page_table = torch.empty((n_tokens, n_pages), dtype=torch.int32, device=dev)
        _draft_meta_kernel()(
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            out_cache_loc=out_cache_loc,
            req_to_token=req_to_token,
            full_to_swa=full_to_swa,
            page_table=page_table,
            rows_per_request=rows_per_request,
            row_values=rv,
            swa_page_indices=swa_page_indices,
        )

        expanded = embedding.unsqueeze(1).expand(-1, 4, -1)
        streams = torch.index_select(expanded, 0, input_ids)

        tensors = [rv[0], rv[3], rv[2], swa_page_indices]
        src_idx = [i for i, t in enumerate(tensors) if t.data_ptr() % 16 != 0]
        if src_idx:
            src = [tensors[i] for i in src_idx]
            dst = [torch.empty_like(t) for t in src]
            torch._foreach_copy_(dst, src)
            for i, d in zip(src_idx, dst):
                tensors[i] = d

        # row_values stays unpacked: stacking and zero-padding to row_stride would add a launch in the timed path.
        return {
            "cache_seqlens_int32": tensors[0],
            "positions": rv[1],
            "swa_cache_seqlens_int32": tensors[2],
            "swa_out_cache_loc": tensors[1],
            "swa_page_indices": tensors[3],
            "page_table": page_table,
            "streams": streams,
        }


# --- DSpark commit KV inject ----------------------------------------------------------------------------------


def _held(tensor, name, make):
    """``make(tensor)``, made once per tensor, as sglang holds it for a step's stages."""
    held = getattr(tensor, name, None)
    if held is None:
        held = make(tensor)
        setattr(tensor, name, held)
    return held


def _pool(cache):
    """sglang's pool buffer [pages, page bytes] under a (pages, page, 1, 584) view of its pages."""
    return cache.as_strided((cache.shape[0], cache.stride(0)), (cache.stride(0), 1))


class DraftInjectBaseline(OpBaseline):
    def baseline(self, **call):
        """Every pool in place: SGLang's committed_swa_locations, then a fused_k_norm_rope_flashmla per stage
        (TargetHiddenKvInjector's commit into the draft)."""
        import torch
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.attention.dsv4.norm_rope import fused_k_norm_rope_flashmla
        from sglang.kernels.ops.speculative.dspark.commit_swa import committed_swa_locations

        slots = committed_swa_locations(
            call["cache_loc"], call["full_to_swa"], call["commit_lens"], call["rows_per_request"]
        )
        freqs_cis = _held(
            call["freqs"],
            "_aklr_sglang_cis",
            lambda t: torch.view_as_complex(t.view(t.shape[0], -1, 2)).contiguous(),
        )
        for s in range(DRAFT_STAGES):
            cache = call[f"swa_cache_{s}"]
            fused_k_norm_rope_flashmla(
                kv=call[f"kv_{s}"], kv_weight=call[f"kv_norm_weight_{s}"], eps=call["eps"], freqs_cis=freqs_cis,
                positions=call["positions"], out_loc=slots, kvcache=_pool(cache), page_size=cache.shape[1],
                layout=KVLayout.V4,
            )  # fmt: skip
        return {"swa_slots": slots}


class DraftCommitBaseline(DistOpBaseline):
    def baseline(self, **call):
        """What sglang runs with this repo's deepseek_v41_draft_inject left out, on every rank alike: aiter's MXFP8
        GEMM as main_proj, aiter's rmsnorm2d as main_norm, the GEMM on the stages' stacked wkv (CommitKvProj), then
        DraftInjectBaseline."""
        from aiter import rmsnorm2d_fwd
        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import aiter_mxfp8_blockscaled_linear

        shuffled = call["layout"] == "shuffled_16x16"
        x = aiter_mxfp8_blockscaled_linear(
            call["hidden"], call["main_proj"], call["main_proj_scale"], weight_preshuffled=shuffled
        )
        x = rmsnorm2d_fwd(x, call["main_norm_weight"], call["main_eps"])
        kv = aiter_mxfp8_blockscaled_linear(x, call["wkv"], call["wkv_scale"], weight_preshuffled=shuffled)
        stages = {f"kv_{s}": v for s, v in enumerate(kv.split(DRAFT_KV, -1))}
        return DraftInjectBaseline().baseline(**{**call, **stages})
