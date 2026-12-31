# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import statistics
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline, Performance
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.layers.reference import (
    BLOCK_POSITIONS,
    CANDIDATE_BLOCKS,
    EPS,
    EXPERT_WIDTH,
    INDEX_TOPK,
    MIX_EPS,
    O_GROUP_ROWS,
    RECORD_BYTES,
    ROPE_DIM,
    ROUTED_SCALE,
    SINKHORN_ROUNDS,
    STREAMS,
    SWIGLU_LIMIT,
)

WINDOW = 128  # window slots listed a row of the target; the draft model's have more
SUM_AND_ADD_ROWS = 8  # up to so many rows sglang sums the ranks and adds to the streams in one launch
DRAFT_HEADS = 64  # what sglang's draft attention pads its query's heads to
INDEX_PAGE = 64  # entries
CALLS = 4  # in the graph timed, each on tensors of its own: a call reads about 200 MB, the GPU caches 256
MAX_CONTEXT = 1048576  # tokens, the server's context length


class DeepseekV41LayerBaseline(DistBaseline):
    """Any of DeepSeek-V4.1-Flash's five kinds of decoder layer as sglang 1.0.0 runs it in a graph of a decode
    or DSpark verify step on gfx950, with its defaults, aiter's fp8 GEMMs and the shared expert merged into
    the others: the functions its modules call, in their order, on one stream. Which kind it is, is read off
    the inputs. A target's layer is forward_hc_pre_from_prev_fused_boundary, with MQALayer.forward and
    low_ratio_index_topk_hip_decode; the draft model's, told by its wider window, is NonCudaDSparkMixin's
    plain steps with DSparkV4Attention.

    The server's layer ends with the sum of its MoE's output over the ranks, added to the streams; here that
    is the start of the next one, and this one starts with it for the layer before. So a layer here has the
    launches of the server's, neither more nor fewer, but that a layer given captured takes the mean of the
    streams, which the server takes between its layers.

    wo_a is bf16, as a server with --enable-amd-monokernel holds it; without that option it is fp8.

    What a server makes once is made at the first call on a tensor and kept with it: q_a's and kv's weights as
    the one sglang has, and what is of a step and not of a layer. The rows of a request and the longest
    context, which a server knows on the host, are read from the positions, in a graph's capture those of the
    last call before it.
    """

    group: Any = None
    rows_per_request: int = 1
    longest: int = 0  # tokens of the longest context of the step

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.attention.dsv4.rope import set_batched_rope
        from sglang.kernels.ops.moe.moe_sorting_small import apply_aiter_small_moe_sort_patch
        from sglang.srt.distributed.parallel_state import init_model_parallel_group
        from sglang.srt.layers.quantization.fp8_utils import set_force_ck_w8a8
        from sglang.srt.models.deepseek_common.amd.aiter_intree_tune import install_aiter_intree_tune
        from sglang.srt.utils.aiter_tuned_tables import install_aiter_tuned_tables

        # which kernels a server has the model take
        install_aiter_tuned_tables()
        set_force_ck_w8a8(True)
        set_batched_rope(True)
        install_aiter_intree_tune()
        apply_aiter_small_moe_sort_patch()
        ranks = list(range(dist.get_world_size()))
        cls.group = init_model_parallel_group([ranks], torch.cuda.current_device(), "nccl", group_name="tp")

    @classmethod
    def teardown(cls) -> None:
        cls.group.destroy()
        cls.group = None

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, of CALLS copies of the inputs: a call reads few of the experts, so one copy
        would stay in the cache. The graph is captured in the scope of the group's communicator, as sglang
        captures its own: at its end the ranks tell each other the addresses its collectives read.
        """
        copies = [copy.deepcopy(inputs) for _ in range(CALLS)]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % CALLS])
        graph = torch.cuda.CUDAGraph()
        with self.group.ca_comm.capture(), torch.cuda.graph(graph, stream=stream):
            results = [fn(**each) for each in copies]
        dist.barrier()
        graph.replay()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(REPLAYS)
        ]
        for start, end in events:
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        del results
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / CALLS
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))

    def run(self, **c: Any) -> Any:
        c["freqs_cis"] = torch.view_as_complex(c["freqs_cis"])
        for name in ("w13_codes", "w2_codes"):
            c[name] = c[name].view(torch.float8_e8m0fnu)
        c["w13_weight"].is_shuffled = c["w2_weight"].is_shuffled = True  # aiter's mark, which a copy may lose
        if not torch.cuda.is_current_stream_capturing():
            positions = c["positions"]
            starts = (positions[1:] != positions[:-1] + 1).nonzero()
            type(self).rows_per_request = int(starts[0]) + 1 if len(starts) else len(positions)
            type(self).longest = int(positions.max()) + 1
        return self._draft_layer(c) if c["window_slots"].shape[1] > WINDOW else self._target_layer(c)

    # ---- a layer of the target ----

    def _target_layer(self, c: dict[str, Any]) -> tuple[torch.Tensor, ...]:
        from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean
        from sglang.kernels.ops.layernorm.mhc_boundary_hip import rmsnorm_with_sinkhorn

        owed = self._summed(c["mlp_out"], c["residual"], c["post"], c["comb"])
        if len(c.get("captured", ())):
            owed = _added(owed)
            mhc_stream_mean(owed[1], out=c["captured"])
        streams, x, attn_mixes = _boundary(c, "attn", owed, c["pre"])
        quantized, x = rmsnorm_with_sinkhorn(x, c["input_norm_weight"], EPS, attn_mixes, emit_fp8=True)
        attended, *blocks = self._attention(c, x, quantized)
        owed = self._summed(attended, streams, attn_mixes.post, attn_mixes.comb)
        streams, x, mlp_mixes = _boundary(c, "mlp", owed, attn_mixes.pre)
        _, x = rmsnorm_with_sinkhorn(x, c["post_norm_weight"], EPS, mlp_mixes, fake_quant=False)
        mlp_out = _moe(c, x)
        return mlp_out, streams, mlp_mixes.post, mlp_mixes.comb, mlp_mixes.pre, *blocks

    def _summed(
        self, own: torch.Tensor, streams: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
    ) -> Any:
        """What a boundary is given of a sublayer's output on this rank: (its sum over the ranks, the streams,
        post, comb), or where one launch sums and adds it, (None, the new streams, None, None).
        """
        if len(own) > SUM_AND_ADD_ROWS:
            return self.group.all_reduce(own), streams, post, comb
        from sglang.kernels.ops.communication.all_reduce_mhc_hip import all_reduce_mhc_post

        return None, all_reduce_mhc_post(own, streams, post, comb, self.group.ca_comm), None, None

    def _attention(self, c: dict[str, Any], x: torch.Tensor, quantized: Any) -> tuple[torch.Tensor, ...]:
        """(this rank's output of the attention on x, which quantized is in fp8; a candidate source's
        blocks).
        """
        from sglang.kernels.ops.attention.dsv4 import fused_k_norm_rope_flashmla
        from sglang.kernels.ops.attention.dsv4.swapab_gluon_hip import swapab_attention
        from sglang.kernels.ops.layernorm.rmsnorm_fake_quant_amd_gfx95 import rmsnorm_fake_quant_fp8

        rows, q_rank = len(x), len(c["q_norm_weight"])
        joined = _kept(
            c["q_a_weight"],
            "joined",
            lambda: {
                "qkv_weight": torch.cat((c["q_a_weight"], c["kv_weight"])),
                "qkv_codes": torch.cat((c["q_a_codes"], c["kv_codes"])),
                "shuffled": c["shuffled"],
            },
        )
        qkv = _linear(joined, "qkv", quantized)
        q_lora, _ = rmsnorm_fake_quant_fp8(qkv[:, :q_rank], c["q_norm_weight"], EPS, emit_fp8=True)
        q = _linear(c, "q_b", q_lora).view(rows, -1, len(c["kv_norm_weight"]))
        window = _paged(c["window_cache"])
        fused_k_norm_rope_flashmla(
            qkv[:, q_rank:],
            c["kv_norm_weight"],
            EPS,
            c["freqs_cis"],
            c["positions"],
            c["window_out_slots"],
            c["window_cache"],
            window.shape[1],
            q=q,
        )
        if "compress_weight" in c:
            _compress(c, x, self.rows_per_request)
        blocks = self._select(c, x, q_lora) if "index_keys" in c else ()
        compressed: tuple[torch.Tensor, ...] = ()
        if "kv_cache" in c:
            compressed = _paged(c["kv_cache"]), c["topk_slots"][:, None], c["topk_lens"]
        out = swapab_attention(
            q[:, None],
            window,
            c["window_slots"][:, None],
            c["window_lens"],
            _kept(
                c["attn_sink"], "own", lambda: c["attn_sink"].chunk(dist.get_world_size())[dist.get_rank()]
            ),
            *compressed,
            inv_rope=(torch.view_as_real(c["freqs_cis"]).flatten(-2), c["positions"]),
        )
        return _linear(c, "o_b", self._o_a(c, out)), *blocks

    def _o_a(self, c: dict[str, Any], heads: torch.Tensor) -> Any:
        """_apply_wo_a_bf16_matmul: wo_a on the heads' outputs, [rows, o_rows], or in fp8 where sglang's
        kernel leaves it so.
        """
        from sglang.kernels.ops.gemm.dsv4_wo_a import wo_a_bf16_gemv, wo_a_bf16_small_batch
        from sglang.kernels.ops.gemm.gfx95_batched_gemm_bf16_fp8_grid import batched_gemm_bf16_fp8_grid
        from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import Mxfp8Activation

        rows = len(heads)
        weight = c["o_a_weight"].view(-1, O_GROUP_ROWS, c["o_a_weight"].shape[1])
        x = heads.view(rows, len(weight), -1)
        if rows == 1:
            return wo_a_bf16_gemv(x, weight).flatten(1)
        if self.rows_per_request == 1:
            return Mxfp8Activation(*batched_gemm_bf16_fp8_grid(x, weight, fp8_grid=False, emit_fp8=True))
        if rows <= 8:
            return wo_a_bf16_small_batch(x, weight).flatten(1)
        out = torch.empty((rows, *weight.shape[:2]), dtype=x.dtype, device=x.device)
        torch.bmm(x.transpose(0, 1), weight.mT, out=out.transpose(0, 1))
        return out.flatten(1)

    def _select(self, c: dict[str, Any], x: torch.Tensor, q_lora: Any) -> tuple[torch.Tensor, ...]:
        """low_ratio_index_topk_hip_decode: topk_slots written; a candidate source's blocks returned, not
        defined where no context of the step has more than CANDIDATE_BLOCKS.
        """
        from sglang.kernels.ops.attention.dsv4 import topk_transform_paged
        from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import (
            CandidateBlocks,
            select_candidate_blocks_hip,
            topk_transform_paged_hip,
            topk_within_candidate_blocks_hip,
        )
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
            LOW_RATIO_PAGE_TABLE_BUCKET,
            aiter_fp4_paged_mqa_logits,
            index_q_rope_pack_weights_flydsl,
        )
        from sglang.kernels.ops.gemm.router_gemv_hip import rocm_router_gemv_split_k
        from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import build_low_ratio_decode_workspaces

        ratio = 2 if "pending_pairs" in c else 1
        lens, table, slots = c["compressed_lens"], c["page_table"], c["topk_slots"]
        order = _kept(slots, "order", lambda: torch.full_like(slots, -1))  # the entries' places, for sglang
        is_source = ratio == 1 and "compress_weight" in c
        no_blocks = (slots.new_empty(len(x), CANDIDATE_BLOCKS),) if is_source else ()
        if self.rows_per_request == 1 and self.longest // ratio <= INDEX_TOPK:
            topk_transform_paged(
                x.new_empty(len(x), 1, dtype=torch.float32), lens, table, slots, INDEX_PAGE, order
            )
            return no_blocks

        heads = _linear(c, "index_q", q_lora)
        partials = rocm_router_gemv_split_k(x, c["index_head_weight"])
        q_fp4, q_codes, head_weights = index_q_rope_pack_weights_flydsl(
            heads,
            c["freqs_cis"],
            c["positions"],
            ROPE_DIM,
            partials,
            c["index_head_scale"],
            num_heads=len(c["index_head_weight"]),
        )
        of_step = SimpleNamespace(page_table=table, compressed_seq_lens=lens)
        scores = aiter_fp4_paged_mqa_logits(
            q_fp4=q_fp4,
            q_scale=q_codes,
            k_payload=c["index_keys"],
            k_scale=c["index_key_codes"],
            weights=head_weights,
            page_table=table,
            c4_seq_lens=lens,
            weight_scale=1.0,
            is_decode=True,
            decode_workspace=_kept(
                table,
                "workspace",
                lambda: build_low_ratio_decode_workspaces(
                    {ratio: of_step},
                    max_context_len=MAX_CONTEXT,
                    num_requests=len(x) // self.rows_per_request,
                )[ratio],
            ),
            page_table_bucket=LOW_RATIO_PAGE_TABLE_BUCKET,
        )
        if ratio == 2 or self.longest <= CANDIDATE_BLOCKS * BLOCK_POSITIONS:
            topk_transform_paged_hip(scores, lens, table, slots, INDEX_PAGE, order)
            return no_blocks
        if is_source:
            found = select_candidate_blocks_hip(
                scores, lens, topk_blocks=CANDIDATE_BLOCKS, block_size=BLOCK_POSITIONS
            )
            topk_transform_paged_hip(scores, lens, table, slots, INDEX_PAGE, order)
            return (found.ids,)
        given = _kept(
            c["candidate_blocks"],
            "given",
            lambda: CandidateBlocks(
                ids=c["candidate_blocks"],
                compact_lens=-(-lens // BLOCK_POSITIONS).clamp(min=-CANDIDATE_BLOCKS) * BLOCK_POSITIONS,
                compact_page_table=torch.zeros_like(lens)[:, None],
                compact_page_size=CANDIDATE_BLOCKS * BLOCK_POSITIONS,
                block_size=BLOCK_POSITIONS,
            ),
        )
        topk_within_candidate_blocks_hip(
            scores, lens, given, page_table=table, page_size=INDEX_PAGE, page_indices=slots, raw_indices=order
        )
        return ()

    # ---- a layer of the draft model ----

    def _draft_layer(self, c: dict[str, Any]) -> tuple[torch.Tensor, ...]:
        from sglang.srt.layers.layernorm import rms_norm

        streams = _hc_post(self.group.all_reduce(c["mlp_out"]), c["residual"], c["post"], c["comb"])
        x = rms_norm(_combined(streams, c["pre"]), c["input_norm_weight"], EPS)
        attended = self.group.all_reduce(self._draft_attention(c, x))
        pre, post, comb = _mixes(c, "attn", streams)
        streams = _hc_post(attended, streams, post, comb)
        x = rms_norm(_combined(streams, pre), c["post_norm_weight"], EPS)
        mlp_out = _moe(c, x)
        pre, post, comb = _mixes(c, "mlp", streams)
        return mlp_out, streams, post, comb, pre

    def _draft_attention(self, c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
        """This rank's output of DSparkV4Attention.forward, without its overlap of streams."""
        from sglang.kernels.ops.attention.dsv4 import fused_k_norm_rope_flashmla, fused_rope_inplace
        from sglang.kernels.ops.attention.dsv4.attn_glue_hip import mask_indices_by_length
        from sglang.srt.layers.attention.hip_flash_mla import aiter_sparse_decode_fwd
        from sglang.srt.layers.layernorm import rms_norm

        rows, head_dim = len(x), len(c["kv_norm_weight"])
        window = _paged(c["window_cache"])
        fused_k_norm_rope_flashmla(
            _linear(c, "kv", x),
            c["kv_norm_weight"],
            EPS,
            c["freqs_cis"],
            c["positions"],
            c["window_out_slots"],
            c["window_cache"],
            window.shape[1],
        )
        q = _linear(c, "q_b", rms_norm(_linear(c, "q_a", x), c["q_norm_weight"], EPS)).view(
            rows, -1, head_dim
        )
        heads = q.shape[1]
        fused_rope_inplace(q[..., -ROPE_DIM:], None, c["freqs_cis"], positions=c["positions"])
        padded = q.new_empty(rows, DRAFT_HEADS, head_dim)
        padded[:, :heads] = q

        def padded_sink() -> torch.Tensor:
            own = c["attn_sink"].chunk(dist.get_world_size())[dist.get_rank()]
            return torch.nn.functional.pad(own, (0, DRAFT_HEADS - heads))

        slots, _ = _kept(
            c["window_slots"],
            "masked",
            lambda: mask_indices_by_length(
                c["window_slots"][:, None].contiguous(), c["window_lens"], None, None
            ),
        )
        out, _ = aiter_sparse_decode_fwd(
            padded[:, None], window, slots, _kept(c["attn_sink"], "padded", padded_sink), head_dim**-0.5
        )
        out = out.squeeze(1)[:, :heads]
        fused_rope_inplace(out[..., -ROPE_DIM:], None, c["freqs_cis"], positions=c["positions"], inverse=True)
        return _linear(c, "o_b", self._o_a(c, out))


def _kept(of: torch.Tensor, name: str, make: Callable[[], Any]) -> Any:
    """What make returns, made once for the tensor and kept as its attribute."""
    name = f"aklr_{name}"
    if not hasattr(of, name):
        setattr(of, name, make())
    return getattr(of, name)


def _paged(cache: torch.Tensor) -> torch.Tensor:
    """A KV cache as sglang's attention takes it, [pages, entries, 1, RECORD_BYTES], without its padding."""
    entries = cache.shape[1] // RECORD_BYTES
    return cache[:, : entries * RECORD_BYTES].view(len(cache), entries, 1, RECORD_BYTES)


def _linear(c: dict[str, Any], name: str, x: Any) -> torch.Tensor:
    """Fp8LinearMethod.apply on aiter, of bf16 rows or of what a kernel before left in fp8 with its codes."""
    from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import aiter_mxfp8_blockscaled_linear

    rows, codes = (x, None) if isinstance(x, torch.Tensor) else (x.q, x.scale)
    return aiter_mxfp8_blockscaled_linear(
        rows, c[f"{name}_weight"], c[f"{name}_codes"], codes, weight_preshuffled=c["shuffled"]
    )


def _boundary(c: dict[str, Any], name: str, owed: Any, pre: torch.Tensor) -> tuple[torch.Tensor, Any, Any]:
    """hc_boundary: (the streams with what is owed added, the sublayer's input, which pre weighs them to,
    what the named hyper-connection makes of them, still to be summed up by the norm after it).
    """
    from sglang.kernels.ops.layernorm.mhc_boundary_hip import hc_boundary_fused_deferred

    streams, x, mixes = hc_boundary_fused_deferred(
        *owed,
        pre,
        c[f"{name}_mix_weight"],
        c[f"{name}_mix_scale"],
        c[f"{name}_mix_bias"],
        STREAMS,
        SINKHORN_ROUNDS,
        EPS,
        MIX_EPS,
    )
    return owed[1] if streams is None else streams, x, mixes


def _added(owed: Any) -> Any:
    """What is owed (_summed's), added to the streams."""
    return owed if owed[0] is None else (None, _hc_post(*owed), None, None)


def _hc_post(x: torch.Tensor, streams: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    from aiter.ops.mhc import mhc_post

    out = torch.empty_like(streams)
    mhc_post(out, x, streams, post, comb)
    return out


def _combined(streams: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    from sglang.kernels.ops.layernorm.mhc import mhc_combine

    return mhc_combine(streams.flatten(1), pre, STREAMS, streams.dtype)


def _mixes(c: dict[str, Any], name: str, streams: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """(pre, post, comb) of the named hyper-connection."""
    from sglang.kernels.ops.layernorm.mhc import hc_mix_stats_sinkhorn

    of = (c[f"{name}_mix_{part}"] for part in ("weight", "scale", "bias"))
    return hc_mix_stats_sinkhorn(streams.flatten(1), *of, STREAMS, SINKHORN_ROUNDS, EPS, MIX_EPS)


def _compress(c: dict[str, Any], x: torch.Tensor, rows_per_request: int) -> None:
    """_low_ratio_compress_fused: the rows' entries of kv_cache and their index keys written."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope_hip import index_k_norm_rope_pack_store_split
    from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
        c1_decode_norm_rope_store,
        c2_decode_norm_rope_store,
    )
    from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32

    freqs, cache = torch.view_as_real(c["freqs_cis"]).flatten(-2), c["kv_cache"]
    entries = cache.shape[1] // RECORD_BYTES
    positions, slots, norm = c["positions"], c["token_slots"], c["compress_norm_weight"]
    if "pending_pairs" in c:
        latent = c2_decode_norm_rope_store(
            linear_bf16_fp32(x, c["compress_weight"]),
            c["pending_pairs"],
            norm,
            positions,
            c["row_requests"],
            slots,
            EPS,
            freqs,
            cache,
            page_size=entries,
            ring_size=c["ring_size"],
            draft_len=rows_per_request,
        )
    else:
        latent = c1_decode_norm_rope_store(
            torch.nn.functional.linear(x, c["compress_weight"]),
            norm,
            positions,
            slots,
            EPS,
            freqs,
            cache,
            page_size=entries,
        )
    index_k_norm_rope_pack_store_split(
        torch.nn.functional.linear(latent, c["index_k_weight"]),
        c["index_k_norm_weight"],
        EPS,
        freqs,
        positions,
        c["index_out_slots"],
        c["index_keys"],
        c["index_key_codes"],
        ratio=2 if "pending_pairs" in c else 1,
    )


def _moe(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """This rank's output of DeepseekV2MoE.forward_normal: the router and its top-k, the shared expert's place
    appended, and aiter's fused_moe as AiterRunnerCore.run calls it. The draft model's router has a size the
    fused one is not made for.
    """
    from aiter import ActivationType, QuantType, topk_gating
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.moe_common import GateMode
    from sglang.kernels.ops.gemm.router_gemv_hip import rocm_router_gemv_split_k
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import fused_append_shared_experts
    from sglang.kernels.ops.moe.rocm_router_gate import rocm_router_gate, rocm_router_max_tokens
    from sglang.srt.layers.moe.moe_runner.aiter import _MOE_SORTING_DISPATCH_POLICY
    from sglang.srt.layers.rocm_linear_utils import aiter_dsv3_router_gemm

    router, bias, routed = c["router_weight"], c["correction_bias"], c["routed_per_row"]
    rows, (experts, hidden) = len(x), router.shape
    fused_rows = rocm_router_max_tokens(
        num_experts=experts, hidden_size=hidden, topk=routed, weight_dtype=router.dtype
    )
    if rows <= fused_rows:
        weights, ids = rocm_router_gate(
            torch.empty((rows, experts), device=x.device),
            bias,
            routed,
            True,
            ROUTED_SCALE,
            partials=rocm_router_gemv_split_k(x, router),
            num_shared=1,
        )
    else:
        logits = aiter_dsv3_router_gemm(x, router)
        weights = torch.empty((rows, routed), device=x.device)
        ids = torch.empty((rows, routed), dtype=torch.int32, device=x.device)
        topk_gating(weights, ids, logits, bias, True, ROUTED_SCALE, score_func="sqrtsoftplus")
        ids, weights = fused_append_shared_experts(ids, weights, 1, 1.0, experts)
    return fused_moe(
        hidden_states=x,
        w1=c["w13_weight"],
        w2=c["w2_weight"],
        topk_weight=weights,
        topk_ids=ids,
        quant_type=QuantType.per_1x32,
        activation=ActivationType.Silu,
        w1_scale=c["w13_codes"],
        w2_scale=c["w2_codes"],
        intermediate_pad=c["w13_weight"].shape[1] // 2 - EXPERT_WIDTH // dist.get_world_size(),
        swiglu_limit=SWIGLU_LIMIT,
        gate_mode=GateMode.INTERLEAVE.value,
        quant_dtype_a=torch.float8_e4m3fn,
        moe_sorting_dispatch_policy=_MOE_SORTING_DISPATCH_POLICY,
    )
