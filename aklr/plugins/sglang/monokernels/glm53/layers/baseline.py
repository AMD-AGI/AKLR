# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import weakref
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline
from aklr.plugins.sglang.monokernels.glm53.layers.reference import (
    EPS,
    FP8,
    FP8_LINEARS,
    INDEX_DIM,
    INDEX_EPS,
    INDEX_PAGE,
    INDEX_TOPK,
    ROPE_DIM,
    ROUTED,
    ROUTED_SCALE,
    SHUFFLED,
    SM_SCALE,
    VERIFY_ROWS,
)

WEIGHT_BLOCK_SIZE = [128, 128]  # the fp8 linears' weight_block_size


class Glm53LayerBaseline(DistBaseline):
    """Any of GLM-5.3's three kinds of decoder layer as sglang v1.0.0's DeepseekV2DecoderLayer.forward runs it
    in a decode or verify step on a server of several ranks with the cookbook's options (--dsa-decode-backend
    triton, an fp8 KV cache, SGLANG_OPT_USE_TOPK_V2=false) and aiter v0.1.30's wheel:
    the functions its modules
    call, in their order, on the operator's tensors. Which kind is read off the inputs: the indexer runs
    where the layer is given no topk_indices, the experts where it has them, else the dense MLP.

    The indexer is the one such a server runs: aiter's fused fp8 writer, aiter's paged MQA logits and
    sgl-kernel's fused top-k. sglang's gfx950 fused indexer, which stores Hadamard-rotated keys, is off
    there: it finds no aiter headers beside the wheel.

    A server's layer takes the stream as the last layer left it, the ranks' MLP outputs not yet summed, and
    its first launch sums them, adds the residual and normalizes; it leaves its own MLP outputs to the next
    layer's first launch. The operator's stream is whole, so here the input norm is sglang's plain RMSNorm,
    and the MLP outputs are summed by one more fused all-reduce whose norm nobody reads: a small launch more
    than a server's layer.

    What a server derives once a step for all its layers is not this layer's work: the tables _step derives
    are derived once for each page table given, and the longest context, which a server knows on the host,
    is read from positions, in a CUDA graph's capture the last call's before it.

    setup makes the group as a server makes its own, with the communicators a server's has, patches aiter's
    MoE sort for small batches as sglang's aiter runner does at its start, and makes the KV cache's scale the
    attention holds (attn_mqa.k_scale, 1: the entries are stored unscaled). teardown destroys the group; the
    patch stays, as sglang applies it once a process and has no way back.
    """

    group: Any = None
    k_scale: Any = None
    longest: int = INDEX_TOPK
    steps: dict[int, tuple[Any, int, tuple[Any, ...]]] = {}

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.moe.moe_sorting_small import apply_aiter_small_moe_sort_patch
        from sglang.srt.distributed.parallel_state import init_model_parallel_group

        ranks = list(range(dist.get_world_size()))
        device = torch.cuda.current_device()
        cls.group = init_model_parallel_group([ranks], device, "nccl", group_name="tp")
        cls.k_scale = torch.ones((), dtype=torch.float32, device=torch.device("cuda", device))
        apply_aiter_small_moe_sort_patch()

    @classmethod
    def teardown(cls) -> None:
        cls.steps.clear()
        cls.group.destroy()
        cls.group = cls.k_scale = None

    def run(self, **c: Any) -> Any:
        from sglang.srt.layers.layernorm import rms_norm
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
            fused_qk_rmsnorm_bf16,
        )

        # a clone loses the mark aiter's shuffle_weight left, which sglang's fp8 linear and aiter's MoE go by
        for name in FP8_LINEARS:
            if f"{name}_weight" in c:
                setattr(c[f"{name}_weight"], SHUFFLED, True)
        if not torch.cuda.is_current_stream_capturing():
            type(self).longest = int(c["positions"].max()) + 1
        hidden_states = c["hidden_states"]
        q_lora_rank, kv_lora = c["q_a_norm_weight"].shape[0], c["kv_a_norm_weight"].shape[0]

        # DeepseekV2AttentionMLA.forward_absorb_rocm_prepare
        x = rms_norm(hidden_states, c["input_norm_weight"], EPS)
        q_a, kv_a, k_pe = _linear(x, c["qkv_a_weight"], c["qkv_a_scale"]).split(
            [q_lora_rank, kv_lora, ROPE_DIM], dim=-1
        )
        q_lora, latent = fused_qk_rmsnorm_bf16(
            q_a, c["q_a_norm_weight"], EPS, kv_a, c["kv_a_norm_weight"], EPS
        )
        handed = "topk_indices" in c
        top = c["topk_indices"] if handed else self._index(c, x, q_lora)
        attention = self._attention(c, q_lora, latent, k_pe, top)

        # the layer's boundary before the MLP: the ranks' attention summed, the residual added, the norm
        x, stream = self._sum_and_norm(attention, hidden_states, c["post_norm_weight"])
        own = _moe(c, x) if "w13_weight" in c else _dense_mlp(c, x)
        # the next layer's boundary: its input norm rides on the sum, and its weight is any layer's
        _, out = self._sum_and_norm(own, stream, c["input_norm_weight"])
        return out if handed else (out, top)

    def _sum_and_norm(
        self, own: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(RMSNorm of the group's sum plus residual, that sum plus residual), in one launch."""
        fused = self.group.fused_allreduce_rmsnorm(own, residual, weight, EPS)
        if fused is None:
            raise NotImplementedError("sglang sums the group apart from the RMSNorm here")
        return fused

    def _index(self, c: dict[str, Any], x: torch.Tensor, q_lora: torch.Tensor) -> torch.Tensor:
        """Indexer.forward_cuda on aiter's fused fp8 writer (_aiter_fused_fp8_prepare_and_store), then
        _get_topk_paged: the rows' keys written, their top-k slots returned. The index scores are a verify
        step's, the rows four a request, where the rows come by fours, else a decode step's, a request a
        row. The rotary tables are the indexer's own where the layer is given them, else sglang's views of
        the attention's.
        """
        from sgl_kernel import fast_topk_transform_fused
        from sglang.kernels.ops.attention.dsa.fp8_fused_writer_hip import aiter_fused_fp8_qk_write
        from sglang.kernels.ops.attention.dsa.paged_mqa_logits import (
            aiter_paged_mqa_logits,
            aiter_paged_mqa_logits_verify,
        )
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        index_heads = c["weights_proj_weight"].shape[0]
        cache, page_table, seq_lens = c["index_k_cache"], c["page_table"], c["seq_lens"]
        rows = x.shape[0]
        query = _linear(q_lora, c["wq_b_weight"], c["wq_b_scale"]).view(rows, index_heads, INDEX_DIM)
        key = _linear(x, c["wk_weight"], c["wk_scale"])
        gates_raw = UnquantizedLinearMethod().apply(SimpleNamespace(weight=c["weights_proj_weight"]), x)
        q_fp8 = torch.empty_like(query, dtype=FP8)
        gates = torch.empty_like(gates_raw, dtype=torch.float32)
        aiter_fused_fp8_qk_write(
            query,
            q_fp8,
            gates_raw,
            gates,
            key,
            cache.view(-1, INDEX_PAGE, INDEX_DIM + 4).view(FP8),
            c["out_cache_loc"],
            c["k_norm_weight"],
            c["k_norm_bias"],
            c["positions"],
            c["index_cos"] if "index_cos" in c else c["cos_cache"].view(-1, ROPE_DIM // 2),
            c["index_sin"] if "index_sin" in c else c["sin_cache"].view(-1, ROPE_DIM // 2),
            INDEX_EPS,
            128,
            "ue8m0",
            INDEX_DIM**-0.5 * index_heads**-0.5,
            preshuffle=True,
            is_neox=False,
            compute_all_q_rope=True,
        )
        page_table_1, cu_seqlens_q, request_lens, request_tables, schedule = self._step(page_table, seq_lens)
        pages = cache.view(-1, INDEX_PAGE, 1, INDEX_DIM + 4)
        widest = page_table.shape[1] * INDEX_PAGE
        if request_lens is not None:
            logits = aiter_paged_mqa_logits_verify(
                q_fp8,
                pages,
                gates,
                request_lens,
                request_tables,
                widest,
                q_offset=rows,
                B=rows // VERIFY_ROWS,
                next_n=VERIFY_ROWS,
                kv_block_size=INDEX_PAGE,
            )
        else:
            logits = aiter_paged_mqa_logits(
                q_fp8,
                pages,
                gates,
                seq_lens,
                page_table,
                widest,
                preshuffle=True,
                kv_block_size=INDEX_PAGE,
                persistent_schedule=schedule,
            )
        return fast_topk_transform_fused(
            score=logits,
            lengths=seq_lens,
            page_table_size_1=page_table_1,
            cu_seqlens_q=cu_seqlens_q,
            topk=INDEX_TOPK,
            row_starts=None,
        )

    @classmethod
    def _step(cls, page_table: torch.Tensor, seq_lens: torch.Tensor) -> tuple[Any, ...]:
        """What a server derives once a step, for all its layers, from the tables given: the table of every
        position's KV slot (page_table_1, the fused top-k's), the rows' offsets among themselves, and, of a
        verify step, each request's length and page table (verify_paged_mqa_logits'), of a decode step,
        aiter's schedule (paged_logits_persistent_schedule's); None each where the step is the other.
        Derived once for a page table and held while it lives.
        """
        from sglang.kernels.ops.attention.dsa.paged_mqa_logits import (
            aiter_paged_mqa_logits_persistent_schedule,
        )

        held = cls.steps.get(id(page_table))
        if held is not None and held[0]() is page_table and held[1] == page_table._version:
            return held[2]
        rows, widest = page_table.shape[0], page_table.shape[1] * INDEX_PAGE
        at = torch.arange(widest, device=page_table.device, dtype=torch.int32)
        page_table_1 = page_table[:, at // INDEX_PAGE] * INDEX_PAGE + at % INDEX_PAGE
        cu_seqlens_q = torch.arange(rows + 1, device=page_table.device, dtype=torch.int32)
        request_lens = request_tables = schedule = None
        if rows % VERIFY_ROWS == 0:
            request_lens = seq_lens.reshape(-1)[VERIFY_ROWS - 1 : rows : VERIFY_ROWS].contiguous()
            request_tables = page_table[:rows:VERIFY_ROWS].contiguous()
        else:
            schedule = aiter_paged_mqa_logits_persistent_schedule(seq_lens, widest)
        derived = (page_table_1, cu_seqlens_q, request_lens, request_tables, schedule)
        for key in [key for key, (table, _, _) in cls.steps.items() if table() is None]:
            del cls.steps[key]
        cls.steps[id(page_table)] = (weakref.ref(page_table), page_table._version, derived)
        return derived

    def _attention(
        self,
        c: dict[str, Any],
        q_lora: torch.Tensor,
        latent: torch.Tensor,
        k_pe: torch.Tensor,
        top: torch.Tensor,
    ) -> torch.Tensor:
        """This rank's attention output, before the group's sum: forward_absorb_rocm_prepare's q_b, then
        forward_absorb_rocm_core: aiter's fused q absorb, RoPE and KV write (_fused_bmm_rope_cat_and_cache),
        DeepseekSparseAttnBackend.forward_extend's triton_sparse_mla_fwd on the slots top,
        rocm_absorb_v_bmm and o_proj.
        """
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
            fused_fp8_bmm_rope_cat_and_cache_mla,
            rocm_absorb_v_bmm,
        )

        w_kc, w_vc, kv_cache = c["w_kc"], c["w_vc"], c["kv_cache"]
        heads, d_nope, kv_lora = w_kc.shape
        q = _linear(q_lora, c["q_b_weight"], c["q_b_scale"]).view(-1, heads, d_nope + ROPE_DIM)
        q_nope, q_pe = q.split([d_nope, ROPE_DIM], dim=-1)
        q_all, _, _, _ = fused_fp8_bmm_rope_cat_and_cache_mla(
            q_nope.transpose(0, 1),
            w_kc.transpose(-1, -2),
            c["w_scale"],
            q_pe,
            latent.unsqueeze(1),
            k_pe.unsqueeze(1),
            kv_cache,
            c["out_cache_loc"],
            c["positions"],
            c["cos_cache"],
            c["sin_cache"],
            group_size=128,
            k_scale=self.k_scale,
            is_neox=False,
            q_out_dtype=kv_cache.dtype,
        )
        attended = triton_sparse_mla_fwd(
            q_nope=q_all[..., :kv_lora],
            q_rope=q_all[..., kv_lora:],
            kv=kv_cache,
            indices=top.unsqueeze(1),
            sm_scale=SM_SCALE,
            d_v=kv_lora,
            topk_length=None,
            max_topk_length=min(self.longest, top.shape[-1]),
        ).squeeze(0)
        attn = SimpleNamespace(
            w_kc=w_kc,
            w_vc=w_vc,
            w_scale=c["w_scale"],
            num_local_heads=heads,
            o_proj=SimpleNamespace(weight=c["o_weight"]),
        )
        out = rocm_absorb_v_bmm(attn, attended.view(-1, heads, kv_lora))
        return _linear(out, c["o_weight"], c["o_scale"])


def _linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Fp8LinearMethod.apply of a block-fp8 linear on aiter."""
    from sglang.srt.layers.quantization.fp8_utils import aiter_w8a8_block_fp8_linear

    return aiter_w8a8_block_fp8_linear(x, weight, WEIGHT_BLOCK_SIZE, scale)


def _moe(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """This rank's MoE output on the normalized stream x, before the group's sum, as
    DeepseekV2MoE.forward_normal: MoEGate.forward's router GEMM, TopK's grouped top-k of one group on aiter,
    the shared expert's slot appended, and aiter's fused_moe as AiterRunnerCore.run calls it for block-fp8
    experts.
    """
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import fused_append_shared_experts
    from sglang.srt.layers.moe.moe_runner.aiter import _MOE_SORTING_DISPATCH_POLICY
    from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu
    from sglang.srt.layers.rocm_linear_utils import aiter_dsv3_router_gemm

    router_weight = c["router_weight"]
    weights, ids = biased_grouped_topk_gpu(
        hidden_states=x,
        gating_output=aiter_dsv3_router_gemm(x, router_weight),
        correction_bias=c["correction_bias"],
        topk=ROUTED,
        renormalize=True,
        num_expert_group=1,
        topk_group=1,
        num_fused_shared_experts=0,
        routed_scaling_factor=ROUTED_SCALE,
        apply_routed_scaling_factor_on_output=False,
    )
    ids, weights = fused_append_shared_experts(ids, weights, 1, 1.0, router_weight.shape[0])
    return fused_moe(
        hidden_states=x,
        w1=c["w13_weight"],
        w2=c["w2_weight"],
        topk_weight=weights,
        topk_ids=ids,
        quant_type=QuantType.per_128x128,
        activation=ActivationType.Silu,
        w1_scale=c["w13_scale"],
        w2_scale=c["w2_scale"],
        moe_sorting_dispatch_policy=_MOE_SORTING_DISPATCH_POLICY,
    )


def _dense_mlp(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """This rank's dense MLP output on the normalized stream x, before the group's sum, as
    DeepseekV2MLP.forward: gate_up, sgl_kernel's silu_and_mul, down.
    """
    from sgl_kernel import silu_and_mul

    gate_up = _linear(x, c["gate_up_weight"], c["gate_up_scale"])
    act = gate_up.new_empty((gate_up.shape[0], gate_up.shape[1] // 2))
    silu_and_mul(gate_up, act)
    return _linear(act, c["down_weight"], c["down_scale"])
