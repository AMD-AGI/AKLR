# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What runs for these outputs without the op, by what the image has.

vLLM's Kimi-K3.1 image, up to 192 rows of Kimi-K3.1's sizes (``akr_moe.forward``, ``models/kimi_k3/amd/akr_moe.py``):
amd_kernels' two entries, one after the other, as akr_moe calls them: the router with its sort into the caller's
tensors (``latent_moe_common.router_sigmoid_bias_topk``), then the latent down projection with its MXFP4 quantizer
(``bf16_common.bf16_latent_down_mxfp4_quant``), the weights in the checkpoint's row layout. This is the path the op
replaces in serving, and the one its speedup is meant against.

An image without amd_kernels (AKLR's CI: an upstream vLLM image with the stack's aiter), or sizes amd_kernels does
not take: the same steps from the pieces a ROCm vLLM has for them, one launch each: the gate as a bf16 x bf16 ->
float32 GEMM (torch.mm with a float32 output, vLLM's ``GateLinear`` on gfx950), aiter's biased grouped top-k with one
group (the kernel amd_kernels' router follows), aiter's BM=16 presorted MoE sort where it has an instance for the
sizes (Kimi-K3.1's), the down projection as torch.mm in bf16 and aiter's MXFP4 quantizer (the reference's, to the
bit). Two things differ from the op's outputs there. aiter's sort lays an expert's routes out in the order its
threads arrive, not in (token, slot) order, and writes no padding rows past the rows in use: the same routes in the
same blocks, not the reference's rows. And the down projection is not aiter's 16-bit GEMM: at Kimi-K3.1's sizes its
bf16 result is further from the product than the one bf16 step the op's codes allow (on MI355X with the stack's
aiter, 38% of the elements are not the rounded product and 5% are more than two steps away).

A piece aiter does not have for the call (no aiter, a tensor on the CPU, sizes without an instance, a signature that
moved) is the reference's own step in torch on the call's device instead, and stays so for the calls that follow.
The torch steps read nothing back to the host and allocate by the call's shapes alone, so a CUDA graph can replay
them as it does aiter's; the sort and the quantizer in torch take several times aiter's kernels' time."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3LatentMoeFrontSmallBaseline"]

# what amd_kernels' two entries take: (experts, hidden, latent, top-k), and the rows up to
_AMD_KERNELS_SIZES = (896, 7168, 3584, 16)
_AMD_KERNELS_ROWS = 192
_BLOCK = 16  # rows of a sorted block (aiter's BM)
_GROUP = 32  # columns sharing an MXFP4 scale
_SCALE_FLOOR = 92  # the least e8m0 exponent aiter's quantizer writes


def _on_gpu(tensor) -> bool:
    """Whether amd_kernels' and aiter's kernels can take the call: they are HIP kernels."""
    return tensor.is_cuda


def _sorted_rows(topk_ids, topk_weights, n_experts, n_rows):
    """The BM=16 sort of a choice in aiter's presorted layout, as reference.sorted_rows gives it: the experts in
    order, each one's routes in (token, slot) order from a row that is a multiple of 16, padding rows elsewhere."""
    m, topk = topk_ids.shape
    device = topk_ids.device
    routes = torch.arange(m * topk, device=device)
    expert = topk_ids.reshape(-1).long()
    counts = torch.zeros(n_experts, dtype=torch.long, device=device).scatter_add_(
        0, expert, torch.ones_like(expert)
    )
    blocks = (counts + (_BLOCK - 1)) // _BLOCK
    first_block = blocks.cumsum(0) - blocks
    # a route's place among its expert's: the routes of a lower (token, slot) with the same expert
    by_expert = torch.sort(expert * (m * topk) + routes).indices
    place = torch.empty_like(expert)
    place[by_expert] = routes - (counts.cumsum(0) - counts)[expert[by_expert]]
    row = first_block[expert] * _BLOCK + place
    token, slot = routes // topk, routes % topk
    tokens = torch.full((n_rows,), m, dtype=torch.int32, device=device)
    tokens[row] = (token | (slot << 24)).to(torch.int32)
    weights = torch.zeros(n_rows, dtype=torch.float32, device=device)
    weights[row] = topk_weights.reshape(-1).float()
    m_indices = torch.full((n_rows,), m, dtype=torch.int32, device=device)
    m_indices[row] = token.to(torch.int32)
    # a block's expert: the last expert with routes whose first block is at or before it; 0 past the blocks in use
    n_blocks = n_rows // _BLOCK
    starts = torch.zeros(n_blocks + 1, dtype=torch.long, device=device)
    starts[torch.where(blocks > 0, first_block, n_blocks)] = torch.arange(n_experts, device=device)
    in_use = torch.arange(n_blocks, device=device) < blocks.sum()
    experts = torch.where(in_use, starts[:n_blocks].cummax(0).values, 0)
    counted = torch.stack((blocks.sum() * _BLOCK, torch.full((), m, dtype=torch.long, device=device)))
    return {
        "sorted_token_ids": tokens,
        "sorted_weights": weights,
        "sorted_expert_ids": experts.to(torch.int32),
        "num_valid_ids": counted.to(torch.int32),
        "m_indices": m_indices,
        "reverse_sorted": row.to(torch.int32),
    }


def _quantized(latent):
    """(codes, scales) of a bf16 projection [rows, columns] as reference.quantized gives them (aiter's
    ``per_1x32_mx_quant_hip``, fp4x2, unshuffled): each 32 columns' e8m0 exponent of float32(amax * float32(1 / 6))
    rounded up, at least 92; each value over the scale to the nearest e2m1, ties to the even code, the sign kept."""
    rows, columns = latent.shape
    values = latent.float().view(rows, columns // _GROUP, _GROUP)
    raw = (values.abs().amax(-1) * (1 / 6)).contiguous().view(torch.int32)
    exponents = ((raw >> 23) + ((raw & 0x7FFFFF) != 0).to(torch.int32)).clamp(min=_SCALE_FLOOR)
    q = values / (exponents << 23).contiguous().view(torch.float32).unsqueeze(-1)
    a = q.abs()
    code = (a > 0.25).int() + (a >= 0.75) + (a > 1.25) + (a >= 1.75) + (a > 2.5) + (a >= 3.5) + (a > 5.0)
    code = (code + 8 * torch.signbit(q)).view(rows, columns)
    return (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8), exponents.to(torch.uint8)


class KimiK3LatentMoeFrontSmallBaseline(OpBaseline):
    def baseline(
        self,
        *,
        x,
        gate_weight,
        correction_bias,
        down_weight,
        topk_weights,
        topk_ids,
        sorted_token_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        m_indices,
        reverse_sorted,
        routed_scaling_factor=1.0,
        codes=None,
        scales=None,
    ):
        """amd_kernels' router into the caller's top-k and sort tensors, and its down projection's own codes and
        scales (as bytes: views, whatever ``codes`` and ``scales`` are); without amd_kernels, or at other sizes
        than its own, the stock pieces (``_stock``)."""
        aux = {
            "sorted_token_ids": sorted_token_ids,
            "sorted_weights": sorted_weights,
            "sorted_expert_ids": sorted_expert_ids,
            "num_valid_ids": num_valid_ids,
            "m_indices": m_indices,
            "reverse_sorted": reverse_sorted,
        }
        sizes = (gate_weight.shape[0], x.shape[1], down_weight.shape[0], topk_ids.shape[1])
        if sizes != _AMD_KERNELS_SIZES or x.shape[0] > _AMD_KERNELS_ROWS or not _on_gpu(x):
            return self._stock(
                x,
                gate_weight,
                correction_bias,
                down_weight,
                topk_weights,
                topk_ids,
                aux,
                routed_scaling_factor,
            )
        try:
            from amd_kernels.gemm import bf16_common
            from amd_kernels.moe import latent_moe_common
        except ImportError:
            return self._stock(
                x,
                gate_weight,
                correction_bias,
                down_weight,
                topk_weights,
                topk_ids,
                aux,
                routed_scaling_factor,
            )

        latent_moe_common.router_sigmoid_bias_topk(
            x,
            gate_weight,
            correction_bias,
            routed_scaling_factor,
            (topk_weights, topk_ids),
            topk=topk_ids.shape[1],
            shuffled=False,
            aux=aux | {"moe_buf": None},
        )
        codes, scales = bf16_common.bf16_latent_down_mxfp4_quant(x, down_weight, shuffled=False)
        return {
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            **aux,
            "codes": codes.view(torch.uint8),
            "scales": scales.view(torch.uint8),
        }

    def _stock(
        self, x, gate_weight, correction_bias, down_weight, topk_weights, topk_ids, aux, routed_scaling_factor
    ):
        """The outputs from torch and aiter, a launch a step: the gate's float32 logits, the top-k into the caller's
        tensors, the sort, the bf16 down projection, its codes and scales. Each of aiter's three steps runs on a
        GPU alone and, once it has raised, is the reference's step in torch from then on (``_step``)."""
        n_experts, topk = gate_weight.shape[0], topk_ids.shape[1]
        latent_size = down_weight.shape[0]
        scale = float(routed_scaling_factor)
        on_gpu = _on_gpu(x)

        def mm_float32():
            return torch.mm(x, gate_weight.T, out_dtype=torch.float32)

        def mm_of_float32():
            return torch.mm(x.float(), gate_weight.float().T)

        # a torch without out_dtype, or on the CPU, multiplies float32 copies
        logits = self._step(f"torch.mm(out_dtype) on {x.device.type}", True, mm_float32, mm_of_float32)

        def aiter_top_k():
            from aiter.ops.topk import biased_grouped_topk

            biased_grouped_topk(logits, correction_bias, topk_weights, topk_ids, 1, 1, True, scale)

        def torch_top_k():
            scores = torch.sigmoid(logits)
            chosen = torch.topk(scores + correction_bias.to(scores.dtype), topk, dim=-1).indices
            picked = scores.gather(-1, chosen)
            total = picked.sum(-1, keepdim=True)
            topk_weights.copy_(torch.where(total > 0, picked * (scale / total), torch.zeros_like(picked)))
            topk_ids.copy_(chosen)

        self._step("aiter.biased_grouped_topk", on_gpu, aiter_top_k, torch_top_k)

        def aiter_sort():
            import aiter
            from aiter.ops.moe_mxfp4_aux import MXFP4_MOE_SUPPORTED_SHAPES

            # aiter generates its BM=16 sort for the (experts, model width, top-k) of its catalog alone
            if not any(
                shape[:2] + shape[3:] == (n_experts, latent_size, topk)
                for shape in MXFP4_MOE_SUPPORTED_SHAPES
            ):
                raise NotImplementedError("aiter has no presorted MoE sort of these sizes")
            none_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=x.device)
            aiter.mxfp4_moe_sort(
                topk_ids=topk_ids,
                topk_weight=topk_weights,
                sorted_token_ids=aux["sorted_token_ids"],
                sorted_expert_ids=aux["sorted_expert_ids"],
                cumsum_tensor=aux["num_valid_ids"],
                reverse_sorted=aux["reverse_sorted"],
                sorted_weights=aux["sorted_weights"],
                m_indices=aux["m_indices"],
                bf16_zero_out=none_bf16,
                bf16_zero_workspace=none_bf16,
                sort3stage_ws=torch.empty((0,), dtype=torch.int32, device=x.device),
                M_logical=x.shape[0],
                NE=n_experts,
                TOPK=topk,
                D_HIDDEN=latent_size,
                D_INTER=1,
                MB=_BLOCK,
                prologue=0,
                num_local_tokens=None,
            )
            return aux

        def torch_sort():
            return _sorted_rows(topk_ids, topk_weights, n_experts, aux["sorted_token_ids"].shape[0])

        rows = self._step(
            f"aiter.mxfp4_moe_sort{(n_experts, latent_size, topk)}", on_gpu, aiter_sort, torch_sort
        )

        if on_gpu:
            latent = torch.mm(x, down_weight.T)
        else:
            # a CPU's bf16 product may round as it adds: float32 copies, rounded once
            latent = torch.mm(x.float(), down_weight.float().T).to(x.dtype)

        def aiter_quantized():
            from aiter import dtypes
            from aiter.ops.quant import per_1x32_mx_quant_hip

            codes, scales = per_1x32_mx_quant_hip(latent, quant_dtype=dtypes.fp4x2, shuffle=False)
            return codes.view(torch.uint8), scales.view(torch.uint8)

        def torch_quantized():
            return _quantized(latent)

        codes, scales = self._step("aiter.per_1x32_mx_quant_hip", on_gpu, aiter_quantized, torch_quantized)
        return {"topk_weights": topk_weights, "topk_ids": topk_ids, **rows, "codes": codes, "scales": scales}

    def _step(self, name, may_try, first, otherwise):
        """``first()`` where it may be tried and has not raised before, else ``otherwise()``: a step that raised
        once (no such function in this image, no instance for these sizes) is not tried again, so a timed call pays
        for the step that runs alone."""
        declined = self.__dict__.setdefault("declined", set())
        if may_try and name not in declined:
            try:
                return first()
            except Exception:  # noqa: BLE001 -- whatever this image's torch or aiter lacks, the torch step has
                declined.add(name)
        return otherwise()
