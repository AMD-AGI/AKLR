# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import os
from itertools import pairwise
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline
from aklr.plugins.sglang.monokernels.kimi_k3.moe.reference import BETA, EPS, LINEAR_BETA, ROUTED, SHUFFLED

A8W4 = "AITER_SITUV2_A8W4"  # aiter's switch for MXFP8 inputs of the SiTU experts, which a K3 server sets
SCORE_WEIGHT = "_aklr_score_weight"  # where a projection weight holds its score weight


class KimiK3MoeBaseline(DistBaseline):
    """A Kimi-K3 MoE layer from its attention's output on as sglang v1.0.0 runs it on gfx950 in a decode or
    verify step of a few rows on a TP server with the e2e recipe's environment (SGLANG_USE_AITER=1,
    SGLANG_AITER_K3_OPT=1, AITER_SITUV2_A8W4=1): the functions its modules call, in their order, on the
    operator's tensors.

    Of that environment SGLANG_USE_AITER is the process's own, read by sglang's modules as they load: setup
    raises where it is off. What the other two turn on is here whatever the process's: the front without
    the copy of the router's logits sglang makes where SGLANG_AITER_K3_OPT is off, and AITER_SITUV2_A8W4,
    set around aiter's fused_moe. The calls follow the process's others as a server's do: the top-k
    SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK and SGLANG_K3_RADIX4_TOPK, aiter's sort
    SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY.

    o_proj is the unquantized linear's apply. The attention's sum is the TP group's all-reduce. The read is
    attn_res_hip, which folds the attention's output onto the prefix in the same launch. The MoE is
    KimiK3MoE._forward_fused_hip: the merged front GEMM in fp32, the shared experts' SiTU with the routed
    input's bf16 cast riding it, their down GEMM, TopK's biased_grouped_topk_gpu, aiter's fused_moe as
    sglang's aiter runner calls it, one all-reduce of the latent and shared partials, then the tail.

    The tail is k3_latent_tail. A server's layer other than the last runs a column-parallel tail instead,
    whose all-gather also carries the next layer's attention-side read: that read is past layer_out.

    sglang keeps the front's three weights as views of one; here they are that one. The score weight of the
    read, which sglang makes once at load, is made once for each pair of the projection's and its norm's
    weights.

    setup makes the group as a server makes its own and patches aiter's MoE sort for small batches as
    sglang's aiter runner does at its start. teardown destroys the group; the patch stays.
    """

    group: Any = None

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.moe.moe_sorting_small import apply_aiter_small_moe_sort_patch
        from sglang.srt.distributed.parallel_state import init_model_parallel_group
        from sglang.srt.environ import envs

        if not envs.SGLANG_USE_AITER.get():
            raise RuntimeError(
                "KimiK3MoeBaseline: SGLANG_USE_AITER is off, and sglang's linears and top-k are then not a"
                " K3 server's; set SGLANG_USE_AITER=1 before the process starts"
            )
        ranks = list(range(dist.get_world_size()))
        cls.group = init_model_parallel_group([ranks], torch.cuda.current_device(), "nccl", group_name="tp")
        apply_aiter_small_moe_sort_patch()

    @classmethod
    def teardown(cls) -> None:
        cls.group.destroy()
        cls.group = None

    def run(self, **c: Any) -> torch.Tensor:
        from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip
        from sglang.srt.models import kimi_k3

        core, prefix = c["core"], c["prefix"]
        rows, d_model, d_latent = core.shape[0], c["o_weight"].shape[0], c["latent_down_weight"].shape[0]
        # a clone loses the mark aiter's shuffle_weight left, which aiter's MoE goes by
        for name in ("w13_weight", "w2_weight"):
            setattr(c[name], SHUFFLED, True)

        # the attention's end: RowParallelLinear without its sum, then the layer boundary's all-reduce
        attention = self.group.all_reduce(_linear(core, c["o_weight"]))
        # AttnResidual._aggregate_hip for the MLP: get_cw's product, then the read
        score_weight = _score_weight(c["res_proj_weight"], c["res_norm_weight"])
        x = torch.empty_like(attention)
        read = (c["bank"], score_weight, c["post_norm_weight"], x, c["n_blocks"], EPS, EPS)
        if prefix is None:  # the layer started a block: the attention's output is the whole stream
            stream = attention
            attn_res_hip(stream, *read)
        else:
            stream = torch.empty_like(attention)
            attn_res_hip(prefix, *read, addend=attention, prefix_out=stream)

        # KimiK3MoE._forward_fused_hip
        sizes = [c["shared_gate_up_weight"].shape[0], c["router_weight"].shape[0], d_latent]
        front = kimi_k3._k3_bf16_gemm(x, _front_weight(c), out_dtype=torch.float32)
        gate_up, logits, routed_input = torch.split(front, sizes, dim=-1)
        partials = x.new_empty(rows * (d_latent + d_model))
        latent = partials[: rows * d_latent].view(rows, d_latent)
        shared = partials[rows * d_latent :].view(rows, d_model)
        routed_input = _shared(c, gate_up, routed_input, shared)
        _routed(c, x, logits, routed_input, latent)
        sums = self.group.all_reduce(partials)
        latent = sums[: rows * d_latent].view(rows, d_latent)
        shared = sums[rows * d_latent :].view(rows, d_model)
        return _tail(c, latent, shared, stream)


def _score_weight(proj: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
    """get_cw's product, made once for each pair of weights, as sglang holds it from their loading on."""
    held = getattr(proj, SCORE_WEIGHT, None)
    if held is None or held[0] is not norm:
        held = (norm, norm.float() * proj.view(-1).float())
        setattr(proj, SCORE_WEIGHT, held)
    return held[1]


def _linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """A bf16 linear without bias as its module runs it: UnquantizedLinearMethod.apply."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return UnquantizedLinearMethod().apply(SimpleNamespace(weight=weight), x)


def _front_weight(c: dict[str, Any]) -> torch.Tensor:
    """KimiK3MoE._front_w: the shared experts' gate_up, the router's and the latent down projection's
    weights, one under another in one storage.
    """
    parts = [c["shared_gate_up_weight"], c["router_weight"], c["latent_down_weight"]]
    adjacent = all(
        below.data_ptr() == above.data_ptr() + above.numel() * above.element_size()
        and below.untyped_storage().data_ptr() == above.untyped_storage().data_ptr()
        for above, below in pairwise(parts)
    )
    if not (adjacent and all(part.is_contiguous() for part in parts)):
        raise NotImplementedError("the front's three weights are not one under another in one storage")
    rows, columns = sum(part.shape[0] for part in parts), parts[0].shape[1]
    return parts[0].as_strided((rows, columns), (columns, 1))


def _shared(
    c: dict[str, Any], gate_up: torch.Tensor, routed_input: torch.Tensor, shared: torch.Tensor
) -> torch.Tensor:
    """The shared experts into shared, and the routed experts' input in bf16:
    KimiK3MoE._forward_shared_casting_routed, whose SiTU launch carries the cast.
    """
    from sglang.kernels.ops.activation import situ_and_mul
    from sglang.srt.models import kimi_k3
    from sglang.srt.models.kimi_k3_amd.moe import _vector_aligned

    if not _vector_aligned(routed_input):
        raise NotImplementedError("the routed experts' input is not one the SiTU launch casts")
    cast = torch.empty(routed_input.shape, dtype=shared.dtype, device=routed_input.device)
    activation = situ_and_mul(gate_up, None, BETA, LINEAR_BETA, (routed_input, cast))
    kimi_k3._k3_bf16_gemm(activation, c["shared_down_weight"], out=shared)
    return cast


def _routed(
    c: dict[str, Any], x: torch.Tensor, logits: torch.Tensor, z: torch.Tensor, latent: torch.Tensor
) -> None:
    """KimiK3MoE._forward_routed below _A8W4_MOE_MIN_TOKENS rows, into latent: TopK's grouped top-k of one
    group with the correction bias, then FusedMoE on Mxfp4MoEMethod._apply_aiter and AiterRunnerCore.run:
    aiter's fused_moe at per_1x32 with SiTU, the gate and up rows interleaved, its inputs in MXFP8.
    """
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.moe_common import GateMode
    from sglang.srt.layers.moe.moe_runner import aiter as runner
    from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu

    weights, ids = biased_grouped_topk_gpu(
        x,
        logits,
        c["correction_bias"],
        ROUTED,
        renormalize=True,
        num_expert_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
    )
    extra = {"output": latent} if runner._aiter_fused_moe_supports_output() else {}
    saved = os.environ.get(A8W4)
    os.environ[A8W4] = "1"
    try:
        out = fused_moe(
            hidden_states=z,
            w1=_fp4x2(c["w13_weight"]),
            w2=_fp4x2(c["w2_weight"]),
            topk_weight=weights,
            topk_ids=ids,
            quant_type=QuantType.per_1x32,
            activation=ActivationType.Situv2,
            w1_scale=c["w13_scale"],
            w2_scale=c["w2_scale"],
            gate_mode=GateMode.INTERLEAVE.value,
            beta=BETA,
            linear_beta=LINEAR_BETA,
            moe_sorting_dispatch_policy=runner._MOE_SORTING_DISPATCH_POLICY,
            **extra,
        )
    finally:
        if saved is None:
            del os.environ[A8W4]
        else:
            os.environ[A8W4] = saved
    if out.data_ptr() != latent.data_ptr():
        latent.copy_(out)


def _fp4x2(weight: torch.Tensor) -> torch.Tensor:
    """An MXFP4 weight as Mxfp4MoEMethod._apply_aiter hands it to the runner: a float4_e2m1fn_x2 view, marked
    as the weight is.
    """
    view = weight.view(torch.float4_e2m1fn_x2)
    setattr(view, SHUFFLED, getattr(weight, SHUFFLED, False))
    return view


def _tail(
    c: dict[str, Any], latent: torch.Tensor, shared: torch.Tensor, stream: torch.Tensor
) -> torch.Tensor:
    """_forward_fused_hip's tail on the group's sums: stream + shared + up(RMSNorm(latent)), in one launch,
    k3_latent_tail.
    """
    from sglang.kernels.ops.gemm import kimi_k3_latent_tail_hip as tail

    up_weight = c["latent_up_weight"]
    if not tail.supports_latent_tail(latent, up_weight, shared, stream):
        raise NotImplementedError("the tail is not one k3_latent_tail takes")
    return tail.k3_latent_tail(latent, c["latent_norm_weight"], EPS, up_weight, shared, stream)
